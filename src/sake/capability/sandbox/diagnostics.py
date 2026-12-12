"""Recognise seatbelt and bwrap refusal dialects in a failed command's output."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

from sake.capability.sandbox.base import scratch_root
from sake.capability.sandbox.policy import (
    SandboxDenial,
    SandboxDenialKind,
    SandboxMode,
    SandboxPolicy,
)

# Seatbelt reports every refusal as EPERM. Plain Unix permissions report EACCES
# ("Permission denied"), which is never a sandbox denial.
_EPERM = re.compile(r"operation not permitted|\[errno 1\]|\bEPERM\b", re.IGNORECASE)
_EROFS = re.compile(r"read-only file system|\[errno 30\]|\bEROFS\b", re.IGNORECASE)
_NETWORK = re.compile(
    r"could ?n[o']t resolve|temporary failure in name resolution|"
    r"name or service not known|nodename nor servname|network is unreachable|"
    r"no route to host|could ?n[o']t connect|failed to connect",
    re.IGNORECASE,
)
# Python's tempfile reports a refused write probe as "no usable" and hides EPERM.
_NO_TEMP_DIR = re.compile(r"No usable temporary directory found in")
_PATH_TOKEN = re.compile(r"/[^\s'\"]+")
_BWRAP_ASSEMBLY = re.compile(
    r"can't find source path|unknown option|usage:|invalid (?:argument|option)",
    re.IGNORECASE,
)
_SEATBELT_PROFILE_ERROR = 65
_MATCHED_LINE_CHARS = 300


class _NotLaunch:
    """Marks an output line as not coming from the sandbox launcher itself."""


_NOT_LAUNCH = _NotLaunch()

LaunchClassifier = Callable[[str, int], SandboxDenialKind | _NotLaunch | None]

_REMEDY: dict[SandboxDenialKind, str] = {
    SandboxDenialKind.WRITE_DENIED: (
        "switch the policy to `workspace_write` or widen its writable roots, "
        "or ask for a one-time unsandboxed run"
    ),
    SandboxDenialKind.READ_DENIED: (
        "the path is in `deny_read_paths`; remove it there or ask for a "
        "one-time unsandboxed run"
    ),
    SandboxDenialKind.NETWORK_DENIED: (
        "the policy has `allow_network=False`; enable it or ask for a "
        "one-time unsandboxed run"
    ),
    SandboxDenialKind.PERMISSION_DENIED: (
        "the policy refused an operation it cannot name; widen it or ask for a "
        "one-time unsandboxed run"
    ),
    SandboxDenialKind.BACKEND_UNAVAILABLE: (
        "the policy is fail-closed, so running unsandboxed needs explicit "
        "one-time human approval"
    ),
    SandboxDenialKind.PROFILE_REJECTED: (
        "the generated profile was refused; this is a sandbox-packaging bug, "
        "not a policy choice"
    ),
}


async def seatbelt_denial(
    output: str, *, returncode: int | None, policy: SandboxPolicy
) -> SandboxDenial | None:
    """Refusal a ``sandbox-exec`` run's ``output`` shows, if any."""
    return _classify(
        output,
        returncode=returncode,
        policy=policy,
        backend="seatbelt",
        launch=_seatbelt_launch,
    )


async def bwrap_denial(
    output: str, *, returncode: int | None, policy: SandboxPolicy
) -> SandboxDenial | None:
    """Refusal a ``bwrap`` run's ``output`` shows, if any."""
    return _classify(
        output,
        returncode=returncode,
        policy=policy,
        backend="bwrap",
        launch=_bwrap_launch,
    )


def _classify(
    output: str,
    *,
    returncode: int | None,
    policy: SandboxPolicy,
    backend: str,
    launch: LaunchClassifier,
) -> SandboxDenial | None:
    if returncode is None or returncode <= 0:
        return None
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        verdict = launch(line, returncode)
        if isinstance(verdict, _NotLaunch):
            continue
        if verdict is None:
            return None
        return _launch_denial(backend, verdict, line, returncode)
    for line in lines:
        kind = _operation_kind(line, policy)
        if kind is not None:
            path = _path_hint(line)
            return SandboxDenial(
                backend=backend,
                kind=kind,
                message=_describe(kind, path=path),
                matched_line=line[:_MATCHED_LINE_CHARS],
                path=path,
                returncode=returncode,
            )
    return None


def _seatbelt_launch(
    line: str, returncode: int
) -> SandboxDenialKind | _NotLaunch | None:
    if not line.startswith("sandbox-exec: "):
        return _NOT_LAUNCH
    if returncode == _SEATBELT_PROFILE_ERROR:
        return SandboxDenialKind.PROFILE_REJECTED
    if "execvp()" in line:
        return None
    return SandboxDenialKind.BACKEND_UNAVAILABLE


def _bwrap_launch(line: str, returncode: int) -> SandboxDenialKind | _NotLaunch | None:
    if not line.startswith("bwrap: "):
        return _NOT_LAUNCH
    detail = line.removeprefix("bwrap: ")
    if detail.startswith("execvp"):
        return None
    if _BWRAP_ASSEMBLY.search(detail):
        return SandboxDenialKind.PROFILE_REJECTED
    return SandboxDenialKind.BACKEND_UNAVAILABLE


def _operation_kind(line: str, policy: SandboxPolicy) -> SandboxDenialKind | None:
    if _NETWORK.search(line):
        return None if policy.allow_network else SandboxDenialKind.NETWORK_DENIED
    if _EROFS.search(line):
        return SandboxDenialKind.WRITE_DENIED
    if _NO_TEMP_DIR.search(line):
        if policy.mode is not SandboxMode.WORKSPACE_WRITE:
            return SandboxDenialKind.WRITE_DENIED
        return None
    if not _EPERM.search(line):
        return None
    path = _path_hint(line)
    if path is not None:
        if any(_is_under(path, root) for root in policy.unreadable_roots):
            return SandboxDenialKind.READ_DENIED
        if not any(_is_under(path, root) for root in policy.write_roots):
            return SandboxDenialKind.WRITE_DENIED
    return SandboxDenialKind.PERMISSION_DENIED


def _path_hint(line: str) -> str | None:
    """Canonical path the failing operation names, skipping the reporting tool."""
    if _NO_TEMP_DIR.search(line):
        return scratch_root()
    _, separator, tail = line.partition(": ")
    tokens = _PATH_TOKEN.findall(tail if separator else line)
    if not tokens:
        return None
    return os.path.realpath(tokens[0].rstrip(":,"))


def _is_under(path: str, root: Path) -> bool:
    prefix = str(root).rstrip("/")
    return path == prefix or path.startswith(f"{prefix}/")


def _describe(kind: SandboxDenialKind, *, path: str | None = None) -> str:
    writable = path or "a path outside its writable roots"
    readable = path or "a denied path"
    what = {
        SandboxDenialKind.WRITE_DENIED: f"the sandbox blocked a write to {writable}",
        SandboxDenialKind.READ_DENIED: f"the sandbox blocked a read of {readable}",
        SandboxDenialKind.NETWORK_DENIED: "the sandbox blocked network access",
        SandboxDenialKind.PERMISSION_DENIED: (
            "the sandbox blocked an operation it cannot name (EPERM)"
        ),
        SandboxDenialKind.BACKEND_UNAVAILABLE: "the sandbox backend could not start",
        SandboxDenialKind.PROFILE_REJECTED: (
            "the sandbox rejected the generated profile"
        ),
    }[kind]
    return f"{what}; {_REMEDY[kind]}"


def _launch_denial(
    backend: str, kind: SandboxDenialKind, line: str, returncode: int
) -> SandboxDenial:
    return SandboxDenial(
        backend=backend,
        kind=kind,
        message=f"{_describe(kind)} [{line.partition(': ')[2]}]",
        matched_line=line[:_MATCHED_LINE_CHARS],
        returncode=returncode,
    )
