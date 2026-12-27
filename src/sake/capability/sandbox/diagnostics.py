"""Recognise seatbelt and bwrap refusal dialects in a failed command's output."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sake.capability.sandbox.base import (
    pinned_ancestors,
    scratch_root,
    writable_roots,
)
from sake.capability.sandbox.policy import (
    SandboxDenial,
    SandboxDenialKind,
    SandboxMode,
    SandboxPolicy,
)

# Seatbelt reports every refusal as EPERM. Plain Unix permissions report EACCES
# ("Permission denied"), which is never a sandbox denial; Rust tools spell
# EPERM "os error 1".
_EPERM = re.compile(
    r"operation not permitted|\[errno 1\]|\bEPERM\b|\bos error 1\b", re.IGNORECASE
)
_EROFS = re.compile(r"read-only file system|\[errno 30\]|\bEROFS\b", re.IGNORECASE)
_NETWORK = re.compile(
    r"could ?n[o']t resolve|temporary failure in name resolution|"
    r"name or service not known|nodename nor servname|network is unreachable|"
    r"no route to host|could ?n[o']t connect|failed to connect",
    re.IGNORECASE,
)
# Python's tempfile reports a refused write probe as "no usable" and hides EPERM.
_NO_TEMP_DIR = re.compile(r"No usable temporary directory found in")
_PATH_TOKEN = re.compile(
    r"(?:^|(?<=[\s'\"`(\[=\u2018\u2019\u201c\u201d]))/[^\s'\"`)\]\u2018\u2019\u201c\u201d]+"
)
_UNLINK_OR_RENAME = re.compile(
    r"\b(mv|rm|rmdir|rename|move|unlink|remove)\b", re.IGNORECASE
)
_WRITE_CONTEXT = re.compile(
    r"\b(touch|mkdir|mktemp|cp|install|tee|truncate|dd)\b|"
    r"\bcannot (?:create|open for writing)\b|"
    r"\b(?:writing|read-only|mv|rm|rmdir|rename|move|unlink|remove)\b",
    re.IGNORECASE,
)
_READ_CONTEXT = re.compile(
    r"\b(cat|head|tail|less|more|grep|rg|sed|awk|tar|ls|find|stat|read|open)\b|"
    r"\bcannot open\b",
    re.IGNORECASE,
)
_EXEC_CONTEXT = re.compile(r"\bexec\b|cannot execute", re.IGNORECASE)
_METADATA_TOOLS = re.compile(
    r"^\s*(?:\S*/)?(?:chown|chgrp|chmod|chflags|utime)(?::|\s)",
    re.IGNORECASE,
)
_FILESYSTEM_TOOLS = frozenset(
    {
        "chown",
        "chgrp",
        "chmod",
        "chflags",
        "mv",
        "rm",
        "cp",
        "touch",
        "cat",
        "mkdir",
        "rmdir",
    }
)
_BWRAP_ASSEMBLY = re.compile(
    r"can't find source path|unknown option|usage:|invalid (?:argument|option)",
    re.IGNORECASE,
)
_SEATBELT_PROFILE_ERROR = 65
_MATCHED_LINE_CHARS = 300


class _NotLaunch:
    """Marks an output line as not coming from the sandbox launcher itself."""


_NOT_LAUNCH = _NotLaunch()


@dataclass(frozen=True)
class _Finding:
    kind: SandboxDenialKind
    path: str | None
    allowlist_read: bool = False


LaunchClassifier = Callable[[str, int], SandboxDenialKind | _NotLaunch | None]

_ALLOWLIST_READ_REMEDY = (
    "the path is outside `allow_read_paths` and `allow_read_files`; add it "
    "there or ask for a one-time unsandboxed run"
)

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
    output: str,
    *,
    returncode: int | None,
    policy: SandboxPolicy,
    cwd: Path | None = None,
) -> SandboxDenial | None:
    """Refusal a ``sandbox-exec`` run's ``output`` shows, if any."""
    return _classify(
        output,
        returncode=returncode,
        policy=policy,
        backend="seatbelt",
        launch=_seatbelt_launch,
        cwd=cwd,
    )


async def bwrap_denial(
    output: str,
    *,
    returncode: int | None,
    policy: SandboxPolicy,
    cwd: Path | None = None,
) -> SandboxDenial | None:
    """Refusal a ``bwrap`` run's ``output`` shows, if any."""
    return _classify(
        output,
        returncode=returncode,
        policy=policy,
        backend="bwrap",
        launch=_bwrap_launch,
        cwd=cwd,
    )


def _classify(
    output: str,
    *,
    returncode: int | None,
    policy: SandboxPolicy,
    backend: str,
    launch: LaunchClassifier,
    cwd: Path | None = None,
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
        found = _operation(line, policy, cwd)
        if found is not None:
            return SandboxDenial(
                backend=backend,
                kind=found.kind,
                message=_describe(
                    found.kind, path=found.path, allowlist_read=found.allowlist_read
                ),
                matched_line=line[:_MATCHED_LINE_CHARS],
                path=found.path,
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


def _operation(
    line: str, policy: SandboxPolicy, cwd: Path | None = None
) -> _Finding | None:
    """Kind and named path of the refusal ``line`` shows, if it shows one."""
    if _NETWORK.search(line):
        if policy.allow_network:
            return None
        return _Finding(SandboxDenialKind.NETWORK_DENIED, None)
    paths = _path_hints(line)
    if _EROFS.search(line):
        return _Finding(
            SandboxDenialKind.WRITE_DENIED, _first_unwritable(paths, policy)
        )
    if _NO_TEMP_DIR.search(line):
        if policy.mode is SandboxMode.WORKSPACE_WRITE:
            return None
        return _Finding(SandboxDenialKind.WRITE_DENIED, scratch_root())
    if not _EPERM.search(line):
        return None
    tool, separator, tail = line.partition(": ")
    context_line = (
        f"{tool}: {_PATH_TOKEN.sub(' ', tail)}"
        if separator
        else _PATH_TOKEN.sub(" ", line)
    )
    relative = False
    if not paths:
        hint = _relative_path_hint(line, policy, cwd)
        if hint is not None:
            paths = [hint]
            relative = True
    metadata = _METADATA_TOOLS.search(context_line) is not None
    pinned = pinned_ancestors(policy)
    writable = writable_roots(policy)
    for path in paths:
        if any(_is_under(path, root) for root in policy.unreadable_roots):
            return _Finding(SandboxDenialKind.READ_DENIED, path)
    if _UNLINK_OR_RENAME.search(context_line):
        for path in paths:
            if path in pinned:
                return _Finding(SandboxDenialKind.WRITE_DENIED, path)
    if _READ_CONTEXT.search(context_line) and not _WRITE_CONTEXT.search(context_line):
        for path in paths:
            if _read_denied_by_allowlist(path, policy):
                return _Finding(
                    SandboxDenialKind.READ_DENIED, path, allowlist_read=True
                )
    for path in paths:
        if not any(_is_under(path, root) for root in writable):
            return _Finding(SandboxDenialKind.WRITE_DENIED, path)
    if not paths:
        return _Finding(SandboxDenialKind.PERMISSION_DENIED, None)
    if relative and not metadata:
        # A `cd` in the command text may have moved outside cwd, so a writable
        # guess under cwd cannot suppress the refusal.
        return _Finding(SandboxDenialKind.PERMISSION_DENIED, None)
    # Every named path is writable and unpinned: the sandbox did not refuse it,
    # unless exec itself is what the policy refused.
    refused_exec = _refused_exec(paths, policy, context_line)
    if refused_exec is not None:
        return _Finding(SandboxDenialKind.PERMISSION_DENIED, refused_exec)
    return None


def _first_unwritable(paths: list[str], policy: SandboxPolicy) -> str | None:
    if not paths:
        return None
    writable = writable_roots(policy)
    for path in paths:
        if not any(_is_under(path, root) for root in writable):
            return path
    return paths[0]


def _refused_exec(paths: list[str], policy: SandboxPolicy, line: str) -> str | None:
    if policy.allow_subprocess or not policy.executable_paths:
        return None
    if _METADATA_TOOLS.search(line) or _WRITE_CONTEXT.search(line):
        return None
    allowed = {str(path) for path in policy.executable_paths}
    exec_error = _EXEC_CONTEXT.search(line) is not None
    for path in paths:
        if path in allowed or os.path.isdir(path):
            continue
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
        if exec_error:
            return path
    return None


def _read_denied_by_allowlist(path: str, policy: SandboxPolicy) -> bool:
    """Whether an allow-read policy leaves ``path`` unreadable."""
    if not policy.readable_roots and not policy.readable_files:
        return False
    if path == "/":
        return False
    if any(_is_under(path, root) for root in policy.readable_roots):
        return False
    return not any(path == str(file) for file in policy.readable_files)


def _path_hints(line: str) -> list[str]:
    """Canonical paths the failing operation names, skipping the reporting tool."""
    _, separator, tail = line.partition(": ")
    tokens = _PATH_TOKEN.findall(tail if separator else line)
    canonical: dict[str, None] = {}
    for token in tokens:
        stripped = token.rstrip(":,.;)]'\"`\u2018\u2019\u201c\u201d")
        if not stripped:
            continue
        canonical.setdefault(os.path.realpath(stripped), None)
    return list(canonical)


def _relative_path_hint(
    line: str, policy: SandboxPolicy, cwd: Path | None
) -> str | None:
    tool, separator, rest = line.partition(": ")
    if not separator:
        return None
    subject, second, _ = rest.partition(": ")
    if not second or not subject:
        return None
    if (
        any(character.isspace() for character in subject)
        or "://" in subject
        or "(" in subject
        or ")" in subject
    ):
        return None
    name = tool.rsplit("/", 1)[-1].strip()
    candidate = (cwd or policy.workspace_root) / subject
    looks_like_path = subject.startswith(("./", "../")) or (
        "/" in subject and name in _FILESYSTEM_TOOLS
    )
    if not candidate.exists() and not looks_like_path:
        return None
    return os.path.realpath(candidate)


def _is_under(path: str, root: Path | str) -> bool:
    prefix = str(root).rstrip("/")
    return path == prefix or path.startswith(f"{prefix}/")


def _describe(
    kind: SandboxDenialKind,
    *,
    path: str | None = None,
    allowlist_read: bool = False,
) -> str:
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
    }
    remedy = (
        _ALLOWLIST_READ_REMEDY
        if allowlist_read and kind is SandboxDenialKind.READ_DENIED
        else _REMEDY[kind]
    )
    return f"{what[kind]}; {remedy}"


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
