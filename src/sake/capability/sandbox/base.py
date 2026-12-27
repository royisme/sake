"""Sandbox backend contract, probing, and the fail-closed backend resolver."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel

from sake.capability.sandbox.policy import (
    SandboxDenial,
    SandboxMode,
    SandboxPolicy,
    SandboxUnavailableError,
)

ProbeResult = tuple[int | None, str]
SandboxRunner = Callable[[Sequence[str]], Awaitable[ProbeResult]]
SandboxStatus = Literal["sandboxed", "elevated", "unsandboxed", "denied"]
PROBE_COMMAND = "/usr/bin/true"
PROBE_TIMEOUT_SECONDS = 10.0
_NO_REASON_CHARS = 200


class SandboxBackend(Protocol):
    """One OS isolation mechanism: probe it, wrap a command, read its refusals."""

    name: str

    async def unavailable_reason(self, policy: SandboxPolicy) -> str | None:
        """Why this backend cannot enforce ``policy`` here; ``None`` when it can."""
        ...

    async def wrap(self, argv: Sequence[str], policy: SandboxPolicy) -> list[str]:
        """``argv`` prefixed so it runs under ``policy``."""
        ...

    async def diagnose(
        self,
        output: str,
        *,
        returncode: int | None,
        policy: SandboxPolicy,
        cwd: Path | None = None,
    ) -> SandboxDenial | None:
        """The refusal that made a wrapped command fail, if its output shows one."""
        ...


class SandboxOutcome(BaseModel):
    """How one command ended up running relative to its sandbox policy."""

    mode: SandboxMode
    status: SandboxStatus
    backend: str | None = None
    denial: SandboxDenial | None = None


async def run_probe(argv: Sequence[str]) -> ProbeResult:
    """Run ``argv`` to completion under a hard timeout; exit code plus output."""
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(
            process.communicate(), timeout=PROBE_TIMEOUT_SECONDS
        )
    except TimeoutError:
        await _kill(process)
        return None, f"probe exceeded {PROBE_TIMEOUT_SECONDS:g}s"
    except asyncio.CancelledError:
        await _kill(process)
        raise
    return process.returncode, output.decode("utf-8", errors="replace")


async def _kill(process: asyncio.subprocess.Process) -> None:
    process.kill()
    await process.wait()


def scratch_root() -> str:
    """Canonical temp dir a ``workspace_write`` policy keeps writable."""
    configured = os.path.realpath(os.environ.get("TMPDIR") or "/tmp")
    # A TMPDIR at the filesystem root would hand over the whole disk.
    return os.path.realpath("/tmp") if configured == "/" else configured


def writable_roots(policy: SandboxPolicy) -> tuple[str, ...]:
    """Canonical directories ``policy`` lets a command modify, temp dir included.

    Build tools stage temp files outside the workspace. bwrap hands them a
    private tmpfs; seatbelt has only the user's real temp dir.
    """
    if policy.mode is not SandboxMode.WORKSPACE_WRITE:
        return ()
    return (scratch_root(), *(str(root) for root in policy.write_roots))


def pinned_ancestors(policy: SandboxPolicy) -> tuple[str, ...]:
    """Ancestors of denied paths that sit below a writable root.

    A deny rule follows the path, so moving such a directory would carry the
    denied path out from under it. Backends keep it in place, and diagnostics
    can then name it when a rename or delete of it is refused.
    """
    pinned: set[str] = set()
    for denied in policy.unreadable_roots:
        for root in writable_roots(policy):
            pinned.update(_ancestors_between(str(denied), root))
    return tuple(sorted(pinned))


def _ancestors_between(path: str, root: str) -> Iterator[str]:
    ancestor = Path(path).parent
    prefix = f"{root.rstrip('/')}/"
    root_path = Path(root)
    while len(ancestor.parts) > len(root_path.parts) and str(ancestor).startswith(
        prefix
    ):
        yield str(ancestor)
        ancestor = ancestor.parent
    # The writable root itself is movable too: renaming it carries every
    # denied path below it out from under its deny rule.
    if ancestor == root_path and len(root_path.parts) > 1:
        yield str(root_path)


def platform_backends(
    platform: str, *, runner: SandboxRunner = run_probe
) -> tuple[SandboxBackend, ...]:
    """Isolation backends to try for ``platform`` (a ``sys.platform`` value)."""
    # Both backends import this module for the runner contract.
    from sake.capability.sandbox import bwrap, seatbelt

    if platform == "darwin":
        return (seatbelt.SeatbeltBackend(runner=runner),)
    if platform == "linux":
        return (bwrap.BwrapBackend(runner=runner),)
    return ()


async def probe_reason(
    backend: SandboxBackend,
    policy: SandboxPolicy,
    runner: SandboxRunner,
    *,
    command: Sequence[str] | None = None,
) -> str | None:
    """Run the wrapped probe; ``None`` when it passes, else why it did not.

    A ``command`` replaces the default probe and must already be runnable under
    ``policy``, which is then used unchanged.
    """
    probe_policy = policy
    updates: dict[str, object] = {}
    if command is None and policy.allowed_exec_paths:
        updates["allowed_exec_paths"] = (
            *policy.allowed_exec_paths,
            Path(PROBE_COMMAND),
        )
    if command is None and (policy.allow_read_paths or policy.allow_read_files):
        updates["allow_read_files"] = (*policy.allow_read_files, Path(PROBE_COMMAND))
    if updates:
        probe_policy = policy.model_copy(update=updates)
    returncode, output = await runner(
        await backend.wrap(command or [PROBE_COMMAND], probe_policy)
    )
    if returncode == 0:
        return None
    denial = await backend.diagnose(output, returncode=returncode, policy=policy)
    if denial is not None:
        return denial.message
    return f"probe exited {returncode}: {output.strip()[:_NO_REASON_CHARS]}"


async def resolve_sandbox_backend(
    policy: SandboxPolicy,
    *,
    platform: str | None = None,
    backends: Sequence[SandboxBackend] | None = None,
    runner: SandboxRunner = run_probe,
) -> SandboxBackend | None:
    """Pick the backend that enforces ``policy``; ``None`` means run unisolated.

    Fail-closed: when the policy needs isolation and no backend starts, this
    raises :class:`SandboxUnavailableError` rather than returning ``None``.
    Only ``fail_closed=False`` (or a policy that needs no isolation) yields
    ``None``, so an unsandboxed run is always an explicit choice.
    """
    if not policy.needs_isolation:
        return None
    candidates = (
        tuple(backends)
        if backends is not None
        else platform_backends(platform or sys.platform, runner=runner)
    )
    reasons: list[str] = []
    for backend in candidates:
        reason = await backend.unavailable_reason(policy)
        if reason is None:
            return backend
        reasons.append(f"{backend.name}: {reason}")
    if policy.fail_closed:
        raise SandboxUnavailableError(tuple(reasons))
    return None
