"""Worker sandbox resolution for ``run_code`` (fail-closed)."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from sake import config
from sake.capability.sandbox import SandboxMode, SandboxPolicy, SandboxUnavailableError
from sake.capability.sandbox.base import SandboxBackend, resolve_sandbox_backend
from sake.capability.tools.ptc_link import WORKER_SCRIPT

if TYPE_CHECKING:
    from sake.capability.codemode.controller import CodeMode

CODEMODE_ENV = "SAKE_CODEMODE"
UNSANDBOXED_ENV = "SAKE_CODEMODE_UNSANDBOXED"

_log = logging.getLogger(__name__)


def unsandboxed_allowed() -> bool:
    """Return True only for an explicit ``SAKE_CODEMODE_UNSANDBOXED`` opt-in."""
    return os.environ.get(UNSANDBOXED_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def effective_codemode(prefs_mode: CodeMode | None) -> CodeMode:
    """Resolve Code Mode from env, then prefs, defaulting to ``off``."""
    raw = os.environ.get(CODEMODE_ENV, "").strip().lower()
    if raw in ("off", "on", "only"):
        return raw  # type: ignore[return-value]
    return prefs_mode or "off"


def worker_deny_read_paths() -> tuple[Path, ...]:
    """Sensitive roots the worker must never read."""
    home = Path.home()
    candidates = (
        config.config_dir(),
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".config" / "gh",
        home / ".netrc",
    )
    seen: dict[str, Path] = {}
    for path in candidates:
        try:
            real = str(path.resolve())
        except OSError:
            real = str(path)
        seen.setdefault(real, Path(real))
    return tuple(seen.values())


def _worker_runtime_read_paths() -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Minimal OS and Python runtime roots + files required to boot ``ptc_worker``."""
    exe = Path(sys.executable)
    prefix = Path(sys.prefix)
    base_prefix = Path(sys.base_prefix)
    dir_candidates = [
        Path("/System"),
        Path("/usr/lib"),
        Path("/usr/share"),
        Path("/Library"),
        Path("/private/etc"),
        Path("/private/var/db"),
        Path("/dev"),
        base_prefix,
        Path(sys.base_exec_prefix),
        prefix / "bin",
        prefix / "lib",
        exe.parent,
        exe.resolve().parent,
    ]
    file_candidates = [WORKER_SCRIPT]
    if sys.platform == "linux":
        # The dynamic loader, its cache, and the local timezone. The spellings
        # that are symlinks matter too: bwrap recreates them in an empty root.
        dir_candidates += [Path("/usr/lib64"), Path("/lib"), Path("/lib64")]
        dir_candidates += [Path("/usr/local/lib")]
        file_candidates += [Path("/etc/ld.so.cache"), Path("/etc/localtime")]
    dirs: dict[str, Path] = {}
    for path in dir_candidates:
        try:
            real = str(path.resolve())
        except OSError:
            real = str(path)
        if Path(real).exists():
            dirs.setdefault(real, Path(real))
            if sys.platform == "linux":
                dirs.setdefault(str(path), path)
    files = {str(path): path for path in file_candidates if path.exists()}
    pyvenv = prefix / "pyvenv.cfg"
    if pyvenv.exists():
        real_cfg = str(pyvenv.resolve())
        files.setdefault(real_cfg, Path(real_cfg))
    return tuple(dirs.values()), tuple(files.values())


def _worker_exec_paths() -> tuple[Path, ...]:
    exe = Path(sys.executable)
    seen: dict[str, Path] = {str(exe): exe}
    with_real = exe.resolve()
    seen.setdefault(str(with_real), with_real)
    return tuple(seen.values())


def build_worker_policy(workspace: Path) -> SandboxPolicy:
    """Read-only, no-network, no-subprocess policy for the worker."""
    ws = workspace.resolve()
    read_dirs, read_files = _worker_runtime_read_paths()
    deny_paths = list(worker_deny_read_paths())
    # If the workspace itself lives inside an allowlisted runtime root, deny it
    # explicitly so direct workspace reads still fail closed.
    if any(ws == root or ws.is_relative_to(root) for root in read_dirs):
        deny_paths.append(ws)
    return SandboxPolicy(
        mode=SandboxMode.READ_ONLY,
        workspace_root=ws,
        deny_read_paths=tuple(dict.fromkeys(deny_paths)),
        allow_network=False,
        allow_subprocess=False,
        allowed_exec_paths=_worker_exec_paths(),
        allow_read_paths=read_dirs,
        allow_read_files=read_files,
        fail_closed=True,
    )


class WorkerSandboxWrapper:
    """``PtcCommandWrapper`` binding a resolved backend to worker argv."""

    def __init__(self, backend: SandboxBackend, policy: SandboxPolicy) -> None:
        self.backend = backend
        self.policy = policy
        self.name = backend.name

    async def wrap_command(self, argv: Sequence[str]) -> list[str]:
        """Wrap ``argv`` under the resolved backend and worker policy."""
        return await self.backend.wrap(list(argv), self.policy)


def _unsandboxed_error(detail: str) -> RuntimeError:
    return RuntimeError(
        "Code Mode requires an OS sandbox for the run_code worker, but none "
        f"could be established ({detail}). Refusing to run unsandboxed. "
        f"Set {UNSANDBOXED_ENV}=1 to explicitly opt in to an unsandboxed "
        f"worker (nested tool calls still pass policy/approval), or {_remedy()}."
    )


def _remedy() -> str:
    if sys.platform == "linux":
        return (
            "make the sandbox available: it needs bubblewrap (`bwrap`) on PATH, "
            "permission to create user namespaces, and an x86_64 or aarch64 kernel"
        )
    return "fix the sandbox backend (Seatbelt on macOS)"


async def _probe_worker(workspace: Path, wrapper: WorkerSandboxWrapper | None) -> None:
    """Spawn a real worker under ``wrapper`` and require the ready handshake."""
    from sake.capability.tools.ptc_link import spawn_worker, terminate_session

    def error_factory(code: str, message: str, **data: object) -> RuntimeError:
        return RuntimeError(f"{code}: {message} {data}")

    session = await spawn_worker(
        workspace,
        wrapper,
        None,
        error_factory,  # type: ignore[arg-type]
        "PTC_WORKER_DIED",
        "PTC_PROTOCOL_ERROR",
    )
    await terminate_session(session)


async def resolve_worker_sandbox(
    workspace: Path,
) -> tuple[WorkerSandboxWrapper | None, bool, str]:
    """Resolve and probe the worker sandbox; fail closed unless opted in.

    Returns ``(wrapper, True, backend_name)`` for a proven sandbox, or
    ``(None, False, "unsandboxed")`` only when the operator explicitly opted
    in via ``SAKE_CODEMODE_UNSANDBOXED``. Otherwise raises ``RuntimeError``.
    """
    policy = build_worker_policy(workspace)
    try:
        backend = await resolve_sandbox_backend(policy)
    except SandboxUnavailableError as exc:
        if unsandboxed_allowed():
            _log.warning("run_code worker running UNSANDBOXED: %s", exc)
            return None, False, "unsandboxed"
        raise _unsandboxed_error(str(exc)) from exc
    if backend is None:
        if unsandboxed_allowed():
            _log.warning("run_code worker running UNSANDBOXED (no backend)")
            return None, False, "unsandboxed"
        raise _unsandboxed_error("no sandbox backend resolved")
    wrapper = WorkerSandboxWrapper(backend, policy)
    try:
        await _probe_worker(workspace, wrapper)
    except Exception as exc:
        if unsandboxed_allowed():
            _log.warning("run_code worker running UNSANDBOXED; probe failed: %s", exc)
            return None, False, "unsandboxed"
        raise _unsandboxed_error(f"worker probe failed: {exc}") from exc
    return wrapper, True, str(backend.name)


CodeModeLiteral = Literal["off", "on", "only"]
