"""Worker process lifecycle for ``run_code``: spawn, handshake, abort, terminate."""

from __future__ import annotations

import asyncio
import inspect as _inspect
import json
import os
import signal
import sys
from asyncio.subprocess import PIPE, Process
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from sake.capability.tools import ptc_worker as _worker_mod

WORKER_SCRIPT = Path(_worker_mod.__file__).resolve()
_SAFE_ENV_KEYS = ("PATH", "HOME", "LANG", "TMPDIR", "TZ")
_STDERR_RING_BYTES = 8192
_PROTOCOL_VERSION = 1
_ABORT_GRACE_SECONDS = 0.5


class PtcCommandWrapper(Protocol):
    def wrap_command(self, argv: Sequence[str]) -> list[str] | Awaitable[list[str]]: ...


class WorkerSession(NamedTuple):
    process: Process
    stdin: Any
    stdout: Any
    stderr: Any
    stderr_buf: deque[bytes]
    stderr_task: asyncio.Task[None]


def scrubbed_worker_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a minimal environment for the worker, stripping host secrets."""
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        if val := os.environ.get(key):
            env[key] = val
    for key, val in os.environ.items():
        if key.startswith("LC_"):
            env[key] = val
    if extra:
        env.update(extra)
    return env


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {constant}")


def loads_strict(raw: bytes | str) -> Any:
    return json.loads(raw, parse_constant=_reject_nonfinite)


def write_frame(stdin: Any, message: dict[str, Any]) -> None:
    stdin.write(json.dumps(message, allow_nan=False).encode("utf-8") + b"\n")


async def drain_stderr(stream: Any, ring: deque[bytes]) -> None:
    total = 0
    try:
        while chunk := await stream.read(4096):
            ring.append(chunk)
            total += len(chunk)
            while total > _STDERR_RING_BYTES and ring:
                total -= len(ring.popleft())
    except (asyncio.CancelledError, OSError):
        pass


def read_stderr_ring(session: WorkerSession) -> str:
    return b"".join(session.stderr_buf).decode("utf-8", errors="replace")[-2000:]


async def terminate_session(session: WorkerSession) -> None:
    # A dead-but-unreaped worker group yields EPERM on macOS, ESRCH elsewhere.
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(session.process.pid, signal.SIGKILL)
    with suppress(Exception):
        await session.process.wait()
    session.stderr_task.cancel()
    await asyncio.gather(session.stderr_task, return_exceptions=True)


async def spawn_worker(
    workspace: Path,
    wrapper: PtcCommandWrapper | None,
    env_override: dict[str, str] | None,
    error_factory: Callable[..., Exception],
    died_code: str,
    protocol_code: str,
) -> WorkerSession:
    """Spawn one isolated stdlib-only worker and wait for its ready handshake."""
    argv = [sys.executable, "-I", "-B", str(WORKER_SCRIPT)]
    if wrapper is not None:
        wrapped = wrapper.wrap_command(argv)
        argv = await wrapped if _inspect.isawaitable(wrapped) else wrapped
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=workspace,
        env=scrubbed_worker_env(env_override),
        stdin=PIPE,
        stdout=PIPE,
        stderr=PIPE,
        start_new_session=True,
        limit=1 << 26,
    )
    stderr_buf: deque[bytes] = deque()
    stderr_task = asyncio.create_task(drain_stderr(process.stderr, stderr_buf))
    session = WorkerSession(
        process, process.stdin, process.stdout, process.stderr, stderr_buf, stderr_task
    )
    try:
        ready_line = await asyncio.wait_for(session.stdout.readline(), timeout=15.0)
        if not ready_line:
            stderr = read_stderr_ring(session)
            raise error_factory(
                died_code, "worker exited during startup", stderr=stderr
            )
        ready = loads_strict(ready_line)
        ready_params = ready.get("params") if isinstance(ready, dict) else None
        if (
            not isinstance(ready, dict)
            or ready.get("method") != "worker.ready"
            or not isinstance(ready_params, dict)
            or ready_params.get("version") != _PROTOCOL_VERSION
        ):
            raise error_factory(protocol_code, "unexpected worker startup frame")
    except BaseException:
        await terminate_session(session)
        raise
    return session


async def request_abort(session: WorkerSession, rid: int) -> dict[str, Any]:
    """Ask a timed-out worker for its evidence; ``{}`` when it cannot answer."""
    try:
        async with asyncio.timeout(_ABORT_GRACE_SECONDS):
            write_frame(session.stdin, {"jsonrpc": "2.0", "method": "code.abort"})
            await session.stdin.drain()
            while line := await session.stdout.readline():
                frame = loads_strict(line)
                if not isinstance(frame, dict) or "method" in frame:
                    continue
                error = frame.get("error")
                if frame.get("id") == rid and isinstance(error, dict):
                    data = error.get("data")
                    return data if isinstance(data, dict) else {}
    except (OSError, ValueError, RuntimeError):
        pass
    return {}
