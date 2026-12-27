"""Subprocess and formatting helpers shared by ``SshOperations``."""

from __future__ import annotations

import asyncio
import posixpath
from contextlib import suppress
from typing import Any, NamedTuple

from sake.agent.tools.types import ToolExecutionError
from sake.capability.tools.subprocess_io import (
    DEFAULT_CAPTURE_MAX_BYTES,
    READ_CHUNK_BYTES,
    BoundedStreamBuffer,
    UpdateRelay,
    cancel_task,
    format_capture_notice,
    format_partial_output,
    kill_and_reap,
)

_BoundedStreamBuffer = BoundedStreamBuffer
_UpdateRelay = UpdateRelay
_cancel_task = cancel_task
_format_partial_output = format_partial_output
_kill_and_reap = kill_and_reap

__all__ = [
    "DEFAULT_CAPTURE_MAX_BYTES",
    "SshExecResult",
    "_BoundedStreamBuffer",
    "_UpdateRelay",
    "_cancel_task",
    "_check_exit",
    "_drain",
    "_feed_stdin",
    "_format_partial_output",
    "_kill_and_reap",
    "_norm_abs",
    "format_capture_notice",
]


class SshExecResult(NamedTuple):
    """Result of one remote SSH command."""

    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    cwd: str
    raw_total_bytes: int = 0
    omitted_bytes: int = 0


def _norm_abs(path: str) -> str:
    if "\x00" in path or not path.startswith("/"):
        raise ValueError(f"remote_workspace must be an absolute POSIX path: {path!r}")
    norm = posixpath.normpath(path)
    return norm[1:] if norm.startswith("//") and not norm.startswith("///") else norm


def _check_exit(res: SshExecResult, path: str, noun: str) -> None:
    if res.exit_code == 0:
        return
    parent = posixpath.dirname(path)
    msgs = {
        44: f"{noun} does not exist: {path}",
        45: f"path is not a {noun}: {path}",
        46: f"refusing to overwrite existing file: {path}",
        47: f"parent directory does not exist: {parent}",
    }
    detail = res.stderr.strip() or f"exit code {res.exit_code}"
    msg = msgs.get(res.exit_code, f"{noun} failed for {path}: {detail}")
    meta: dict[str, Any] = {"path": path, "exit_code": res.exit_code}
    if res.exit_code == 47:
        meta["parent"] = parent
    raise ToolExecutionError(msg, metadata=meta)


async def _feed_stdin(stdin: asyncio.StreamWriter | None, data: bytes | None) -> None:
    if data is None or stdin is None:
        return
    try:
        stdin.write(data)
        await stdin.drain()
    except OSError:
        pass
    finally:
        stdin.close()
        with suppress(OSError):
            await stdin.wait_closed()


async def _drain(
    stream: asyncio.StreamReader | None,
    name: str,
    buf: BoundedStreamBuffer,
    relay: UpdateRelay | None,
) -> None:
    if stream is None:
        return
    while chunk := await stream.read(READ_CHUNK_BYTES):
        buf.append(chunk)
        if relay is not None:
            relay.push(name, chunk)
