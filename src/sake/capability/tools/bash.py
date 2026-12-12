"""Bash core tool implementation."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from sake.agent.tools.types import ToolContext, ToolOutput, ToolTimeoutError
from sake.capability.jobs import JobLimitError
from sake.capability.tools.schemas import BashInput
from sake.capability.tools.utils import cap_text, coerce_input


@dataclass(frozen=True)
class BashDetach:
    """Seam allowing a foreground bash subprocess to detach into a background job."""

    event: asyncio.Event
    adopt: Callable[[asyncio.subprocess.Process, str, bytes], Awaitable[Any]]


async def _drain_stream(
    stream: asyncio.StreamReader | None,
    chunks: list[bytes],
    context: ToolContext | None,
    stream_name: str,
) -> None:
    if stream is None:
        return
    while chunk := await stream.read(8_192):
        chunks.append(chunk)
        if context is not None:
            text = chunk.decode("utf-8", errors="replace")
            if text:
                await context.on_update(text, {"stream": stream_name})


async def _finish_process(
    process: asyncio.subprocess.Process,
    stdout_chunks: list[bytes],
    stderr_chunks: list[bytes],
    context: ToolContext | None,
) -> None:
    await asyncio.gather(
        _drain_stream(process.stdout, stdout_chunks, context, "stdout"),
        _drain_stream(process.stderr, stderr_chunks, context, "stderr"),
    )
    await process.wait()


async def _cancel_task(task: asyncio.Task[Any]) -> None:
    if not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _detached_output(summary: Any, data: BashInput, duration: float) -> ToolOutput:
    job_id = summary.job_id
    pid = summary.pid
    content = (
        f"Moved running command to background as {job_id} (pid {pid}).\n"
        "Use job_output, job_wait, or job_kill to inspect or stop it."
    )
    return ToolOutput(
        content=content,
        metadata={
            "cmd": data.cmd,
            "cwd": data.cwd,
            "background": True,
            "job_id": job_id,
            "pid": pid,
            "spill_path": summary.spill_path,
            "duration_seconds": duration,
        },
    )


async def bash_tool(
    input_data: BaseModel,
    context: ToolContext | None = None,
    *,
    detach: BashDetach | None = None,
) -> ToolOutput:
    """Run a non-interactive shell command and capture bounded output."""
    data = coerce_input(input_data, BashInput)
    started = time.monotonic()
    # The child leads its own session/process group so killing it reaches every
    # descendant: a grandchild holding stdout would otherwise block draining
    # forever after the shell itself was killed.
    process = await asyncio.create_subprocess_shell(
        data.cmd,
        cwd=data.cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    run_task = asyncio.create_task(
        _finish_process(process, stdout_chunks, stderr_chunks, context)
    )
    detach_task = (
        asyncio.create_task(detach.event.wait()) if detach is not None else None
    )
    try:
        while True:
            remaining = data.timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError
            wait_set: set[asyncio.Task[Any]] = {run_task}
            if detach_task is not None:
                wait_set.add(detach_task)
            done, _ = await asyncio.wait(
                wait_set,
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise TimeoutError
            if run_task in done:
                await run_task
                break
            if detach is not None and detach_task is not None and detach_task in done:
                await _cancel_task(run_task)
                initial = b"".join(stdout_chunks) + b"".join(stderr_chunks)
                try:
                    summary = await detach.adopt(process, data.cmd, initial)
                except JobLimitError:
                    detach_task = None
                    run_task = asyncio.create_task(
                        _finish_process(process, stdout_chunks, stderr_chunks, context)
                    )
                    continue
                return _detached_output(summary, data, time.monotonic() - started)
    except TimeoutError as exc:
        await _cancel_task(run_task)
        if detach_task is not None:
            await _cancel_task(detach_task)
        await _kill_and_reap(process)
        duration = time.monotonic() - started
        raise ToolTimeoutError(
            f"command timed out after {data.timeout_seconds:g}s",
            metadata={
                "cmd": data.cmd,
                "cwd": data.cwd,
                "duration_seconds": duration,
                "timeout_seconds": data.timeout_seconds,
            },
        ) from exc
    except asyncio.CancelledError:
        await _cancel_task(run_task)
        if detach_task is not None:
            await _cancel_task(detach_task)
        await _kill_and_reap(process)
        raise
    finally:
        if detach_task is not None and not detach_task.done():
            await _cancel_task(detach_task)

    duration = time.monotonic() - started
    stdout = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    content = _format_bash_content(stdout, stderr, process.returncode)
    return ToolOutput(
        content=content,
        metadata={
            "cmd": data.cmd,
            "cwd": data.cwd,
            "exit_code": process.returncode,
            "duration_seconds": duration,
            "stdout": cap_text(stdout, data.max_output_bytes)[0],
            "stderr": cap_text(stderr, data.max_output_bytes)[0],
        },
    )


def _format_bash_content(stdout: str, stderr: str, exit_code: int | None) -> str:
    parts: list[str] = []
    if exit_code not in (0, None):
        # Leading so head-truncation of a huge stream keeps the failure signal.
        parts.append(f"command failed: exit code {exit_code}")
    if stdout:
        parts.append(stdout)
    if stderr:
        parts.append(f"stderr:\n{stderr}")
    return "\n".join(parts)


async def _kill_and_reap(process: asyncio.subprocess.Process) -> None:
    """SIGKILL the child's process group, then reap the child."""
    killpg = getattr(os, "killpg", None)
    if killpg is None:  # pragma: no cover - Windows has no process groups
        process.kill()
    else:
        with suppress(ProcessLookupError):
            killpg(process.pid, signal.SIGKILL)
    await process.wait()
