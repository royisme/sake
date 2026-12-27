"""Bash core tool implementation."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from sake.agent.tools.types import ToolContext, ToolOutput, ToolTimeoutError
from sake.capability.jobs import JobLimitError
from sake.capability.tools.schemas import BashInput
from sake.capability.tools.shell import resolve_shell
from sake.capability.tools.subprocess_io import (
    DEFAULT_CAPTURE_MAX_BYTES,
    READ_CHUNK_BYTES,
    BoundedStreamBuffer,
    UpdateRelay,
    cancel_task,
    format_bash_content,
    format_capture_notice,
    format_partial_output,
    kill_and_reap,
)
from sake.capability.tools.utils import cap_text, coerce_input

_POST_EXIT_DRAIN_IDLE_SECONDS = 0.1
_POST_EXIT_DRAIN_MAX_SECONDS = 0.5
_STREAM_LIMIT = 64 * 1024
_format_bash_content = format_bash_content


class _ExitNotifyingProtocol(asyncio.subprocess.SubprocessStreamProtocol):
    # asyncio.Process.wait() waits for both process exit and pipe EOF; signal
    # process exit directly so lingering grandchildren holding stdio fds cannot
    # keep the shell call blocked until timeout.

    def __init__(
        self,
        exited: asyncio.Event,
        *,
        limit: int,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        super().__init__(limit=limit, loop=loop)
        self._exited = exited

    def process_exited(self) -> None:
        super().process_exited()
        self._exited.set()


@dataclass(frozen=True)
class BashDetach:
    """Seam allowing a foreground bash subprocess to detach into a background job."""

    event: asyncio.Event
    adopt: Callable[[asyncio.subprocess.Process, str, bytes], Awaitable[Any]]


async def _drain_stream(
    stream: asyncio.StreamReader | None,
    buf: BoundedStreamBuffer,
    stream_name: str,
    last_activity: list[float],
    relay: UpdateRelay | None,
) -> None:
    if stream is None:
        return
    while chunk := await stream.read(READ_CHUNK_BYTES):
        # Record bytes before pushing to relay so detach/timeout never loses them.
        buf.append(chunk)
        last_activity[0] = time.monotonic()
        if relay is not None:
            relay.push(stream_name, chunk)


async def _drain_after_exit(
    process: asyncio.subprocess.Process,
    transport: asyncio.SubprocessTransport,
    stdout_task: asyncio.Task[Any],
    stderr_task: asyncio.Task[Any],
    last_activity: list[float],
) -> None:
    pending: set[asyncio.Task[Any]] = set()
    for task in (stdout_task, stderr_task):
        if task.done():
            task.result()
        else:
            pending.add(task)

    try:
        if pending:
            exit_time = time.monotonic()
            last_activity[0] = max(last_activity[0], exit_time)
            hard_deadline = exit_time + _POST_EXIT_DRAIN_MAX_SECONDS
            while pending:
                now = time.monotonic()
                timeout = min(
                    last_activity[0] + _POST_EXIT_DRAIN_IDLE_SECONDS - now,
                    hard_deadline - now,
                )
                if timeout <= 0:
                    break
                done, _ = await asyncio.wait(
                    pending,
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    now = time.monotonic()
                    if (
                        now - last_activity[0] >= _POST_EXIT_DRAIN_IDLE_SECONDS
                        or now >= hard_deadline
                    ):
                        break
                    continue
                for task in done:
                    pending.discard(task)
                    task.result()
    finally:
        for task in (stdout_task, stderr_task):
            await cancel_task(task)

    if pending:
        # Shell has already exited (returncode is set); closing releases our
        # pipe read ends so we return promptly. Surviving background children
        # with unredirected stdio will receive SIGPIPE if they write later.
        transport.close()
    else:
        await process.wait()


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
    max_capture_bytes: int | None = DEFAULT_CAPTURE_MAX_BYTES,
) -> ToolOutput:
    """Run a non-interactive shell command and capture bounded output."""
    data = coerce_input(input_data, BashInput)
    started = time.monotonic()
    # The child leads its own session/process group so killing it reaches every
    # descendant: a grandchild holding stdout would otherwise block draining
    # forever after the shell itself was killed.
    loop = asyncio.get_running_loop()
    exited = asyncio.Event()
    transport, protocol = await loop.subprocess_exec(
        lambda: _ExitNotifyingProtocol(exited, limit=_STREAM_LIMIT, loop=loop),
        resolve_shell(),
        "-c",
        data.cmd,
        cwd=data.cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    process = asyncio.subprocess.Process(transport, protocol, loop)
    stdout_buf = BoundedStreamBuffer(max_capture_bytes)
    stderr_buf = BoundedStreamBuffer(max_capture_bytes)
    last_activity = [time.monotonic()]
    relay = UpdateRelay(context.on_update) if context is not None else None
    stdout_task = asyncio.create_task(
        _drain_stream(process.stdout, stdout_buf, "stdout", last_activity, relay)
    )
    stderr_task = asyncio.create_task(
        _drain_stream(process.stderr, stderr_buf, "stderr", last_activity, relay)
    )
    exit_task = asyncio.create_task(exited.wait())
    detach_task = (
        asyncio.create_task(detach.event.wait()) if detach is not None else None
    )
    transferred = False
    try:
        while not exited.is_set():
            remaining = data.timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError
            wait_set: set[asyncio.Task[Any]] = {exit_task}
            if detach_task is not None:
                wait_set.add(detach_task)
            if relay is not None and not relay.task.done():
                wait_set.add(relay.task)
            done, _ = await asyncio.wait(
                wait_set,
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise TimeoutError
            if relay is not None and relay.task in done:
                await relay.task
            if exit_task in done:
                break
            if detach is not None and detach_task is not None and detach_task in done:
                await cancel_task(stdout_task)
                await cancel_task(stderr_task)
                if relay is not None:
                    await relay.cancel()
                initial = stdout_buf.to_bytes() + stderr_buf.to_bytes()
                try:
                    summary = await detach.adopt(process, data.cmd, initial)
                except JobLimitError:
                    detach_task = None
                    relay = (
                        UpdateRelay(context.on_update) if context is not None else None
                    )
                    stdout_task = asyncio.create_task(
                        _drain_stream(
                            process.stdout, stdout_buf, "stdout", last_activity, relay
                        )
                    )
                    stderr_task = asyncio.create_task(
                        _drain_stream(
                            process.stderr, stderr_buf, "stderr", last_activity, relay
                        )
                    )
                    continue
                transferred = True
                return _detached_output(summary, data, time.monotonic() - started)
    except BaseException as exc:
        try:
            await cancel_task(exit_task)
            await cancel_task(stdout_task)
            await cancel_task(stderr_task)
            if relay is not None:
                await relay.cancel()
            await cancel_task(detach_task)
        finally:
            if not transferred:
                await kill_and_reap(
                    process,
                    stdout_buf=stdout_buf if isinstance(exc, TimeoutError) else None,
                    stderr_buf=stderr_buf if isinstance(exc, TimeoutError) else None,
                )
        if isinstance(exc, TimeoutError):
            duration = time.monotonic() - started
            partial = await asyncio.to_thread(
                format_partial_output, stdout_buf, stderr_buf
            )
            raise ToolTimeoutError(
                f"command timed out after {data.timeout_seconds:g}s",
                metadata={
                    "cmd": data.cmd,
                    "cwd": data.cwd,
                    "duration_seconds": duration,
                    "timeout_seconds": data.timeout_seconds,
                },
                partial_output=partial,
            ) from exc
        raise
    finally:
        await cancel_task(exit_task)
        await cancel_task(detach_task)

    # Shell exited before the deadline; post-exit drain never times out or kills.
    try:
        await _drain_after_exit(
            process, transport, stdout_task, stderr_task, last_activity
        )
        if relay is not None:
            await relay.finish()
    except BaseException:
        try:
            await cancel_task(stdout_task)
            await cancel_task(stderr_task)
            if relay is not None:
                await relay.cancel()
        finally:
            if process.returncode is None:
                await kill_and_reap(process)
            else:
                transport.close()
        raise

    duration = time.monotonic() - started
    stdout = stdout_buf.to_bytes().decode("utf-8", errors="replace")
    stderr = stderr_buf.to_bytes().decode("utf-8", errors="replace")
    content = format_bash_content(stdout, stderr, process.returncode)
    notice, capture_meta = format_capture_notice(
        stdout_buf.total_bytes + stderr_buf.total_bytes,
        stdout_buf.omitted_bytes + stderr_buf.omitted_bytes,
    )
    if notice is not None:
        content = f"{notice}\n{content}" if content else notice
    return ToolOutput(
        content=content,
        metadata={
            "cmd": data.cmd,
            "cwd": data.cwd,
            "exit_code": process.returncode,
            "duration_seconds": duration,
            "stdout": cap_text(stdout, data.max_output_bytes)[0],
            "stderr": cap_text(stderr, data.max_output_bytes)[0],
            **capture_meta,
        },
    )
