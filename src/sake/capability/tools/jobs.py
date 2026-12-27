"""Model-facing tool adapters for LocalJobManager."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, Field

from sake.agent.tools.types import (
    PathAction,
    ToolContext,
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.jobs import (
    JobLimitError,
    JobOutputChunk,
    JobSummary,
    LocalJobManager,
)
from sake.capability.tools.utils import coerce_input

_T = TypeVar("_T")


class JobStartInput(BaseModel):
    command: str
    cwd: str | None = None
    env: dict[str, str] | None = None


class JobOutputInput(BaseModel):
    job_id: str
    cursor: int | None = Field(default=None, ge=0)
    max_bytes: int = Field(default=16_384, gt=0)
    advance_cursor: bool = True


class JobWaitInput(BaseModel):
    job_id: str
    timeout_seconds: float = Field(default=30.0, gt=0)


class JobKillInput(BaseModel):
    job_id: str


def create_job_tools(
    manager: LocalJobManager,
    *,
    owner_id: str = "default",
) -> list[ToolDefinition]:
    """Create the four model-visible background job tools bound to manager."""

    async def job_start(
        input_data: BaseModel, context: ToolContext | None = None
    ) -> ToolOutput:
        del context
        data = coerce_input(input_data, JobStartInput)
        summary = await _run_job_call(
            lambda: manager.start(
                data.command,
                owner_id=owner_id,
                cwd=Path(data.cwd) if data.cwd is not None else None,
                env=data.env,
            ),
            {"owner_id": owner_id},
        )
        return ToolOutput(
            content=_format_summary(summary),
            metadata=summary.model_dump(mode="json"),
        )

    async def job_output(
        input_data: BaseModel, context: ToolContext | None = None
    ) -> ToolOutput:
        del context
        data = coerce_input(input_data, JobOutputInput)
        chunk = await _run_job_call(
            lambda: manager.read_output(
                data.job_id,
                cursor=data.cursor,
                max_bytes=data.max_bytes,
                advance_cursor=data.advance_cursor,
            ),
            {"job_id": data.job_id},
        )
        return ToolOutput(
            content=_format_chunk(chunk),
            metadata=chunk.model_dump(mode="json"),
        )

    async def job_wait(
        input_data: BaseModel, context: ToolContext | None = None
    ) -> ToolOutput:
        del context
        data = coerce_input(input_data, JobWaitInput)
        summary = await _run_job_call(
            lambda: manager.wait(data.job_id, timeout_seconds=data.timeout_seconds),
            {"job_id": data.job_id},
        )
        return ToolOutput(
            content=_format_summary(summary),
            metadata=summary.model_dump(mode="json"),
        )

    async def job_kill(
        input_data: BaseModel, context: ToolContext | None = None
    ) -> ToolOutput:
        del context
        data = coerce_input(input_data, JobKillInput)
        summary = await _run_job_call(
            lambda: manager.kill(data.job_id),
            {"job_id": data.job_id},
        )
        return ToolOutput(
            content=_format_summary(summary),
            metadata=summary.model_dump(mode="json"),
        )

    return [
        ToolDefinition(
            name="job_start",
            description=(
                "Start a shell command as a background job and return its job_id "
                "and status at once. Use it for commands that outlast bash's "
                "timeout (30 s by default) or that should run while you do other "
                "work: dev servers, watchers, long builds. Read output with "
                "job_output, wait with job_wait, stop with job_kill."
            ),
            input_model=JobStartInput,
            handler=job_start,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.RUN_SHELL,
            paths=lambda a: [a.cwd] if a.cwd else [],
            path_action=PathAction.CWD,
        ),
        ToolDefinition(
            name="job_output",
            description=(
                "Read unread output incrementally from a background job using its "
                "model cursor without repeating previously read bytes."
            ),
            input_model=JobOutputInput,
            handler=job_output,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
        ),
        ToolDefinition(
            name="job_wait",
            description=(
                "Wait up to timeout_seconds for a background job to finish and return "
                "its current summary."
            ),
            input_model=JobWaitInput,
            handler=job_wait,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
        ),
        ToolDefinition(
            name="job_kill",
            description="Kill a running background job and its entire process group.",
            input_model=JobKillInput,
            handler=job_kill,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.RUN_SHELL,
        ),
    ]


async def _run_job_call(
    action: Callable[[], Awaitable[_T]],
    context_meta: dict[str, str],
) -> _T:
    try:
        return await action()
    except (JobLimitError, KeyError, OSError, ValueError) as exc:
        msg = f"unknown job: {exc.args[0]}" if isinstance(exc, KeyError) else str(exc)
        raise ToolExecutionError(
            msg,
            metadata={"error": type(exc).__name__, **context_meta},
        ) from exc


def _format_summary(summary: JobSummary) -> str:
    lines = [
        f"job_id: {summary.job_id}",
        f"status: {summary.status}",
        f"owner_id: {summary.owner_id}",
        f"pid: {summary.pid}",
        f"exit_code: {summary.exit_code}",
        f"total_bytes: {summary.total_bytes}",
        f"unread_bytes: {summary.unread_bytes}",
    ]
    if summary.spill_path is not None:
        lines.append(f"spill_path: {summary.spill_path}")
    return "\n".join(lines)


def _format_chunk(chunk: JobOutputChunk) -> str:
    header = (
        f"job_id={chunk.job_id} status={chunk.status} "
        f"cursor={chunk.cursor}..{chunk.next_cursor} has_more={chunk.has_more}"
    )
    if chunk.exit_code is not None:
        header += f" exit_code={chunk.exit_code}"
    lines = [header]
    if chunk.dropped_bytes > 0:
        location = f"; full log: {chunk.spill_path}" if chunk.spill_path else ""
        lines.append(f"[dropped {chunk.dropped_bytes} bytes{location}]")
    if chunk.content:
        lines.append(chunk.content)
    elif chunk.dropped_bytes == 0:
        lines.append("(no new output)")
    return "\n".join(lines)
