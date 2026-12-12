"""Helper functions for ToolExecutor and the tool execution pipeline."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from sake.agent.runtime.spill import SpillPolicy, SpillRef, persist
from sake.agent.runtime.types import ToolExecutionStatus
from sake.agent.tools import (
    ToolContext,
    ToolDefinition,
    ToolOutput,
    ToolRegistry,
    ToolResult,
    ToolSideEffect,
)
from sake.provider.types import ChatCompletionMessageToolCall


def batch_has_side_effects(
    tools: ToolRegistry,
    tool_calls: list[ChatCompletionMessageToolCall],
) -> bool:
    """Return whether any tool call in ``tool_calls`` has external side effects."""
    for tool_call in tool_calls:
        try:
            side_effect = tools.get(tool_call.function.name).side_effect
        except KeyError:
            continue
        if side_effect not in (ToolSideEffect.NONE, ToolSideEffect.READ):
            return True
    return False


def batch_is_concurrent(
    tools: ToolRegistry,
    tool_calls: list[ChatCompletionMessageToolCall],
) -> bool:
    """Return whether all calls in ``tool_calls`` can safely run concurrently."""
    for tool_call in tool_calls:
        try:
            side_effect = tools.get(tool_call.function.name).side_effect
        except KeyError:
            continue
        if side_effect in (ToolSideEffect.WRITE, ToolSideEffect.GIT):
            return False
    return True


async def run_tool_batch(
    tool_calls: list[ChatCompletionMessageToolCall],
    execute_one: Callable[
        [ChatCompletionMessageToolCall], Coroutine[Any, Any, ToolResult]
    ],
    record: Callable[[ToolResult], object],
    *,
    concurrent: bool,
) -> list[ToolResult]:
    """Run a batch, recording each result as soon as that call finishes.

    ``concurrent`` is the caller's decision (only all-read batches qualify);
    results are returned in the model's requested order either way. On
    cancellation or an error, every call that produced no result first gets a
    synthetic interrupted result recorded, so the tape never ends with an
    assistant ``tool_calls`` entry that has no matching ``role="tool"`` reply.
    """
    ordered: list[ToolResult | None] = [None] * len(tool_calls)

    def finish(index: int, result: ToolResult) -> None:
        ordered[index] = result
        record(result)

    def finish_missing() -> None:
        for index, tool_call in enumerate(tool_calls):
            if ordered[index] is None:
                finish(index, interrupted_result(tool_call))

    if not concurrent:
        try:
            for index, tool_call in enumerate(tool_calls):
                finish(index, await execute_one(tool_call))
        except BaseException:
            finish_missing()
            raise
        return [result for result in ordered if result is not None]

    tasks = [asyncio.create_task(execute_one(call)) for call in tool_calls]
    index_by_task = {task: index for index, task in enumerate(tasks)}
    pending: set[asyncio.Task[ToolResult]] = set(tasks)
    try:
        while pending:
            done, pending = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED,
            )
            errors: list[BaseException] = []
            for task in done:
                index = index_by_task[task]
                if task.cancelled():
                    finish(index, interrupted_result(tool_calls[index]))
                    continue
                error = task.exception()
                if error is not None:
                    errors.append(error)
                    continue
                finish(index, task.result())
            if errors:
                raise errors[0]
    except BaseException:
        # Real results for calls that completed before the abort are recovered
        # and taped; the rest get synthetics, even if a second cancellation
        # interrupts the cleanup awaits.
        try:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in pending:
                if not task.cancelled() and task.exception() is None:
                    finish(index_by_task[task], task.result())
        finally:
            finish_missing()
        raise
    finish_missing()
    return [result for result in ordered if result is not None]


async def call_handler(
    handler: Any, arguments: Any, context: ToolContext
) -> ToolOutput:
    """Call either a legacy one-arg handler or a context-aware handler."""
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return await handler(arguments)
    parameters = list(signature.parameters.values())
    accepts_context = (
        any(
            parameter.kind == inspect.Parameter.VAR_POSITIONAL
            for parameter in parameters
        )
        or len(parameters) >= 2
    )
    if accepts_context:
        return await handler(arguments, context)
    return await handler(arguments)


def decode_arguments(text: str | None) -> dict[str, Any] | None:
    """Return the object form of a tool call's JSON arguments, else None."""
    try:
        parsed = json.loads(text or "{}")
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def resolve_call(
    tools: ToolRegistry,
    tool_call: ChatCompletionMessageToolCall,
    started: float,
) -> ToolResult | tuple[ToolDefinition, Any]:
    """Look up the tool and validate its arguments into the input model."""
    tool_name = tool_call.function.name
    try:
        definition = tools.get(tool_name)
    except KeyError:
        return error_result(
            tool_call,
            ToolExecutionStatus.UNKNOWN_TOOL,
            {"error": "unknown_tool", "tool": tool_name},
            fatal=True,
            started=started,
        )
    try:
        raw_arguments = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError as exc:
        return error_result(
            tool_call,
            ToolExecutionStatus.INVALID_ARGUMENTS,
            {"error": "invalid_json", "message": str(exc)},
            started=started,
        )
    if not isinstance(raw_arguments, dict):
        return error_result(
            tool_call,
            ToolExecutionStatus.INVALID_ARGUMENTS,
            {"error": "arguments_must_be_object"},
            started=started,
        )
    try:
        return definition, definition.input_model.model_validate(raw_arguments)
    except ValidationError as exc:
        return error_result(
            tool_call,
            ToolExecutionStatus.INVALID_ARGUMENTS,
            {"error": "validation_error", "message": str(exc)},
            started=started,
        )


def error_result(
    tool_call: ChatCompletionMessageToolCall,
    status: ToolExecutionStatus,
    content: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
    fatal: bool = False,
    started: float,
) -> ToolResult:
    data = dict(metadata or {})
    data["duration_ms"] = duration_ms(started)
    return ToolResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.function.name,
        status=status.value,
        content=json.dumps(content, sort_keys=True),
        metadata=data,
        fatal=fatal,
    )


def escaped_result(
    tool_call: ChatCompletionMessageToolCall, path: str, started: float
) -> ToolResult:
    return error_result(
        tool_call,
        ToolExecutionStatus.DENIED,
        {
            "error": "path_escapes_workspace",
            "path": path,
            "tool": tool_call.function.name,
        },
        started=started,
    )


def denied_result(
    tool_call: ChatCompletionMessageToolCall, decision: Any, started: float
) -> ToolResult:
    return error_result(
        tool_call,
        ToolExecutionStatus.DENIED,
        {
            "error": "tool_call_denied",
            "reason": decision.reason,
            "tool": tool_call.function.name,
        },
        metadata=decision.metadata,
        fatal=decision.fatal,
        started=started,
    )


def failure_result(
    tool_call: ChatCompletionMessageToolCall, exc: Exception, started: float
) -> ToolResult:
    timed_out = isinstance(exc, TimeoutError)
    return error_result(
        tool_call,
        ToolExecutionStatus.TIMEOUT if timed_out else ToolExecutionStatus.ERROR,
        {
            "error": "tool_timeout" if timed_out else type(exc).__name__,
            "message": str(exc),
        },
        metadata=getattr(exc, "metadata", None),
        fatal=getattr(exc, "fatal", False),
        started=started,
    )


def spilled_result(
    tool_call: ChatCompletionMessageToolCall,
    output: ToolOutput,
    content: str,
    ref: SpillRef | None,
    max_bytes: int,
    started: float,
) -> ToolResult:
    metadata = dict(output.metadata)
    metadata["duration_ms"] = duration_ms(started)
    if ref is not None:
        metadata.update(ref.model_dump())
        metadata["spill_ref"] = ref.model_dump()
        metadata["max_bytes"] = max_bytes
    status = ToolExecutionStatus.OK
    if tool_call.function.name == "bash" and metadata.get("exit_code") not in (0, None):
        status = ToolExecutionStatus.ERROR
    return ToolResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.function.name,
        status=status.value,
        content=content,
        metadata=metadata,
        images=list(output.images),
        terminate=output.terminate,
    )


def interrupted_result(tool_call: ChatCompletionMessageToolCall) -> ToolResult:
    """Build a synthetic result for a call cancelled before it produced one.

    The tape must never end a batch with an assistant ``tool_calls`` entry that
    has no matching ``role="tool"`` reply: providers reject such a history, so a
    cancelled batch still gets one result per call id.
    """
    return ToolResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.function.name,
        status=ToolExecutionStatus.ERROR.value,
        content=json.dumps(
            {
                "error": "cancelled",
                "message": "tool call interrupted before completion",
                "tool": tool_call.function.name,
            },
            sort_keys=True,
        ),
        metadata={"duration_ms": 0},
    )


def duration_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def timeout_for(
    definition: ToolDefinition, arguments: Any, default_seconds: float
) -> float:
    """Return the executor guard timeout for one call.

    The guard must never pre-empt the tool's own timeout: a model may ask
    bash for more than the definition's default, and cancelling early would
    abandon the child process bash itself would have killed.
    """
    timeout = float(definition.timeout_seconds or default_seconds)
    requested = getattr(arguments, "timeout_seconds", None)
    if isinstance(requested, (int, float)) and requested > 0:
        timeout = max(timeout, float(requested))
    return timeout


def first_escape(
    definition: ToolDefinition, arguments: Any, workspace: Path | None
) -> str | None:
    """Return the first argument path that escapes the workspace, else None."""
    if definition.paths is None or workspace is None:
        return None
    for candidate in definition.paths(arguments):
        if not _within_workspace(workspace, candidate):
            return candidate
    return None


def absolute_paths(
    definition: ToolDefinition, arguments: Any, workspace: Path | None
) -> list[str]:
    """Return the call's paths as normalized absolute paths."""
    if definition.paths is None or workspace is None:
        return []
    return [
        _normalize(workspace, candidate) for candidate in definition.paths(arguments)
    ]


def _normalize(workspace: Path, candidate: str) -> str:
    path = Path(candidate)
    return str((path if path.is_absolute() else workspace / path).resolve())


def arguments_summary(arguments: Any) -> str:
    if hasattr(arguments, "model_dump"):
        data = arguments.model_dump(mode="json")
    else:
        data = arguments
    text = json.dumps(data, sort_keys=True, default=str)
    if len(text) <= 2_000:
        return text
    return text[:2_000] + "...[truncated]"


def cap_text(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    return encoded[:max_bytes].decode("utf-8", errors="ignore"), True


def stash_overflow(workspace: Path, call_id: str, text: str) -> Path | None:
    """Write the full tool output to a sidecar artifact file."""
    return persist(workspace, call_id, text, None, SpillPolicy())


def _within_workspace(workspace: Path, candidate: str) -> bool:
    root = workspace.resolve()
    target = Path(candidate)
    target = target if target.is_absolute() else root / target
    try:
        target.resolve().relative_to(root)
    except ValueError:
        return False
    return True
