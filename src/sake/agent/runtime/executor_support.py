"""Helper functions for ToolExecutor and the tool execution pipeline."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from sake.agent.runtime.executor_errors import (
    HookRewriteInvalid,
    denied_result,
    duration_ms,
    effective_max_output_bytes,
    error_result,
    escaped_result,
    failure_result,
    handle_execution_error,
    spilled_result,
    timeout_partial_result,
    validation_error_result,
)
from sake.agent.runtime.executor_results import interrupted_result
from sake.agent.runtime.roots import AccessRoots, PathAction
from sake.agent.runtime.spill import (
    PERSIST_GATE,
    SESSION_ID_PROVIDER,
    SpillPolicy,
    SpillStore,
    persist,
)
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

GUARD_GRACE_SECONDS = 5.0

__all__ = [
    "GUARD_GRACE_SECONDS",
    "HookRewriteInvalid",
    "absolute_paths",
    "arguments_summary",
    "base_timeout_for",
    "batch_has_side_effects",
    "batch_is_concurrent",
    "call_handler",
    "cap_text",
    "decode_arguments",
    "denied_result",
    "duration_ms",
    "effective_max_output_bytes",
    "error_result",
    "escape_denied",
    "escaped_result",
    "failure_result",
    "first_escape",
    "handle_execution_error",
    "interrupted_result",
    "resolve_call",
    "run_guarded_handler",
    "run_tool_batch",
    "spilled_result",
    "stash_overflow",
    "timeout_for",
    "timeout_partial_result",
    "validation_error_result",
]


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
        result = validation_error_result(
            tool_call.id, tool_call.function.name, definition, exc
        )
        return result.model_copy(
            update={
                "metadata": {**result.metadata, "duration_ms": duration_ms(started)}
            }
        )


def _requested_timeout(arguments: Any) -> float | None:
    requested = getattr(arguments, "timeout_seconds", None)
    if (
        isinstance(requested, (int, float))
        and not isinstance(requested, bool)
        and requested > 0
    ):
        return float(requested)
    return None


def _resolved_timeout(definition: ToolDefinition, arguments: Any) -> float | None:
    if definition.timeout_resolver is None:
        return None
    resolved = definition.timeout_resolver(arguments)
    if (
        isinstance(resolved, (int, float))
        and not isinstance(resolved, bool)
        and resolved > 0
    ):
        return float(resolved)
    return None


def base_timeout_for(
    definition: ToolDefinition, arguments: Any, default_seconds: float
) -> float:
    """Return the tool's own timeout budget without outer guard grace.

    A definition ``timeout_resolver`` budget is authoritative when it
    resolves: configuration owns the ceiling, so a ``timeout_seconds``
    argument cannot raise it. Without a resolver, fall back to the static
    definition budget, raised by a positive ``timeout_seconds`` argument.
    """
    resolved = _resolved_timeout(definition, arguments)
    if resolved is not None:
        return resolved
    timeout = float(definition.timeout_seconds or default_seconds)
    requested = _requested_timeout(arguments)
    if requested is not None:
        return max(timeout, requested)
    return timeout


def timeout_for(
    definition: ToolDefinition, arguments: Any, default_seconds: float
) -> float:
    """Return the executor guard timeout for one call.

    Self-timed tools — those carrying a positive ``timeout_seconds``
    argument or a ``timeout_resolver`` — enforce their own timeout and
    cleanup, so add ``GUARD_GRACE_SECONDS`` and let the outer guard act only
    as a backstop after the tool's own timeout and partial-output capture.
    """
    budget = base_timeout_for(definition, arguments, default_seconds)
    if (
        definition.timeout_resolver is not None
        or _requested_timeout(arguments) is not None
    ):
        return budget + GUARD_GRACE_SECONDS
    return budget


def first_escape(
    definition: ToolDefinition,
    arguments: Any,
    roots: AccessRoots | Path | None,
) -> str | None:
    """Return the first argument path rejected by ``roots``, else None."""
    if definition.paths is None or roots is None:
        return None
    access = roots if isinstance(roots, AccessRoots) else AccessRoots(primary=roots)
    action = definition.path_action or PathAction.READ
    for candidate in definition.paths(arguments):
        if access.check(candidate, action=action) is None:
            return candidate
    return None


def escape_denied(
    tool_call: ChatCompletionMessageToolCall,
    definition: ToolDefinition,
    arguments: Any,
    roots: AccessRoots,
    started: float,
    *,
    allow_read_grant: bool,
    can_add_read_dir: bool = False,
) -> ToolResult | None:
    """Return a denied ToolResult if any argument path escapes ``roots``."""
    escape = first_escape(definition, arguments, roots)
    if escape is None:
        return None
    return escaped_result(
        tool_call,
        escape,
        started,
        roots=roots,
        action=definition.path_action or PathAction.READ,
        allow_read_grant=allow_read_grant,
        can_add_read_dir=can_add_read_dir,
    )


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
    with contextlib.suppress(RuntimeError):
        path = path.expanduser()
    return str((path if path.is_absolute() else workspace / path).resolve())


def arguments_summary(arguments: Any) -> str:
    """Return a bounded JSON summary of validated tool arguments."""
    if hasattr(arguments, "model_dump"):
        data = arguments.model_dump(mode="json")
    else:
        data = arguments
    text = json.dumps(data, sort_keys=True, default=str)
    if len(text) <= 2_000:
        return text
    return text[:2_000] + "...[truncated]"


def cap_text(text: str, max_bytes: int) -> tuple[str, bool]:
    """Truncate UTF-8 text to ``max_bytes``, returning ``(text, truncated)``."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    return encoded[:max_bytes].decode("utf-8", errors="ignore"), True


def stash_overflow(workspace: Path, call_id: str, text: str) -> Path | None:
    """Write the full tool output to a sidecar artifact file."""
    return persist(workspace, call_id, text, None, SpillPolicy())


async def run_guarded_handler(
    spill: SpillStore,
    workspace: Path,
    tool_call: ChatCompletionMessageToolCall,
    definition: ToolDefinition,
    arguments: Any,
    started: float,
    *,
    default_timeout_seconds: float,
    on_update: Callable[[str, dict[str, Any] | None], Any],
    allow_spill: bool = True,
    max_result_bytes: int | None = None,
) -> ToolOutput | ToolResult:
    """Run one handler with split tool budget and outer guard timeout."""
    tool_budget = base_timeout_for(definition, arguments, default_timeout_seconds)
    guard_timeout = timeout_for(definition, arguments, default_timeout_seconds)
    cancel_event = asyncio.Event()
    context = ToolContext(
        tool_call_id=tool_call.id,
        on_update=on_update,
        cancel_event=cancel_event,
        timeout_seconds=tool_budget,
    )
    token = PERSIST_GATE.set(spill.gate())
    sid_token = SESSION_ID_PROVIDER.set(spill.resolve_session_id)
    try:
        task = asyncio.create_task(call_handler(definition.handler, arguments, context))
    finally:
        SESSION_ID_PROVIDER.reset(sid_token)
        PERSIST_GATE.reset(token)
    try:
        try:
            done, _ = await asyncio.wait({task}, timeout=guard_timeout)
            if task not in done:
                # Signal cancel_event before task.cancel() so handlers inspecting
                # it inside CancelledError cleanup observe the timeout signal.
                cancel_event.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise TimeoutError(f"tool timed out after {guard_timeout:g}s")
            return task.result()
        except asyncio.CancelledError:
            cancel_event.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
    except Exception as exc:
        return await handle_execution_error(
            spill,
            workspace,
            tool_call,
            definition,
            arguments,
            exc,
            started,
            allow_spill=allow_spill,
            max_result_bytes=max_result_bytes,
        )
