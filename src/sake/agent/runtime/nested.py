"""Nested tool dispatch for orchestrated tools (e.g. ``run_code``)."""

from __future__ import annotations

import contextvars
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from sake.agent.runtime.events import AfterToolCall
from sake.agent.runtime.executor_support import (
    HookRewriteInvalid,
    duration_ms,
    validation_error_result,
)
from sake.agent.tools.types import (
    PathAction,
    ToolDefinition,
    ToolResult,
    ToolSideEffect,
)
from sake.provider.types import ChatCompletionMessageToolCall, Function
from sake.redact import redact_text

if TYPE_CHECKING:
    from sake.agent.runtime.executor import ToolExecutor

DEFAULT_MAX_NESTED_BYTES = 8 * 1024 * 1024

_ACTIVE_NESTED_CALL: contextvars.ContextVar[tuple[int, str] | None] = (
    contextvars.ContextVar("sake_active_nested_call", default=None)
)
_IN_SUBAGENT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "sake_in_subagent", default=False
)
# Optional sink for the post-rewrite target of the in-flight nested call, so a
# caller holding a receipt can retarget it before execution (and cancellation).
_EFFECT_TARGET_CALLBACK: contextvars.ContextVar[Callable[[str], None] | None] = (
    contextvars.ContextVar("sake_effect_target_callback", default=None)
)


def is_nested_call(call_id: str, *, executor: Any = None) -> bool:
    """Return True only in the task executing ``call_id`` on ``executor``."""
    active = _ACTIVE_NESTED_CALL.get()
    if active is None or active[1] != call_id:
        return False
    return executor is None or active[0] == id(executor)


def enter_subagent_context() -> contextvars.Token[bool]:
    """Mark the current task context as executing inside a sub-agent."""
    return _IN_SUBAGENT.set(True)


def leave_subagent_context(token: contextvars.Token[bool]) -> None:
    """Restore the sub-agent context marker."""
    _IN_SUBAGENT.reset(token)


def is_subagent_context() -> bool:
    """Return True when the active call originates from a sub-agent."""
    return _IN_SUBAGENT.get()


_ACTIVE_MODEL_CONTEXT: contextvars.ContextVar[tuple[str | None, str | None] | None] = (
    contextvars.ContextVar("sake_active_model_context", default=None)
)


def enter_active_model(
    model: str | None, *, spec: str | None = None
) -> contextvars.Token[tuple[str | None, str | None] | None]:
    """Bind the currently executing model and spec for nested/subagent callbacks."""
    return _ACTIVE_MODEL_CONTEXT.set((model, spec if spec is not None else model))


def leave_active_model(
    token: contextvars.Token[tuple[str | None, str | None] | None],
) -> None:
    """Restore the previous active-model binding."""
    _ACTIVE_MODEL_CONTEXT.reset(token)


def current_active_model() -> str | None:
    """Return the bare active model bound to the current execution context."""
    bound = _ACTIVE_MODEL_CONTEXT.get()
    return bound[0] if bound is not None else None


def current_active_model_spec() -> str | None:
    """Return the full model spec (preserving profile) bound to the current context."""
    bound = _ACTIVE_MODEL_CONTEXT.get()
    return bound[1] if bound is not None else None


@contextmanager
def effect_target_updates(
    callback: Callable[[str], None],
) -> Iterator[None]:
    """Notify ``callback`` with the rewritten target before execution."""
    token = _EFFECT_TARGET_CALLBACK.set(callback)
    try:
        yield
    finally:
        _EFFECT_TARGET_CALLBACK.reset(token)


def _synthetic_call(
    parent_call_id: str,
    seq: int,
    name: str,
    arguments: dict[str, Any],
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=f"{parent_call_id}.{seq}",
        type="function",
        function=Function(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        ),
    )


_TARGET_CHARS = 200
_PATH_TARGET_CHARS = 1024


def _bounded_target(definition: ToolDefinition, arguments: Any) -> str | None:
    """Short redacted identity of the final (post-rewrite) arguments."""
    text: str | None = None
    limit = _TARGET_CHARS
    command = getattr(arguments, "cmd", None)
    if isinstance(command, str):
        text = " ".join(command.split())
    elif definition.paths is not None and definition.path_action != PathAction.CWD:
        text = ", ".join(definition.paths(arguments))
        # A legal path may exceed 200 chars; clipping there would lose the
        # trailing filename, so paths keep the wider receipt bound.
        limit = _PATH_TARGET_CHARS
    else:
        parts = [getattr(arguments, key, None) for key in ("server", "tool")]
        text = ".".join(p for p in parts if isinstance(p, str) and p) or None
    if not text:
        return None
    text = redact_text(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _parent_call(
    parent_call_id: str, parent_name: str
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=parent_call_id,
        type="function",
        function=Function(name=parent_name, arguments="{}"),
    )


async def dispatch_nested(
    executor: ToolExecutor,
    name: str,
    arguments: dict[str, Any],
    *,
    parent_call_id: str,
    seq: int,
    parent_name: str = "run_code",
    max_result_bytes: int = DEFAULT_MAX_NESTED_BYTES,
) -> ToolResult:
    """Run one audited nested tool call against live ``executor.tools``.

    Preserves workspace confinement, ``BeforeToolCall``, CAS/staleness checks,
    session policy/approval, file observation, and ``AfterToolCall`` reducers
    (while presentation interceptors skip nested calls via ``is_nested_call``).
    Skips the outer concurrency semaphore (avoiding deadlock at
    ``max_tool_concurrency=1``), spill, and main-tape taping.
    """
    started = time.monotonic()
    tool_call = _synthetic_call(parent_call_id, seq, name, arguments)
    nested_token = _ACTIVE_NESTED_CALL.set((id(executor), tool_call.id))
    resolved_name = name
    actual_target: str | None = None
    try:
        try:
            admitted = await executor.pipeline.pre_execute(
                tool_call, started, tools=executor.tools
            )
        except HookRewriteInvalid as exc:
            if exc.definition is None:
                raise
            admitted = validation_error_result(
                tool_call.id,
                tool_call.function.name,
                exc.definition,
                exc.validation_error,
                source="hook_rewrite",
            )
        if isinstance(admitted, ToolResult):
            result = admitted
        else:
            resolved_name = admitted.definition.name
            actual_target = _bounded_target(admitted.definition, admitted.arguments)
            if (
                actual_target is not None
                and (callback := _EFFECT_TARGET_CALLBACK.get()) is not None
            ):
                callback(actual_target)
            if admitted.definition.side_effect is not ToolSideEffect.READ:
                await executor.tape.flush()
            outcome = await executor.pipeline.execute(
                tool_call,
                admitted.definition,
                admitted.arguments,
                started,
                gated=False,
                allow_spill=False,
                max_result_bytes=max_result_bytes,
            )
            if isinstance(outcome, ToolResult):
                result = outcome
            else:
                executor.pipeline.observe(admitted.definition, admitted.arguments)
                content = outcome.content
                meta = dict(outcome.metadata)
                meta["duration_ms"] = duration_ms(started)
                if len(content.encode("utf-8")) > max_result_bytes:
                    result = ToolResult(
                        tool_call_id=tool_call.id,
                        tool_name=resolved_name,
                        status="error",
                        content=(
                            f"PTC_RESULT_TOO_LARGE: tool '{resolved_name}' "
                            f"returned more than {max_result_bytes} bytes"
                        ),
                        metadata={
                            "error_code": "PTC_RESULT_TOO_LARGE",
                            "duration_ms": meta["duration_ms"],
                        },
                        terminate=outcome.terminate,
                    )
                else:
                    status = (
                        "error"
                        if resolved_name == "bash"
                        and meta.get("exit_code") not in (0, None)
                        else "ok"
                    )
                    result = ToolResult(
                        tool_call_id=tool_call.id,
                        tool_name=resolved_name,
                        status=status,
                        content=content,
                        images=list(outcome.images),
                        metadata=meta,
                        terminate=outcome.terminate,
                    )
        if actual_target is not None:
            # Final-argument identity for the caller's receipt; the denied
            # path above never reaches here and keeps the requested target.
            result = result.model_copy(
                update={
                    "metadata": {
                        **result.metadata,
                        "nested_effect_target": actual_target,
                    }
                }
            )
        if executor.bus is not None:
            after = await executor.bus.emit(
                AfterToolCall(
                    tool_call_id=tool_call.id,
                    tool_name=resolved_name,
                    result=result,
                )
            )
            if isinstance(after, AfterToolCall) and isinstance(
                after.result, ToolResult
            ):
                result = after.result
    finally:
        _ACTIVE_NESTED_CALL.reset(nested_token)
    dur = float(result.metadata.get("duration_ms") or duration_ms(started))
    await executor.emit_update(
        _parent_call(parent_call_id, parent_name),
        f"→ {name} · {result.status} · {dur:.0f} ms",
        metadata={
            "nested_tool": name,
            "nested_status": result.status,
            "nested_duration_ms": dur,
        },
    )
    return result
