"""Shared failure classification and synthetic interrupted results."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NamedTuple

from sake.agent.runtime.types import ToolExecutionStatus
from sake.agent.tools.types import ToolResult, ToolTimeoutError
from sake.provider.types import ChatCompletionMessageToolCall


class PartialOutcome(NamedTuple):
    """What a handler can still report when its call is cancelled."""

    message: str
    metadata: dict[str, Any]
    reminder: str = ""


_PARTIAL_OUTCOMES: ContextVar[dict[str, Callable[[], PartialOutcome]] | None] = (
    ContextVar("sake_partial_outcomes", default=None)
)


@contextmanager
def partial_outcome_scope() -> Iterator[None]:
    """Collect the partial outcomes offered by one batch of tool calls."""
    token = _PARTIAL_OUTCOMES.set({})
    try:
        yield
    finally:
        _PARTIAL_OUTCOMES.reset(token)


def offer_partial_outcome(call_id: str, report: Callable[[], PartialOutcome]) -> None:
    """Register what ``call_id`` should report if it is cancelled."""
    outcomes = _PARTIAL_OUTCOMES.get()
    if outcomes is not None:
        outcomes[call_id] = report


def merge_timeout_partial(result: ToolResult) -> ToolResult:
    """Fold a timed-out call's partial report into its timeout result.

    A handler that overruns its own cleanup margin loses the batch-cancel
    path, so the outer timeout re-reads the partial outcome registered for
    this call: receipts ride along in metadata and the verification
    reminder joins the error message. Status stays ``timeout``.
    """
    if result.status != ToolExecutionStatus.TIMEOUT.value:
        return result
    report = (_PARTIAL_OUTCOMES.get() or {}).get(result.tool_call_id)
    if report is None:
        return result
    partial = report()
    metadata = {**partial.metadata, **result.metadata}
    content = result.content
    reminder = partial.reminder.strip()
    if reminder:
        # Compare against the parsed message, not the JSON-escaped content:
        # a multi-line reminder never matches its escaped form verbatim.
        try:
            payload = json.loads(content)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("message"), str):
            if reminder not in payload["message"]:
                payload["message"] = f"{payload['message']}\n{reminder}"
                content = json.dumps(payload, sort_keys=True)
        elif reminder not in content:
            content = f"{content}\n\n{reminder}"
    return result.model_copy(update={"content": content, "metadata": metadata})


def classify_failure(
    exc: Exception,
) -> tuple[bool, str, dict[str, Any] | None, bool]:
    """Return ``(timed_out, message, metadata, fatal)`` for one failure."""
    timed_out = isinstance(exc, (TimeoutError, ToolTimeoutError))
    metadata = getattr(exc, "metadata", None)
    meta = dict(metadata) if isinstance(metadata, dict) else None
    message = str(exc).strip()
    if timed_out and not message:
        message = "tool timed out"
    return timed_out, message, meta, bool(getattr(exc, "fatal", False))


def interrupted_result(tool_call: ChatCompletionMessageToolCall) -> ToolResult:
    """Build a synthetic result for a call cancelled before it produced one."""
    report = (_PARTIAL_OUTCOMES.get() or {}).get(tool_call.id)
    partial = report() if report else None
    message = partial.message if partial else "tool call interrupted before completion"
    metadata = partial.metadata if partial else {}
    return ToolResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.function.name,
        status=ToolExecutionStatus.ERROR.value,
        content=json.dumps(
            {
                "error": "cancelled",
                "message": message,
                "tool": tool_call.function.name,
            },
            sort_keys=True,
        ),
        metadata={"duration_ms": 0, **metadata},
    )
