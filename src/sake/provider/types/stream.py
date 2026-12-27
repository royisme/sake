"""Streaming event type + the injectable streaming seam for the provider layer.

This module carries the **L↔P cross-track contract** frozen by the roadmap prep
PR (see ``docs/design/roadmap-tracks.md``): the loop track (item 2) injects a
``StreamFunction`` and reads ``StreamEvent.partial``; the provider track (item 1)
enriches ``StreamEvent`` (filling ``partial``, adding an ``error`` variant and
finer-grained block events). Both stay additive on top of this skeleton, so the
two tracks can proceed in parallel without re-colliding here.
"""

from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from sake.provider.exceptions import (
    APIConnectionError,
    APIStatusError,
    AuthError,
    BadRequestError,
    ContextLengthError,
    ErrorClass,
    LlmError,
    RateLimitError,
    TimeoutError,
    is_retryable_error,
)
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import Message, MessageInput

StreamEventType = Literal[
    "stream_start",
    "text_start",
    "text_delta",
    "text_end",
    "thinking_start",
    "thinking_delta",
    "thinking_end",
    "tool_call_start",
    "tool_call_delta",
    "tool_call_end",
    "text",
    "reasoning",
    "done",
    "error",
]

_ERROR_TYPES: dict[str, type[LlmError]] = {
    "APIConnectionError": APIConnectionError,
    "APIStatusError": APIStatusError,
    "AuthError": AuthError,
    "BadRequestError": BadRequestError,
    "ContextLengthError": ContextLengthError,
    "RateLimitError": RateLimitError,
    "TimeoutError": TimeoutError,
}


class StreamError(BaseModel):
    """Typed provider-stream error payload safe to send through event sinks."""

    error_type: str
    message: str
    status_code: int | None = None
    retryable: bool = False
    error_class: ErrorClass | None = None
    retry_after_seconds: float | None = None

    @classmethod
    def from_exception(cls, exc: LlmError) -> "StreamError":
        """Build a typed stream error from a normalized provider exception."""
        error_class = getattr(exc, "error_class", None)
        if error_class is None and is_retryable_error(exc):
            error_class = ErrorClass.TRANSIENT
        return cls(
            error_type=type(exc).__name__,
            message=str(exc),
            status_code=getattr(exc, "status_code", None),
            retryable=is_retryable_error(exc),
            error_class=error_class,
            retry_after_seconds=getattr(exc, "retry_after_seconds", None),
        )

    def to_exception(self) -> LlmError:
        """Convert the payload back to the normalized provider exception family."""
        error_cls = _ERROR_TYPES.get(self.error_type, APIStatusError)
        return error_cls(
            self.message,
            status_code=self.status_code,
            retry_after_seconds=self.retry_after_seconds,
            error_class=self.error_class,
        )


class StreamEvent(BaseModel):
    """A single event emitted by a provider streaming call.

    The stream yields ``text`` / ``reasoning`` delta events as the model
    generates output, then a single terminal ``done`` event carrying the fully
    assembled :class:`CompletionResponse` (including complete tool-call argument
    JSON). Callers must not reassemble partial tool-call arguments themselves —
    that accumulation happens inside the converter.

    Attributes:
        type: Fine-grained stream event type. The old ``text`` / ``reasoning`` /
            ``done`` aliases remain valid for compatibility while new consumers
            can observe start/delta/end and ``error`` events.
        delta: Incremental text for ``text`` / ``reasoning`` events;
            ``None`` on ``done``.
        response: The fully assembled response; present only on ``done``.
        partial: Per-event assembled snapshot of the assistant message so far,
            so consumers (loop / TUI / IM) render a consistent partial without
            reassembling deltas.
        content_index: Provider-normalized content block index for text,
            thinking, and tool-call block events. Legacy consumers can ignore
            it; block-aware consumers can use it to correlate start/delta/end
            events without inferring identity from event order.
        error: Typed provider error payload, present only on ``error``.
    """

    type: StreamEventType
    delta: str | None = None
    response: CompletionResponse | None = None
    partial: Message | None = None
    content_index: int | None = None
    error: StreamError | None = None
    tool_call_id: str | None = None
    tool_call_index: int | None = None
    tool_name: str | None = None


class StreamFunction(Protocol):
    """The injectable provider streaming seam.

    The loop consumes one of these callables instead of depending on a concrete
    provider object. Provider clients can satisfy it with their
    ``stream_chat_completion`` bound method; tests can pass a plain async
    generator function.
    """

    def __call__(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream one completion and end with a terminal ``done`` event."""
        ...


__all__ = ["StreamError", "StreamEvent", "StreamEventType", "StreamFunction"]
