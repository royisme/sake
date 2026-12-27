"""Deadline guard and deterministic cleanup for provider streams."""

from __future__ import annotations

import asyncio
import builtins
import inspect
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

from sake.provider.exceptions import (
    APIConnectionError,
    ErrorClass,
    TimeoutError,
    normalize_api_error,
)

DEFAULT_STREAM_FIRST_TIMEOUT = 180.0
DEFAULT_STREAM_IDLE_TIMEOUT = 90.0
_CLOSE_GRACE_SECONDS = 1.0

COMMITTED_STREAM_EVENTS = frozenset(
    {"text_delta", "text", "tool_call_start", "tool_call_delta", "done"}
)
"""Normalized events after which provider wrappers stop rerouting a stream."""

_NO_PROGRESS_TYPES = frozenset(
    {
        "ping",
        "keepalive",
        "response.created",
        "response.queued",
        "response.in_progress",
        "message_start",
    }
)
_OPENING_PAYLOADS = {
    "content_block_start": "content_block",
    "response.output_item.added": "item",
    "response.content_part.added": "part",
    "response.reasoning_summary_part.added": "part",
}
_PAYLOAD_FIELDS = (
    "text",
    "refusal",
    "thinking",
    "data",
    "input",
    "content",
    "summary",
    "arguments",
)
_TERMINAL_TYPES = frozenset(
    {
        "message_stop",
        "response.completed",
        "response.incomplete",
        "response.failed",
    }
)


async def guard_idle(
    vendor_stream: Any,
    *,
    first_budget: float,
    first_timeout: float,
    idle_timeout: float,
) -> AsyncIterator[Any]:
    """Relay vendor chunks, failing when the provider stops making progress.

    ``first_budget`` is what the stream open left of ``first_timeout``; it starts
    at the first pull. Heartbeats never extend a deadline. After a terminal chunk
    the stream gets a short grace to deliver trailing usage, then ends cleanly
    even if the connection drops.
    """
    now = asyncio.get_running_loop().time
    chunks = aiter(vendor_stream)
    deadline = now() + first_budget
    saw_progress = False
    terminal = False
    chunk_count = 0
    try:
        while True:
            guard = asyncio.timeout_at(deadline)
            try:
                async with guard:
                    chunk = await anext(chunks, None)
            except Exception as exc:
                if terminal and isinstance(
                    normalize_api_error(exc), (TimeoutError, APIConnectionError)
                ):
                    return
                if not (isinstance(exc, builtins.TimeoutError) and guard.expired()):
                    raise
                if saw_progress:
                    reason = f"stream idle for {idle_timeout:g}s (stage=idle"
                else:
                    reason = (
                        f"no stream progress for {first_timeout:g}s (stage=first_chunk"
                    )
                raise TimeoutError(
                    f"{reason}, chunks={chunk_count})",
                    error_class=ErrorClass.TRANSIENT,
                ) from exc
            if chunk is None:
                return
            chunk_count += 1
            # Outside the timeout: a slow consumer is not provider silence.
            yielded_at = now()
            yield chunk
            if terminal:
                continue
            if _is_terminal(chunk):
                terminal = True
                deadline = now() + _CLOSE_GRACE_SECONDS
            elif _is_progress(chunk):
                saw_progress = True
                deadline = now() + idle_timeout
            else:
                deadline += now() - yielded_at
    finally:
        await close_stream(vendor_stream)


async def close_stream(stream: Any) -> None:
    """Close a stream within a short grace, keeping the primary outcome intact."""
    # ``aclose`` first: an async httpx response also has a sync ``close`` that raises.
    close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if close is None:
        return
    with suppress(Exception):
        async with asyncio.timeout(_CLOSE_GRACE_SECONDS):
            result = close()
            if inspect.isawaitable(result):
                await result


class CloseOnce:
    """Share one stream between several owners while closing it a single time."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._closed = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return aiter(self._stream)

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await close_stream(self._stream)


@asynccontextmanager
async def closing_stream(stream: Any) -> AsyncIterator[Any]:
    """Like ``contextlib.aclosing``, for streams that may not be closeable."""
    try:
        yield stream
    finally:
        await close_stream(stream)


def _is_progress(chunk: Any) -> bool:
    if hasattr(chunk, "choices"):
        return bool(chunk.choices) and _delta_has_content(chunk.choices[0])
    if hasattr(chunk, "candidates"):
        return bool(chunk.candidates) or _is_blocked(chunk)
    chunk_type = getattr(chunk, "type", None)
    if chunk_type in _OPENING_PAYLOADS:
        payload = getattr(chunk, _OPENING_PAYLOADS[chunk_type], None)
        return any(getattr(payload, name, None) for name in _PAYLOAD_FIELDS)
    return chunk_type not in _NO_PROGRESS_TYPES


def _delta_has_content(choice: Any) -> bool:
    # Any non-role field counts, so opaque vendor reasoning keeps a stream alive.
    delta = getattr(choice, "delta", None)
    if delta is None:
        return False
    if hasattr(delta, "model_dump"):
        fields = delta.model_dump()
    else:
        fields = delta if isinstance(delta, dict) else vars(delta)
    return any(value for name, value in fields.items() if name != "role")


def _is_terminal(chunk: Any) -> bool:
    if hasattr(chunk, "choices"):
        # Truthiness, not ``is not None``: some gateways send "" on every chunk.
        return bool(chunk.choices) and bool(
            getattr(chunk.choices[0], "finish_reason", None)
        )
    if hasattr(chunk, "candidates"):
        candidates = chunk.candidates
        finished = bool(candidates) and is_real_reason(
            getattr(candidates[0], "finish_reason", None)
        )
        return finished or _is_blocked(chunk)
    chunk_type = getattr(chunk, "type", None)
    if chunk_type == "message_delta":
        return bool(getattr(chunk.delta, "stop_reason", None))
    return chunk_type in _TERMINAL_TYPES


def _is_blocked(chunk: Any) -> bool:
    feedback = getattr(chunk, "prompt_feedback", None)
    return is_real_reason(getattr(feedback, "block_reason", None))


def is_real_reason(reason: Any) -> bool:
    """Whether a Google finish/block reason is set, not an unspecified placeholder."""
    name = str(getattr(reason, "value", reason) or "")
    return bool(name) and not name.upper().endswith("_UNSPECIFIED")
