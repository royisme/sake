"""``trace.aux_llm_call``: one non-projected record per LLM call off the main loop.

Main-loop calls are ``trace.llm_call``; readers of that event keep seeing only
those, and cost totals add the two.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal, Protocol, TypeVar, cast

from sake.agent.loop.retry import retry_delay_seconds, should_retry_provider_error
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime.telemetry import (
    estimate_call_cost,
    is_cost_unknown,
    redact_secrets,
)
from sake.provider.exceptions import LlmError
from sake.provider.streaming import closing_stream
from sake.provider.types import (
    CompletionResponse,
    CompletionUsage,
    MessageInput,
    StreamEvent,
)

AuxSource = Literal["subagent", "side_query", "compaction", "goal_gate", "judge"]

_T = TypeVar("_T")


def no_sdk_retries(client: _T) -> _T:
    """The client view whose every request is visible to its caller."""
    view = getattr(client, "with_no_sdk_retries", None)
    return cast(_T, view()) if callable(view) else client


class AuxSink(Protocol):
    """The tape slice an auxiliary record is written to."""

    def append_event(self, event_type: str, data: dict[str, Any]) -> object: ...


def emit_aux_llm_call(
    tape: AuxSink | None,
    *,
    source: AuxSource,
    caller: str,
    model: str | None,
    provider: str | None,
    usage: CompletionUsage | None,
    is_error: bool,
    started: float,
) -> None:
    """Record one call; tokens and cost the provider did not report stay ``None``."""
    if tape is None:
        return
    details = usage.prompt_tokens_details if usage else None
    prompt = usage.prompt_tokens if usage else None
    completion = usage.completion_tokens if usage else None
    cached = details.cached_tokens if details else None
    write = details.cache_write_tokens if details else None
    explicit = usage.cost if usage else None
    unknown = is_cost_unknown(model, usage)
    cost = (
        None
        if unknown
        else estimate_call_cost(
            model, prompt or 0, cached or 0, completion or 0, explicit, write or 0
        )
    )
    data = {
        "source": source,
        "caller": caller,
        "model": model,
        "provider": provider,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "cache_write_tokens": write,
        "cost_usd": cost,
        "cost_unknown": unknown,
        "is_error": is_error,
        "duration_ms": int((time.monotonic() - started) * 1000),
    }
    tape.append_event("trace.aux_llm_call", cast(dict[str, Any], redact_secrets(data)))


async def metered(
    call: Awaitable[_T],
    tape: AuxSink | None,
    *,
    source: AuxSource,
    caller: str,
    model: str | None,
    provider: str | None,
) -> _T:
    """Await one completion and record it, including failure and cancellation."""
    started = time.monotonic()
    usage: CompletionUsage | None = None
    is_error = True
    try:
        response = await call
        usage = getattr(response, "usage", None)
        is_error = False
        return response
    finally:
        emit_aux_llm_call(
            tape,
            source=source,
            caller=caller,
            model=model,
            provider=provider,
            usage=usage,
            is_error=is_error,
            started=started,
        )


async def metered_with_retry(
    call: Callable[[], Awaitable[_T]],
    tape: AuxSink | None,
    *,
    source: AuxSource,
    caller: str,
    model: str | None,
    provider: str | None,
) -> _T:
    """Retry transient errors as the main loop does, recording every attempt."""
    config = RetryConfig()
    attempt = 1
    while True:
        try:
            return await metered(
                call(),
                tape,
                source=source,
                caller=caller,
                model=model,
                provider=provider,
            )
        except LlmError as exc:
            if not should_retry_provider_error(exc, attempt, config):
                raise
            await asyncio.sleep(retry_delay_seconds(config, attempt, exc))
            attempt += 1


class MeteredClient:
    """A provider as ``AgentLoop`` sees it, recording every request it makes."""

    def __init__(
        self,
        client: Any,
        tape: AuxSink,
        *,
        source: AuxSource,
        caller: str,
        provider: str | None,
    ) -> None:
        self._client = client
        self._tape = tape
        self._source: AuxSource = source
        self._caller = caller
        self._provider = provider

    def with_no_sdk_retries(self) -> MeteredClient:
        return MeteredClient(
            no_sdk_retries(self._client),
            self._tape,
            source=self._source,
            caller=self._caller,
            provider=self._provider,
        )

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return await metered(
            self._client.create_chat_completion(messages, model=model, **kwargs),
            self._tape,
            source=self._source,
            caller=self._caller,
            model=model,
            provider=self._provider,
        )

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        started = time.monotonic()
        recorded = False

        def record(usage: CompletionUsage | None, *, is_error: bool) -> None:
            nonlocal recorded
            if recorded:
                return
            recorded = True
            emit_aux_llm_call(
                self._tape,
                source=self._source,
                caller=self._caller,
                model=model,
                provider=self._provider,
                usage=usage,
                is_error=is_error,
                started=started,
            )

        try:
            async with closing_stream(
                self._client.stream_chat_completion(messages, model=model, **kwargs)
            ) as stream:
                async for event in stream:
                    # Recorded before the yield: the consumer may never resume us.
                    if event.type == "done" and event.response is not None:
                        record(event.response.usage, is_error=False)
                    elif event.type == "error":
                        record(None, is_error=True)
                    yield event
        finally:
            record(None, is_error=True)
