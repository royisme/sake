"""Provider retry/backoff primitives for the ReAct loop."""

import asyncio
from random import uniform
from typing import Any

from sake.agent.loop.errors import LoopStateError
from sake.agent.loop.types import RetryConfig, RuntimeForLoop, TurnSnapshot
from sake.provider.clients.converter.media_parts import sanitize_messages_for_model
from sake.provider.exceptions import LlmError, is_retryable_error
from sake.provider.streaming import COMMITTED_STREAM_EVENTS, closing_stream
from sake.provider.types import CompletionResponse, MessageInput, StreamEvent
from sake.redact import redact_text


def should_retry_provider_error(
    exc: LlmError,
    attempt: int,
    config: RetryConfig,
) -> bool:
    if attempt >= config.max_attempts:
        return False
    return is_retryable_error(exc)


async def sleep_before_retry(
    runtime: RuntimeForLoop,
    config: RetryConfig,
    attempt: int,
    exc: LlmError,
) -> None:
    delay = retry_delay_seconds(config, attempt, exc)
    await runtime.append_event(
        "loop.provider_retry",
        {
            "attempt": attempt,
            "next_attempt": attempt + 1,
            "delay_seconds": delay,
            "error_type": type(exc).__name__,
            "status_code": getattr(exc, "status_code", None),
            "message": redact_text(str(exc))[:200],
        },
    )
    if delay > 0:
        await asyncio.sleep(delay)


def retry_delay_seconds(
    config: RetryConfig,
    attempt: int,
    exc: LlmError,
) -> float:
    retry_after = getattr(exc, "retry_after_seconds", None)
    if retry_after is not None:
        delay = float(retry_after)
        # Cap a server-supplied Retry-After too, so a huge/garbage header
        # cannot wedge a resident agent for an arbitrary duration.
        return min(delay, config.max_delay_seconds)
    delay = config.base_delay_seconds * (2 ** max(0, attempt - 1))
    if config.jitter_seconds > 0:
        delay += uniform(0, config.jitter_seconds)
    # Cap AFTER jitter so max_delay_seconds is a true hard ceiling — jitter must
    # not be able to push the wait past the documented cap.
    return min(delay, config.max_delay_seconds)


_VISIBLE_STREAM_EVENTS = COMMITTED_STREAM_EVENTS | {"thinking_delta", "reasoning"}


async def call_provider(
    runtime: RuntimeForLoop,
    snapshot: TurnSnapshot,
    retry_config: RetryConfig,
) -> CompletionResponse:
    context = await runtime.build_context()
    messages = sanitize_messages_for_model(context.messages, snapshot.model)
    kwargs: dict[str, Any] = dict(snapshot.request_kwargs)
    if context.tool_specs:
        kwargs["tools"] = context.tool_specs
    if not snapshot.stream:
        response = await _run_non_stream_with_retry(
            runtime,
            snapshot,
            messages,
            kwargs,
            retry_config,
        )
    else:
        response = await _stream_completion(
            runtime,
            snapshot,
            messages,
            kwargs,
            retry_config,
        )
    if not response.choices:
        msg = "provider returned no choices"
        raise LlmError(msg)
    return response


async def _record_interrupted_attempt(
    runtime: RuntimeForLoop, attempt: int, **progress: object
) -> None:
    """Mark a request cancelled in flight: it may be billed but has no usage."""
    await runtime.append_event(
        "loop.provider_interrupted", {"attempt": attempt, **progress}
    )


async def _run_non_stream_with_retry(
    runtime: RuntimeForLoop,
    snapshot: TurnSnapshot,
    messages: list[MessageInput],
    kwargs: dict[str, Any],
    retry_config: RetryConfig,
) -> CompletionResponse:
    response: CompletionResponse | None = None
    for attempt in range(1, retry_config.max_attempts + 1):
        try:
            response = await snapshot.create_completion(
                messages,
                model=snapshot.model,
                **kwargs,
            )
            break
        except asyncio.CancelledError:
            await _record_interrupted_attempt(runtime, attempt)
            raise
        except LlmError as exc:
            if not should_retry_provider_error(exc, attempt, retry_config):
                raise
            await sleep_before_retry(runtime, retry_config, attempt, exc)
    if response is None:
        msg = "provider retry attempts exhausted"
        raise LlmError(msg)
    return response


async def _emit_buffered(
    runtime: RuntimeForLoop,
    events: list[StreamEvent],
) -> None:
    while events:
        await runtime.emit_stream_event(events.pop(0))


async def _stream_completion(
    runtime: RuntimeForLoop,
    snapshot: TurnSnapshot,
    messages: list[MessageInput],
    kwargs: dict[str, Any],
    retry_config: RetryConfig,
) -> CompletionResponse:
    for attempt in range(1, retry_config.max_attempts + 1):
        done_response: CompletionResponse | None = None
        emitted_visible = False
        committed_output = False
        terminal_received = False
        event_count = 0
        buffered: list[StreamEvent] = []
        try:
            async with closing_stream(
                snapshot.stream_completion(messages, model=snapshot.model, **kwargs)
            ) as events:
                async for event in events:
                    event_count += 1
                    terminal_received = terminal_received or event.type == "done"
                    if event.type == "error":
                        if event.error is not None:
                            error = event.error.to_exception()
                        else:
                            error = LlmError(event.delta or "provider stream error")
                        if not terminal_received and should_retry_provider_error(
                            error, attempt, retry_config
                        ):
                            raise error
                        terminal_received = True
                        await _emit_buffered(runtime, buffered)
                        await runtime.emit_stream_event(event)
                        raise error
                    if event.type in COMMITTED_STREAM_EVENTS:
                        committed_output = True
                    if event.type in _VISIBLE_STREAM_EVENTS:
                        emitted_visible = True
                    if not emitted_visible:
                        buffered.append(event)
                        continue
                    await _emit_buffered(runtime, buffered)
                    await runtime.emit_stream_event(event)
                    if event.type == "done":
                        done_response = event.response
        except asyncio.CancelledError:
            if not terminal_received:
                await _record_interrupted_attempt(
                    runtime,
                    attempt,
                    visible=emitted_visible,
                    committed=committed_output,
                    events=event_count,
                )
            raise
        except LlmError as exc:
            if terminal_received or not should_retry_provider_error(
                exc, attempt, retry_config
            ):
                raise
            await sleep_before_retry(runtime, retry_config, attempt, exc)
            continue
        if done_response is None:
            await _emit_buffered(runtime, buffered)
            msg = "stream ended without a done response"
            raise LoopStateError(msg)
        return done_response

    msg = "provider retry attempts exhausted"
    raise LlmError(msg)
