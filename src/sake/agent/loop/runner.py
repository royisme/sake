"""Bounded ReAct loop runner."""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from sake.agent.loop.errors import LoopStateError
from sake.agent.loop.loop_gate import update_failure_streaks
from sake.agent.loop.retry import should_retry_provider_error, sleep_before_retry
from sake.agent.loop.state import LoopState
from sake.agent.loop.types import (
    LoopConfig,
    LoopResult,
    LoopStatus,
    LoopStep,
    ProviderForLoop,
    QueuedUserMessage,
    RetryConfig,
    RuntimeForLoop,
    ToolExecutionBatch,
    TurnSnapshot,
    UserQueueItem,
)
from sake.provider.clients.converter.media_parts import sanitize_messages_for_model
from sake.provider.exceptions import LlmError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    CompletionResponse,
    MessageInput,
)

DrainMessages = Callable[[], Awaitable[list[UserQueueItem]]]
PrepareNextTurn = Callable[[int, TurnSnapshot], Awaitable[TurnSnapshot | None]]
PreStop = Callable[[], Awaitable[str | None]]


class AgentLoop:
    """Run a bounded provider/tool reasoning loop."""

    def __init__(
        self,
        provider: ProviderForLoop,
        runtime: RuntimeForLoop,
        config: LoopConfig | None = None,
        *,
        model: str | None = None,
        get_steering: DrainMessages | None = None,
        get_follow_up: DrainMessages | None = None,
        prepare_next_turn: PrepareNextTurn | None = None,
        pre_stop: PreStop | None = None,
        request_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.provider = provider
        self.runtime = runtime
        self.config = config or LoopConfig()
        self.model = model
        self.request_kwargs = request_kwargs or {}
        # Turn-boundary drain hooks (pi's steering / follow-up queues). Default
        # to None → the loop behaves exactly like the old single-level loop:
        # run turns while the model calls tools, stop at the first turn with
        # none. See docs/design/pi-reference.md §3 item 4.
        self.get_steering = get_steering
        self.get_follow_up = get_follow_up
        self.prepare_next_turn = prepare_next_turn
        # Last-chance hook before natural completion: if it returns a message,
        # the loop treats it like a follow-up (continues with that injection).
        # Used by the task stop-gate to nudge about incomplete tasks. None →
        # the loop stops as before.
        self.pre_stop = pre_stop

    async def run(self) -> LoopResult:
        """Run the loop through the pure function wrapper."""
        return await run_agent_loop(
            self.runtime,
            TurnSnapshot(
                model=self.model,
                stream=self.config.stream,
                create_completion=self.provider.create_chat_completion,
                stream_completion=self.provider.stream_chat_completion,
                request_kwargs=self.request_kwargs,
            ),
            self.config,
            get_steering=self.get_steering,
            get_follow_up=self.get_follow_up,
            prepare_next_turn=self.prepare_next_turn,
            pre_stop=self.pre_stop,
        )


async def run_agent_loop(
    runtime: RuntimeForLoop,
    initial_snapshot: TurnSnapshot,
    config: LoopConfig | None = None,
    *,
    get_steering: DrainMessages | None = None,
    get_follow_up: DrainMessages | None = None,
    prepare_next_turn: PrepareNextTurn | None = None,
    pre_stop: PreStop | None = None,
) -> LoopResult:
    """Run the bounded loop with all provider access injected as callables.

    This is the replayable loop spine. ``AgentLoop`` remains as the compatibility
    wrapper for provider objects, while tests and future replay engines can call
    this function directly with plain fake create/stream functions.
    """
    loop_config = (config or LoopConfig()).model_copy(deep=True)
    state = LoopState()
    snapshot = initial_snapshot
    failure_streaks: dict[str, int] = {}
    await runtime.append_event("loop.start", {"max_steps": loop_config.max_steps})
    turn = 0
    active_turn: int | None = None
    active_step: LoopStep | None = None
    try:
        pending = await _drain_messages(get_steering)
        pending_source: Literal["steering", "follow_up", "pre_stop"] = "steering"
        while True:
            has_more_tools = True
            while has_more_tools or pending:
                if turn >= loop_config.max_steps:
                    await runtime.append_event(
                        "loop.max_steps",
                        {"max_steps": loop_config.max_steps},
                    )
                    return await _finish(
                        runtime,
                        LoopStatus.MAX_STEPS,
                        state,
                        stop_reason="max_steps_reached",
                    )
                turn += 1
                snapshot = await _prepare_snapshot(
                    runtime,
                    turn,
                    snapshot,
                    prepare_next_turn,
                )
                await runtime.append_event("loop.turn.start", {"turn": turn})
                active_turn = turn
                active_step = None
                for item in pending:
                    if isinstance(item, QueuedUserMessage) and item.images:
                        await runtime.append_user(item.text, images=item.images)
                    elif isinstance(item, QueuedUserMessage):
                        await runtime.append_user(item.text)
                    else:
                        await runtime.append_user(item)
                if pending:
                    await runtime.append_event(
                        "steering.injected",
                        {
                            "turn": turn,
                            "count": len(pending),
                            "source": pending_source,
                        },
                    )
                pending = []

                response = await _call_provider(
                    runtime,
                    snapshot,
                    loop_config.provider_retry,
                )
                await runtime.append_assistant_response(response, model=snapshot.model)
                step = _step_from_response(turn, response)
                active_step = step
                state.record_step(step)

                batch: ToolExecutionBatch | None = None
                tool_calls = _tool_calls(response)
                has_more_tools = bool(tool_calls)
                if tool_calls:
                    batch = await runtime.execute_tool_calls(tool_calls)
                    await runtime.append_event(
                        "loop.tool_batch.finish",
                        {
                            "turn": turn,
                            "result_count": len(batch.results),
                            "fatal": batch.fatal,
                            "terminate": batch.terminate,
                        },
                    )
                    if batch.fatal:
                        fatal = next(r for r in batch.results if r.fatal)
                        await _emit_turn_finish(runtime, turn, step)
                        active_turn = None
                        return await _finish(
                            runtime,
                            LoopStatus.TOOL_ERROR,
                            state,
                            stop_reason="fatal_tool_result",
                            error=fatal.content,
                            error_type=fatal.status,
                        )
                    gate_trip = update_failure_streaks(
                        batch.results,
                        failure_streaks,
                        loop_config.loop_gate_threshold,
                    )
                    if gate_trip is not None:
                        failure, count = gate_trip
                        await runtime.append_event(
                            "loop.gate.tripped",
                            {"turn": turn, "tool": failure.tool_name, "count": count},
                        )
                        await _emit_turn_finish(runtime, turn, step)
                        active_turn = None
                        return await _finish(
                            runtime,
                            LoopStatus.TOOL_ERROR,
                            state,
                            stop_reason="loop_gate",
                            error=failure.content,
                            error_type=failure.status,
                        )

                await _emit_turn_finish(runtime, turn, step)
                active_turn = None
                if batch is not None and batch.terminate:
                    return await _finish(
                        runtime,
                        LoopStatus.COMPLETED,
                        state,
                        stop_reason="tool_terminate",
                    )
                pending = await _drain_messages(get_steering)
                pending_source = "steering"

            follow = await _drain_messages(get_follow_up)
            if follow:
                pending = follow
                pending_source = "follow_up"
                continue
            # Last-chance nudge before completing: a pre_stop hook may inject a
            # message (e.g. the task stop-gate listing incomplete tasks), which
            # the loop treats as a follow-up and continues with.
            if pre_stop is not None:
                nudge = await pre_stop()
                if nudge:
                    pending = [nudge]
                    pending_source = "pre_stop"
                    continue
            return await _finish(
                runtime,
                LoopStatus.COMPLETED,
                state,
                stop_reason="assistant_completed",
            )
    except asyncio.CancelledError as exc:
        await _emit_turn_finish(runtime, active_turn, active_step)
        await runtime.append_event(
            "loop.error",
            _error_event(LoopStatus.CANCELLED, exc),
        )
        return await _finish(
            runtime,
            LoopStatus.CANCELLED,
            state,
            stop_reason="cancelled",
            error=str(exc),
            error_type=type(exc).__name__,
        )
    except LlmError as exc:
        await _emit_turn_finish(runtime, active_turn, active_step)
        await runtime.append_event(
            "loop.error",
            _error_event(
                LoopStatus.PROVIDER_ERROR,
                exc,
                status_code=getattr(exc, "status_code", None),
            ),
        )
        return await _finish(
            runtime,
            LoopStatus.PROVIDER_ERROR,
            state,
            stop_reason="provider_error",
            error=str(exc),
            error_type=type(exc).__name__,
        )


async def _prepare_snapshot(
    runtime: RuntimeForLoop,
    turn: int,
    snapshot: TurnSnapshot,
    prepare_next_turn: PrepareNextTurn | None,
) -> TurnSnapshot:
    if prepare_next_turn is None:
        return snapshot
    prepared = await prepare_next_turn(turn, snapshot)
    if prepared is None:
        return snapshot
    if prepared.model != snapshot.model:
        await runtime.append_event(
            "loop.model_change",
            {"turn": turn, "from": snapshot.model, "to": prepared.model},
        )
    return prepared


async def _drain_messages(drain: DrainMessages | None) -> list[UserQueueItem]:
    if drain is None:
        return []
    return await drain()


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
        except LlmError as exc:
            if not should_retry_provider_error(exc, attempt, retry_config):
                raise
            await sleep_before_retry(runtime, retry_config, attempt, exc)
    if response is None:
        msg = "provider retry attempts exhausted"
        raise LlmError(msg)
    return response


async def _call_provider(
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


async def _stream_completion(
    runtime: RuntimeForLoop,
    snapshot: TurnSnapshot,
    messages: list[MessageInput],
    kwargs: dict[str, Any],
    retry_config: RetryConfig,
) -> CompletionResponse:
    for attempt in range(1, retry_config.max_attempts + 1):
        done_response: CompletionResponse | None = None
        emitted = False
        try:
            async for event in snapshot.stream_completion(
                messages,
                model=snapshot.model,
                **kwargs,
            ):
                emitted = True
                await runtime.emit_stream_event(event)
                if event.type == "error":
                    if event.error is not None:
                        raise event.error.to_exception()
                    msg = event.delta or "provider stream error"
                    raise LlmError(msg)
                if event.type == "done":
                    done_response = event.response
        except LlmError as exc:
            # Retry only connection/initial failures raised before the first
            # event. Once anything has streamed (including an error *event*) we
            # cannot cleanly resume mid-stream; that surfaces to the harness,
            # which retries once for retryable error types.
            if emitted or not should_retry_provider_error(exc, attempt, retry_config):
                raise
            await sleep_before_retry(runtime, retry_config, attempt, exc)
            continue
        if done_response is None:
            msg = "stream ended without a done response"
            raise LoopStateError(msg)
        return done_response

    msg = "provider retry attempts exhausted"
    raise LlmError(msg)


async def _flush_runtime(runtime: RuntimeForLoop) -> None:
    flush = getattr(runtime, "flush", None)
    if callable(flush):
        result = flush()
        if inspect.isawaitable(result):
            await result


async def _emit_turn_finish(
    runtime: RuntimeForLoop,
    turn: int | None,
    step: LoopStep | None,
) -> None:
    """Close a started turn; a turn without a step never reached a response."""
    if turn is None:
        return
    await runtime.append_event(
        "loop.turn.finish",
        {
            "turn": turn,
            "finish_reason": step.finish_reason if step is not None else None,
            "tool_call_count": step.tool_call_count if step is not None else 0,
        },
    )
    await _flush_runtime(runtime)


async def _finish(
    runtime: RuntimeForLoop,
    status: LoopStatus,
    state: LoopState,
    *,
    stop_reason: str | None = None,
    error: str | None = None,
    error_type: str | None = None,
) -> LoopResult:
    result = LoopResult(
        status=status,
        steps=state.steps,
        assistant_text=state.assistant_text,
        stop_reason=stop_reason,
        error=error,
        error_type=error_type,
    )
    await runtime.append_event(
        "loop.finish",
        {"status": status.value, "stop_reason": stop_reason},
    )
    await _flush_runtime(runtime)
    return result


def _step_from_response(index: int, response: CompletionResponse) -> LoopStep:
    choice = response.choices[0]
    message = choice.message
    return LoopStep(
        index=index,
        finish_reason=choice.finish_reason,
        tool_call_count=len(message.tool_calls or []),
        assistant_text=message.content or "",
    )


def _tool_calls(response: CompletionResponse) -> list[ChatCompletionMessageToolCall]:
    return list(response.choices[0].message.tool_calls or [])


def _error_event(
    status: LoopStatus,
    exc: BaseException,
    **metadata: object,
) -> dict[str, object]:
    event: dict[str, object] = {
        "status": status.value,
        "error_type": type(exc).__name__,
        "message": str(exc),
    }
    event.update(metadata)
    return event
