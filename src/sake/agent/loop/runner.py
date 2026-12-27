"""Bounded ReAct loop runner."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, cast

from sake.agent.loop.errors import (
    OUTPUT_TRUNCATED_EMPTY_MESSAGE,
    IncompleteResponse,
    LoopStateError,
    OutputTruncatedEmpty,
)
from sake.agent.loop.finish import LoopSettlement
from sake.agent.loop.loop_gate import (
    clear_progressed_redirects,
    collect_tripped_streaks,
    format_loop_gate_error,
    format_loop_gate_redirect,
)
from sake.agent.loop.retry import call_provider
from sake.agent.loop.state import LoopState
from sake.agent.loop.types import (
    LoopConfig,
    LoopResult,
    LoopStatus,
    LoopStep,
    ProviderForLoop,
    QueuedUserMessage,
    RuntimeForLoop,
    ToolExecutionBatch,
    TurnSnapshot,
    UserQueueItem,
)
from sake.agent.tools import ToolResult
from sake.provider.exceptions import LlmError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    CompletionResponse,
    FinishReason,
)

DrainMessages = Callable[[], Awaitable[list[UserQueueItem]]]
RequeueMessages = Callable[
    [Literal["steering", "follow_up"], Sequence[UserQueueItem]], None
]
PrepareNextTurn = Callable[[int, TurnSnapshot], Awaitable[TurnSnapshot | None]]
PreStop = Callable[[], Awaitable[str | None]]
PendingSource = Literal["steering", "follow_up", "pre_stop", "loop_redirect"]

logger = logging.getLogger(__name__)


def _return_pending(
    requeue_pending: RequeueMessages | None,
    source: PendingSource,
    pending: list[UserQueueItem],
) -> None:
    if pending and requeue_pending is not None and source in ("steering", "follow_up"):
        requeue_pending(source, pending)
        pending.clear()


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
        requeue_pending: RequeueMessages | None = None,
        prepare_next_turn: PrepareNextTurn | None = None,
        pre_stop: PreStop | None = None,
        request_kwargs: dict[str, Any] | None = None,
        propagate_cancel: bool = False,
    ) -> None:
        self.provider = provider
        self.runtime = runtime
        self.config = config or LoopConfig()
        self.model = model
        self.request_kwargs = request_kwargs or {}
        self.get_steering = get_steering
        self.get_follow_up = get_follow_up
        self.requeue_pending = requeue_pending
        self.prepare_next_turn = prepare_next_turn
        self.pre_stop = pre_stop
        self.propagate_cancel = propagate_cancel

    async def run(self) -> LoopResult:
        """Run the loop through the pure function wrapper."""
        managed = self.provider
        with_no_retries: Callable[[], ProviderForLoop] | None = getattr(
            managed, "with_no_sdk_retries", None
        )
        if callable(with_no_retries):
            managed = cast(ProviderForLoop, with_no_retries())
        return await run_agent_loop(
            self.runtime,
            TurnSnapshot(
                model=self.model,
                stream=self.config.stream,
                create_completion=managed.create_chat_completion,
                stream_completion=managed.stream_chat_completion,
                request_kwargs=self.request_kwargs,
            ),
            self.config,
            get_steering=self.get_steering,
            get_follow_up=self.get_follow_up,
            requeue_pending=self.requeue_pending,
            prepare_next_turn=self.prepare_next_turn,
            pre_stop=self.pre_stop,
            propagate_cancel=self.propagate_cancel,
        )


async def run_agent_loop(
    runtime: RuntimeForLoop,
    initial_snapshot: TurnSnapshot,
    config: LoopConfig | None = None,
    *,
    get_steering: DrainMessages | None = None,
    get_follow_up: DrainMessages | None = None,
    requeue_pending: RequeueMessages | None = None,
    prepare_next_turn: PrepareNextTurn | None = None,
    pre_stop: PreStop | None = None,
    propagate_cancel: bool = False,
) -> LoopResult:
    """Run the replayable loop spine with injected provider callables."""
    loop_config = (config or LoopConfig()).model_copy(deep=True)
    state = LoopState()
    snapshot = initial_snapshot
    failure_streaks: dict[str, int] = {}
    redirect_counts: dict[str, int] = {}
    settlement = LoopSettlement(runtime, propagate_cancel=propagate_cancel)
    turn = 0
    active_turn: int | None = None
    active_step: LoopStep | None = None
    pending: list[UserQueueItem] = []
    pending_source: PendingSource = "steering"
    runtime_state: Any = runtime
    prev_served_model: str | None = getattr(runtime_state, "_last_served_model", None)
    try:
        await settlement.start(loop_config.max_steps)
        pending = await _drain_messages(get_steering)
        while True:
            has_more_tools = True
            while has_more_tools or pending:
                if loop_config.max_steps is not None and turn >= loop_config.max_steps:
                    _return_pending(requeue_pending, pending_source, pending)
                    await runtime.append_event(
                        "loop.max_steps",
                        {"max_steps": loop_config.max_steps},
                    )
                    return await settlement.finish(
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
                injected = 0
                while pending:
                    item = pending[0]
                    if isinstance(item, QueuedUserMessage) and item.images:
                        await runtime.append_user(item.text, images=item.images)
                    elif isinstance(item, QueuedUserMessage):
                        await runtime.append_user(item.text)
                    else:
                        await runtime.append_user(item)
                    pending.pop(0)
                    injected += 1
                if injected:
                    if pending_source in ("steering", "follow_up"):
                        failure_streaks.clear()
                        redirect_counts.clear()
                    await runtime.append_event(
                        "steering.injected",
                        {"turn": turn, "count": injected, "source": pending_source},
                    )

                response = await call_provider(
                    runtime,
                    snapshot,
                    loop_config.provider_retry,
                )
                served = response.served_model
                if served:
                    drifted = (
                        prev_served_model is not None and served != prev_served_model
                    )
                    first_mismatch = (
                        prev_served_model is None and served != snapshot.model
                    )
                    if drifted or first_mismatch:
                        await runtime.append_event(
                            "provider.served_model",
                            {
                                "requested_model": snapshot.model,
                                "served_model": served,
                                "previous_served_model": prev_served_model,
                            },
                        )
                        logger.info(
                            "served_model mismatch requested=%s served=%s previous=%s",
                            snapshot.model,
                            served,
                            prev_served_model,
                        )
                    prev_served_model = served
                    runtime_state._last_served_model = served
                await runtime.append_assistant_response(response, model=snapshot.model)
                step = _step_from_response(turn, response)
                active_step = step
                state.record_step(step)

                batch: ToolExecutionBatch | None = None
                tool_calls = _tool_calls(response)
                if (
                    not tool_calls
                    and step.finish_reason == FinishReason.LENGTH
                    and not step.assistant_text.strip()
                ):
                    raise OutputTruncatedEmpty(OUTPUT_TRUNCATED_EMPTY_MESSAGE)
                choice = response.choices[0]
                if choice.finish_reason_detail and choice.finish_reason in (
                    FinishReason.CONTENT_FILTER,
                    FinishReason.ERROR,
                ):
                    msg = (
                        f"Provider response incomplete ({choice.finish_reason_detail})."
                    )
                    raise IncompleteResponse(msg)
                has_more_tools = bool(tool_calls)
                pending_redirect: tuple[ToolResult, int, str, int] | None = None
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
                        await settlement.emit_turn_finish(turn, step)
                        active_turn = None
                        return await settlement.finish(
                            LoopStatus.TOOL_ERROR,
                            state,
                            stop_reason="fatal_tool_result",
                            error=fatal.content,
                            error_type=fatal.status,
                        )
                    tripped_list = collect_tripped_streaks(
                        batch.results,
                        failure_streaks,
                        loop_config.loop_gate_threshold,
                    )
                    clear_progressed_redirects(
                        batch.results, failure_streaks, redirect_counts
                    )
                    if tripped_list:
                        exhausted = next(
                            (
                                (failure, count)
                                for failure, count in tripped_list
                                if redirect_counts.get(
                                    f"{failure.tool_name}:{failure.status}", 0
                                )
                                >= loop_config.loop_gate_redirects
                            ),
                            None,
                        )
                        if exhausted is not None:
                            failure, count = exhausted
                            await runtime.append_event(
                                "loop.gate.tripped",
                                {
                                    "turn": turn,
                                    "tool": failure.tool_name,
                                    "count": count,
                                },
                            )
                            await settlement.emit_turn_finish(turn, step)
                            active_turn = None
                            return await settlement.finish(
                                LoopStatus.TOOL_ERROR,
                                state,
                                stop_reason="loop_gate",
                                error=format_loop_gate_error(failure, count),
                                error_type=failure.status,
                            )
                        failure, count = tripped_list[0]
                        gate_key = f"{failure.tool_name}:{failure.status}"
                        used = redirect_counts.get(gate_key, 0)
                        pending_redirect = (failure, count, gate_key, used + 1)

                await settlement.emit_turn_finish(turn, step)
                active_turn = None
                if batch is not None and batch.terminate:
                    return await settlement.finish(
                        LoopStatus.COMPLETED,
                        state,
                        stop_reason="tool_terminate",
                    )
                pending = await _drain_messages(get_steering)
                pending_source = "steering"
                has_turn_budget = (
                    loop_config.max_steps is None or turn < loop_config.max_steps
                )
                if not pending and pending_redirect is not None and has_turn_budget:
                    failure, count, gate_key, next_redirect = pending_redirect
                    redirect_counts[gate_key] = next_redirect
                    await runtime.append_event(
                        "loop.gate.redirect",
                        {
                            "turn": turn,
                            "tool": failure.tool_name,
                            "status": failure.status,
                            "count": count,
                            "redirect": next_redirect,
                        },
                    )
                    pending = [format_loop_gate_redirect(failure, count)]
                    pending_source = "loop_redirect"

            follow = await _drain_messages(get_follow_up)
            if follow:
                pending = follow
                pending_source = "follow_up"
                continue
            if pre_stop is not None:
                nudge = await pre_stop()
                if nudge:
                    pending = [nudge]
                    pending_source = "pre_stop"
                    continue
                if late := await _drain_messages(get_steering):
                    pending, pending_source = late, "steering"
                    continue
                if late := await _drain_messages(get_follow_up):
                    pending, pending_source = late, "follow_up"
                    continue
            return await settlement.finish(
                LoopStatus.COMPLETED,
                state,
                stop_reason="assistant_completed",
            )
    except asyncio.CancelledError as exc:
        _return_pending(requeue_pending, pending_source, pending)
        await settlement.emit_turn_finish(active_turn, active_step)
        await settlement.emit_error(LoopStatus.CANCELLED, exc)
        result = await settlement.finish(
            LoopStatus.CANCELLED,
            state,
            stop_reason="cancelled",
            error=str(exc),
            error_type=type(exc).__name__,
        )
        if propagate_cancel:
            raise
        return result
    except LoopStateError as exc:
        _return_pending(requeue_pending, pending_source, pending)
        await settlement.emit_turn_finish(active_turn, active_step)
        await settlement.emit_error(LoopStatus.PROVIDER_ERROR, exc)
        return await settlement.finish(
            LoopStatus.PROVIDER_ERROR,
            state,
            stop_reason="stream_state_error",
            error=str(exc),
            error_type=type(exc).__name__,
        )
    except LlmError as exc:
        _return_pending(requeue_pending, pending_source, pending)
        await settlement.emit_turn_finish(active_turn, active_step)
        await settlement.emit_error(
            LoopStatus.PROVIDER_ERROR,
            exc,
            status_code=getattr(exc, "status_code", None),
        )
        error_class = getattr(getattr(exc, "error_class", None), "value", None)
        return await settlement.finish(
            LoopStatus.PROVIDER_ERROR,
            state,
            stop_reason=(
                exc.stop_reason
                if isinstance(exc, (OutputTruncatedEmpty, IncompleteResponse))
                else "provider_error"
            ),
            error=str(exc),
            error_type=type(exc).__name__,
            error_class=error_class,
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
