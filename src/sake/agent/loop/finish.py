"""Loop settlement and closure with unique terminal events."""

from __future__ import annotations

import asyncio
import inspect

from sake.agent.loop.state import LoopState
from sake.agent.loop.types import LoopResult, LoopStatus, LoopStep, RuntimeForLoop


async def flush_runtime(runtime: RuntimeForLoop) -> None:
    flush = getattr(runtime, "flush", None)
    if callable(flush):
        result = flush()
        if inspect.isawaitable(result):
            await result


class LoopSettlement:
    """Commit loop lifecycle events at most once across cancellation."""

    def __init__(
        self, runtime: RuntimeForLoop, *, propagate_cancel: bool = False
    ) -> None:
        self._runtime = runtime
        self._propagate_cancel = propagate_cancel
        self.started = False
        self._closed_turn: int | None = None
        self._result: LoopResult | None = None

    async def start(self, max_steps: int | None) -> None:
        if self.started:
            return
        await self._runtime.append_event("loop.start", {"max_steps": max_steps})
        self.started = True
        await flush_runtime(self._runtime)

    async def emit_turn_finish(self, turn: int | None, step: LoopStep | None) -> None:
        if turn is None or turn == self._closed_turn:
            return
        self._closed_turn = turn
        await self._runtime.append_event(
            "loop.turn.finish",
            {
                "turn": turn,
                "finish_reason": step.finish_reason if step is not None else None,
                "tool_call_count": step.tool_call_count if step is not None else 0,
            },
        )
        await flush_runtime(self._runtime)

    async def emit_error(
        self,
        status: LoopStatus,
        exc: BaseException,
        **metadata: object,
    ) -> None:
        if self._result is not None:
            return
        event: dict[str, object] = {
            "status": status.value,
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        event.update(metadata)
        await self._runtime.append_event("loop.error", event)

    async def finish(
        self,
        status: LoopStatus,
        state: LoopState,
        *,
        stop_reason: str | None = None,
        error: str | None = None,
        error_type: str | None = None,
        error_class: str | None = None,
    ) -> LoopResult:
        if self._result is not None:
            return self._result
        result = LoopResult(
            status=status,
            steps=state.steps,
            assistant_text=state.assistant_text,
            stop_reason=stop_reason,
            error=error,
            error_type=error_type,
            error_class=error_class,
        )
        self._result = result
        await self._runtime.append_event(
            "loop.finish",
            {"status": status.value, "stop_reason": stop_reason},
        )
        try:
            await flush_runtime(self._runtime)
        except asyncio.CancelledError:
            # The terminal event is committed; cancellation during flush must
            # not overwrite it with a second terminal settlement.
            if self._propagate_cancel:
                raise
            return result
        return result
