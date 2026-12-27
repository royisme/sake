"""Owner-guarded final turn settlement and post-turn pending queue handoff."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from textual.css.query import NoMatches

from sake.agent.harness.queues import PoppedQueueItem, pop_next, requeue_front
from sake.agent.loop import LoopResult, LoopStatus
from sake.app.tui import streaming, ui_sync
from sake.app.tui.turn_state import TurnState
from sake.host import HostSubmission, HostTurnResult

_log = logging.getLogger(__name__)

_HANDOFF_TASKS: set[asyncio.Task[Any]] = set()


def is_active_owner(app: Any, target_sid: str | None, target_runtime: Any) -> bool:
    """Return True iff the TUI still displays ``target_sid`` and ``target_runtime``."""
    if target_sid is None:
        return True
    if getattr(app, "active_session_id", None) != target_sid:
        return False
    return target_runtime is None or getattr(app, "runtime", None) is target_runtime


def is_armed_judge_goal(runtime: Any) -> bool:
    """Return True when ``runtime`` owns an active armed judge goal."""
    goal = getattr(runtime, "goal", None) if runtime is not None else None
    return bool(
        goal
        and getattr(goal, "status", None) == "active"
        and getattr(goal, "gate_kind", None) == "judge"
        and getattr(goal, "activation", "armed") == "armed"
    )


def has_queues(runtime: Any) -> bool:
    """Return True when ``runtime`` exposes pending queue state."""
    return bool(
        runtime is not None
        and (
            callable(getattr(runtime, "pending_snapshot", None))
            or hasattr(runtime, "steering_queue")
            or hasattr(runtime, "follow_up_queue")
        )
    )


def sync_pending_if_active(
    app: Any, target_sid: str | None, target_runtime: Any
) -> None:
    """Refresh PendingQueueBar only when ``target_sid`` is still active."""
    if not is_active_owner(app, target_sid, target_runtime):
        return
    with contextlib.suppress(NoMatches):
        app._dock().sync_pending_from_runtime(target_runtime)


def _ended_early(
    status: LoopStatus, stop_reason: str, error: Exception | None = None
) -> HostTurnResult:
    return HostTurnResult(
        loop_result=LoopResult(
            status=status,
            steps=[],
            assistant_text="",
            stop_reason=stop_reason,
            error=f"{type(error).__name__}: {error}" if error else None,
            error_type=type(error).__name__ if error else None,
        )
    )


async def wait_for_turn(submission: HostSubmission) -> HostTurnResult | None:
    """Wait for a run; a cancelled or crashed one still yields a terminal result."""
    try:
        return await submission.wait()
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling() > 0:
            raise
        return _ended_early(LoopStatus.CANCELLED, "cancelled")
    except Exception as exc:
        _log.exception("turn crashed")
        return _ended_early(LoopStatus.TOOL_ERROR, "unexpected_error", exc)


def announced_success_signatures(app: Any) -> dict[Any, Any]:
    signatures = getattr(app, "_announced_success_signatures", None)
    if not isinstance(signatures, dict):
        signatures = {}
        with contextlib.suppress(AttributeError, TypeError):
            app._announced_success_signatures = signatures
    return signatures


def seed_success_dedup(app: Any, session_id: str | None, runtime: Any) -> None:
    if session_id is None or runtime is None:
        return
    done, abandoned, total = task_counts(runtime)
    if total == 0 or done < 1 or done + abandoned != total:
        return
    announced_success_signatures(app)[session_id] = ui_sync.task_signature(runtime)


async def settle_final_turn(
    app: Any,
    final_loop: Any,
    target_sid: str | None,
    target_runtime: Any,
    *,
    cycle_one_settled: bool,
    update_header: Callable[[Any], None],
) -> None:
    """Settle the visible turn from the host's final LoopResult if still active."""
    if not is_active_owner(app, target_sid, target_runtime):
        return
    if not cycle_one_settled:
        await app._stop_stream()
        if not is_active_owner(app, target_sid, target_runtime):
            return
    status = getattr(final_loop, "status", None)
    if status is None:
        sync_pending_if_active(app, target_sid, target_runtime)
        return
    sm = app._transcript.state_machine
    if status == LoopStatus.COMPLETED:
        answer = getattr(final_loop, "assistant_text", "") or ""
        if (
            not cycle_one_settled
            and not getattr(app, "_streamed_any", False)
            and answer
        ):
            await app._show_assistant_text(answer)
            if not is_active_owner(app, target_sid, target_runtime):
                return
        if not cycle_one_settled or sm.state in (
            TurnState.THINKING,
            TurnState.RUNNING,
            TurnState.AWAITING,
        ):
            sm.complete_turn(answer_text=answer)
        ledger_runtime = target_runtime or getattr(app, "runtime", None)
        done, abandoned, total = task_counts(ledger_runtime)
        if total > 0 and done >= 1 and done + abandoned == total:
            session_key = target_sid or getattr(app, "active_session_id", None)
            task_sig = ui_sync.task_signature(ledger_runtime)
            signatures = announced_success_signatures(app)
            if signatures.get(session_key) != task_sig:
                signatures[session_key] = task_sig
                await streaming.show_success_transient(app, done, total)
    elif status == LoopStatus.MAX_STEPS:
        if sm.state is not TurnState.INTERRUPTED:
            max_steps = target_runtime.loop_config.max_steps
            await app._show_assistant_text(
                f"**stopped:** step cap reached (max_steps={max_steps}) — "
                "press Enter to continue, or unset prefs.max_steps / "
                "set SAKE_MAX_STEPS=0 for unlimited."
            )
            if not is_active_owner(app, target_sid, target_runtime):
                return
            sm.interrupt_turn()
        update_header(app)
        sync_pending_if_active(app, target_sid, target_runtime)
    elif status == LoopStatus.CANCELLED:
        if sm.state is not TurnState.INTERRUPTED:
            sm.interrupt_turn()
        streaming.interrupt_spinner(app)
        ui_sync.sync_chrome(app)
        update_header(app)
        sync_pending_if_active(app, target_sid, target_runtime)
    else:
        if not cycle_one_settled or sm.state is not TurnState.FAILED:
            await streaming.finish_thinking_block(app)
            error = (
                getattr(final_loop, "error", None)
                or getattr(final_loop, "stop_reason", None)
                or status.value
            )
            await app._show_assistant_text(f"**error:** {error}")
            if not is_active_owner(app, target_sid, target_runtime):
                return
            sm.fail_turn(error, stderr=getattr(final_loop, "error", None) or "")
            streaming.fail_spinner(app, error)
        sync_pending_if_active(app, target_sid, target_runtime)
    if not cycle_one_settled and is_active_owner(app, target_sid, target_runtime):
        app._active_assistant = None
        app._streamed_any = False
        app._turn_had_assistant = False


def task_counts(runtime: Any) -> tuple[int, int, int]:
    """Return ``(done, abandoned, total)`` from the runtime task ledger."""
    return ui_sync.task_counts(runtime)


def _user_entry_count(runtime: Any) -> int:
    tape = getattr(getattr(runtime, "record", None), "tape", None)
    if tape is None:
        return 0
    return sum(1 for entry in tape.lineage() if entry.kind_value == "user")


def handoff_next_pending(
    app: Any,
    target_sid: str | None,
    target_runtime: Any,
    submit_fn: Callable[..., Awaitable[None]],
) -> bool:
    """Pop one queued item for ``target_runtime`` and start its own user turn."""
    if not has_queues(target_runtime):
        return False
    next_item: PoppedQueueItem | None = None
    with contextlib.suppress(AttributeError):
        next_item = pop_next(target_runtime)
    sync_pending_if_active(app, target_sid, target_runtime)
    if next_item is None:
        return False

    before_users = _user_entry_count(target_runtime)

    async def _run_handoff(item: PoppedQueueItem) -> None:
        requeued_by_admission = False

        def _mark_busy_admitted() -> None:
            nonlocal requeued_by_admission
            requeued_by_admission = True

        def _should_restore() -> bool:
            if requeued_by_admission:
                return False
            return _user_entry_count(target_runtime) <= before_users

        def _restore_if_needed() -> None:
            if _should_restore():
                with contextlib.suppress(AttributeError):
                    requeue_front(target_runtime, item.mode, _as_queue_items(item))
                sync_pending_if_active(app, target_sid, target_runtime)

        try:
            await submit_fn(
                app,
                item.text,
                images=item.images,
                target_sid=target_sid,
                target_runtime=target_runtime,
                on_busy_admitted=_mark_busy_admitted,
            )
            _restore_if_needed()
        except asyncio.CancelledError:
            _restore_if_needed()
        except Exception:
            _restore_if_needed()
            raise

    task = asyncio.create_task(_run_handoff(next_item))
    _HANDOFF_TASKS.add(task)
    task.add_done_callback(_HANDOFF_TASKS.discard)
    return True


def _as_queue_items(item: PoppedQueueItem) -> Sequence[Any]:
    from sake.agent.loop.types import QueuedUserMessage

    if item.images:
        return (QueuedUserMessage(text=item.text, images=item.images),)
    return (item.text,)


__all__ = [
    "announced_success_signatures",
    "handoff_next_pending",
    "has_queues",
    "is_active_owner",
    "is_armed_judge_goal",
    "seed_success_dedup",
    "settle_final_turn",
    "sync_pending_if_active",
    "wait_for_turn",
]
