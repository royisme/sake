"""Teardown, resume, turn-body, drain, and sweep helpers for ``AgentHost``."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextlib import nullcontext as _nullcontext
from contextlib import suppress
from typing import TYPE_CHECKING

from sake.agent.harness import AdmissionDecision, AgentSession, TurnAdmission
from sake.agent.harness import queues as _queues
from sake.config import DEFAULT_SESSION_MAX_STEPS
from sake.host.cycles import continue_goal
from sake.host.eviction import select_idle_evictions
from sake.host.persistence import record_transition
from sake.host.state import HostReason, HostRunStatus, HostStateError
from sake.host.types import HostSubmission, HostTurnContext, HostTurnResult, Source

if TYPE_CHECKING:
    from sake.host.runtime import AgentHost

# Fixed continuation prompt for ``resume`` — application text, not LLM output.
_RESUME_PROMPT = (
    "Continue from the persisted task ledger and latest evidence. "
    "Do not repeat completed work. Verify before declaring completion."
)


def _live_tasks(host: AgentHost) -> set[asyncio.Task]:
    live = {task for task in host._tasks.values() if not task.done()}
    for bucket in host._all_tasks.values():
        live.update(task for task in bucket if not task.done())
    return live


def _cancel_all(host: AgentHost, session_id: str) -> set[asyncio.Task]:
    """Cancel every live task for a session (tracked run + queued submissions)
    and return the set so the caller can await the teardown."""
    targets = {t for t in host._all_tasks.get(session_id, ()) if not t.done()}
    task = host._tasks.pop(session_id, None)
    if task is not None and not task.done():
        targets.add(task)
    for target in targets:
        target.cancel()
    return targets


_BOUNDED_SYNTHETIC_SOURCES = frozenset(
    {Source.CRON, Source.HEARTBEAT, Source.SUBAGENT, Source.SWARM}
)


def session_busy(host: AgentHost, session_id: str) -> bool:
    """Whether the idle sweep must not evict ``session_id``."""
    task = host._tasks.get(session_id)
    if task is not None and not task.done():
        return True
    if any(not t.done() for t in host._all_tasks.get(session_id, ())):
        return True
    if session_id in host._capacity_waiting:
        return True
    if host._control.is_tracked(session_id):
        return True
    session = host._sessions.get(session_id)
    if session is not None and _queues.has_pending(session):
        return True
    return session_id in host._pins


async def run_turn_body(
    host: AgentHost,
    ctx: HostTurnContext,
    on_turn: Callable[[HostTurnContext], Awaitable[HostTurnResult | None]],
    admission: TurnAdmission,
    session: AgentSession,
    source: Source,
    is_current: Callable[[], bool] | None = None,
) -> HostTurnResult | None:
    """Run on_turn (+ goal continuation) under the turn timeout.

    Raises ``TimeoutError`` on expiry; the caller records PAUSED/timeout.
    """
    deadline = (
        asyncio.timeout(host.config.turn_timeout_seconds)
        if host.config.turn_timeout_seconds is not None
        else _nullcontext()
    )
    prev_loop_config = None
    cur_loop_config = getattr(session, "loop_config", None)
    if (
        admission.decision == AdmissionDecision.PROCESS
        and source in _BOUNDED_SYNTHETIC_SOURCES
        and cur_loop_config is not None
        and cur_loop_config.max_steps is None
    ):
        # Protect unattended synthetic runs sharing an interactive session.
        prev_loop_config = cur_loop_config
        session.loop_config = prev_loop_config.model_copy(
            update={"max_steps": DEFAULT_SESSION_MAX_STEPS}
        )
    try:
        async with deadline:
            frontend_result = await on_turn(ctx)
            if admission.decision == AdmissionDecision.PROCESS:
                cancel_watch, pause_watch = host._control.watchers(ctx.session_id)
                frontend_result = await continue_goal(
                    session,
                    frontend_result,
                    config=host.config,
                    snapshots=host._run_snapshots,
                    source=source,
                    cancel_requested=cancel_watch,
                    pause_requested=pause_watch,
                    is_current=is_current,
                )
    finally:
        if prev_loop_config is not None:
            session.loop_config = prev_loop_config
    return frontend_result


async def run_cancel(host: AgentHost, session_id: str) -> None:
    """Cancel the active run, await its teardown, persist CANCELLED.

    Idempotent on an idle/terminal session. A stale teardown (a newer run
    already took ownership) records nothing.
    """
    async with host._admission(session_id):
        generation = host._active_generation.get(session_id)
        # Record the intent BEFORE cancelling: the loop reports cancels and
        # pauses alike as CANCELLED; the intent tells them apart.
        host._control.mark_cancel(session_id)
        targets = _cancel_all(host, session_id)
        if targets:
            await asyncio.gather(*targets, return_exceptions=True)
        session = host._sessions.get(session_id)
        if session is None:
            return
        snap = host._run_snapshots.get(session_id)
        active = snap is not None and snap.status in (
            HostRunStatus.RUNNING,
            HostRunStatus.WAITING,
            HostRunStatus.PAUSED,
        )
        if not (targets or active):
            return
        if not host.is_current(session_id, generation):
            return
        with suppress(HostStateError):
            record_transition(
                session,
                host._run_snapshots,
                HostRunStatus.CANCELLED,
                reason=HostReason.USER_CANCEL,
            )


async def run_pause(host: AgentHost, session_id: str) -> None:
    """Pause the active run: cancel at the safe boundary, persist PAUSED.

    Idempotent; also stops a submission still queued at capacity (it never
    owned a run state, so it leaves no tape residue).
    """
    async with host._admission(session_id):
        session = host._sessions.get(session_id)
        if session is None:
            return
        snap = host._run_snapshots.get(session_id)
        queued = session_id in host._capacity_waiting
        active = snap is not None and snap.status in (
            HostRunStatus.RUNNING,
            HostRunStatus.WAITING,
        )
        if not active and not queued:
            return
        generation = host._active_generation.get(session_id)
        # Only this flag keeps the cycle runner from recording a user cancel.
        host._control.mark_pause(session_id)
        targets = _cancel_all(host, session_id)
        if targets:
            await asyncio.gather(*targets, return_exceptions=True)
        if not active:
            return
        if not host.is_current(session_id, generation):
            return
        with suppress(HostStateError):
            record_transition(
                session,
                host._run_snapshots,
                HostRunStatus.PAUSED,
                reason=HostReason.USER_PAUSE,
            )


async def run_resume(
    host: AgentHost,
    session_id: str,
    *,
    on_turn: Callable[[HostTurnContext], Awaitable[HostTurnResult | None]],
    stream_sink: object | None = None,
) -> HostSubmission:
    """Resume a paused/failed run via one normal host submission.

    Already-active states are idempotent rejections (a no-op submission).
    """
    snap = host._run_snapshots.get(session_id)
    if snap is not None and snap.status in (
        HostRunStatus.RUNNING,
        HostRunStatus.WAITING,
    ):

        async def _noop() -> HostTurnResult | None:
            return None

        return HostSubmission(asyncio.create_task(_noop()))
    return await host.submit(
        session_id,
        _RESUME_PROMPT,
        on_turn=on_turn,
        stream_sink=stream_sink,  # type: ignore[arg-type]
    )


def finalize_turn(
    host: AgentHost, session: AgentSession, generation: int | None
) -> None:
    """Persist the terminal transition after a PROCESS turn completes.

    A stale run writes nothing; a PROCESS turn that returned normally is
    COMPLETED (cancel is recorded by cancel/pause at the call site).
    """
    sid = session.record.meta.id  # type: ignore[attr-defined]
    if not host.is_current(sid, generation):
        return
    snap = host._run_snapshots.get(sid)
    if snap is None or snap.status is not HostRunStatus.RUNNING:
        return
    with suppress(HostStateError):
        record_transition(
            session,
            host._run_snapshots,
            HostRunStatus.COMPLETED,
            reason=HostReason.NORMAL_COMPLETION,
        )


def _record_shutdown_cancel(host: AgentHost, session_id: str) -> None:
    session = host._sessions.get(session_id)
    if session is None:
        return
    if not host.is_current(session_id, host._active_generation.get(session_id)):
        return
    with suppress(HostStateError):
        record_transition(
            session,
            host._run_snapshots,
            HostRunStatus.CANCELLED,
            reason=HostReason.SHUTDOWN_CANCEL,
        )


async def drain_all(host: AgentHost) -> None:
    """Stop-drain: drain ALL live tasks until empty or the grace budget ends.

    Reaches tasks queued behind the tracked run (``_all_tasks``), not just a
    ``_tasks`` snapshot. Leftovers at the deadline are recorded
    CANCELLED/shutdown_cancel, cancelled, and awaited.
    """
    deadline = time.monotonic() + host.config.shutdown_grace_seconds
    while True:
        live = _live_tasks(host)
        if not live:
            return
        remaining = max(deadline - time.monotonic(), 0.0)
        _, pending = await asyncio.wait(live, timeout=remaining)
        for session_id, task in list(host._tasks.items()):
            if task in pending:
                _record_shutdown_cancel(host, session_id)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if remaining <= 0.0 and _live_tasks(host):
            return


def _evict_tasks_for(host: AgentHost) -> set[asyncio.Task[object]]:
    tasks: set[asyncio.Task[object]] | None = getattr(
        host, "_evict_cleanup_tasks", None
    )
    if tasks is None:
        tasks = set()
        host._evict_cleanup_tasks = tasks  # type: ignore[attr-defined]
    return tasks


async def drain_evicted_cleanups(host: AgentHost) -> None:
    """Await any in-flight resource cleanups scheduled by ``sweep_idle``."""
    tasks = _evict_tasks_for(host)
    while tasks:
        batch = list(tasks)
        await asyncio.gather(*batch, return_exceptions=True)


def sweep_idle(host: AgentHost) -> None:
    """Drop idle, task-free, unpinned sessions from the in-memory registry.

    Lazy (called on each ``submit``). Generations/pins/locks survive
    eviction — the generation counter never resets on evict/reopen.
    """
    from sake.host.lifecycle import close_one_session_resources

    sids = list(host._sessions)
    evict = select_idle_evictions(
        sids,
        host._last_activity,
        now=host.clock(),
        idle_threshold_seconds=host.config.idle_evict_seconds,
        is_active=lambda sid: session_busy(host, sid),
    )
    tasks = _evict_tasks_for(host)
    for sid in evict:
        session = host._sessions.pop(sid, None)
        host._managers.pop(sid, None)
        host._run_snapshots.pop(sid, None)
        host._last_activity.pop(sid, None)
        host._control.clear(sid)
        if session is not None:
            with suppress(RuntimeError):
                task = asyncio.get_running_loop().create_task(
                    close_one_session_resources(session)
                )
                tasks.add(task)
                task.add_done_callback(tasks.discard)


__all__ = [
    "drain_all",
    "finalize_turn",
    "run_cancel",
    "run_pause",
    "run_resume",
    "run_turn_body",
    "sweep_idle",
]
