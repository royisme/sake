"""Turn submission orchestration for ``AgentHost``.

Holds the admission adapter and task body launched by ``AgentHost.submit``:
capacity admission, the per-turn timeout, run-state transitions, and the
single-writer task registry. Free functions over the host's mutable state —
internal helpers, not public API.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING

from sake.agent.harness import (
    AdmissionDecision,
    AgentSession,
    BusyMode,
    TurnAdmission,
    TurnManager,
)
from sake.agent.runtime.stream import StreamSink
from sake.host.context import bind_session
from sake.host.persistence import record_transition
from sake.host.state import HostReason, HostRunStatus, HostStateError
from sake.host.types import HostSubmission, HostTurnContext, HostTurnResult, Source
from sake.provider.types import ImageAttachment

if TYPE_CHECKING:
    from sake.host.runtime import AgentHost


async def launch_turn(
    host: AgentHost,
    session: AgentSession,
    manager: TurnManager,
    session_id: str,
    text: str,
    on_turn: Callable[[HostTurnContext], Awaitable[HostTurnResult | None]],
    stream_sink: StreamSink | None,
    source: Source,
    images: Sequence[ImageAttachment] | None = None,
    busy_mode: BusyMode | None = None,
) -> HostSubmission:
    """Build the host task for one submission and register it on the host.

    Non-blocking: returns immediately; the turn runs as a background task.
    ``wait()`` yields the PROCESS turn's result, or None for an acknowledged
    busy (FOLLOW_UP/STEER) turn.
    """
    result_slot: list[HostTurnResult | None] = []
    processed = False
    # The run generation owned by this submission's PROCESS turn; None until
    # PROCESS admission. Every writer below verifies it before touching tape
    # or registries — a stale generation writes nothing.
    generation: list[int | None] = [None]

    async def adapted(admission: TurnAdmission) -> HostTurnResult | None:
        nonlocal processed
        ctx = HostTurnContext(
            session_id=admission.session_id,
            decision=admission.decision,
            queue_depth=admission.queue_depth,
            source=source,
        )
        acquired = False
        if admission.decision == AdmissionDecision.PROCESS:
            # Ownership starts before the capacity wait so a queued submission
            # has an identifiable owner; busy ACKs never get a generation.
            generation[0] = host.begin_run(session_id)
            # Claim the tracked slot unconditionally: a prior run may still be
            # unwinding past the manager lock, and snapshot()/cancel()/pause()
            # must track this run from the moment it owns the generation.
            current_task = asyncio.current_task()
            if current_task is not None:
                host._tasks[session_id] = current_task
            host._capacity_waiting.add(session_id)
            try:
                await host._capacity.acquire()
                acquired = True
            finally:
                host._capacity_waiting.discard(session_id)
        try:
            if admission.decision == AdmissionDecision.PROCESS and not processed:
                # The generation may have been invalidated while queued.
                if not host.is_current(session_id, generation[0]):
                    return None
                processed = True
                goal = getattr(session, "goal", None)
                goal_cycles = (
                    host.config.max_goal_cycles
                    if getattr(goal, "status", None) == "active"
                    and getattr(goal, "gate_kind", None) == "judge"
                    else 1
                )
                with suppress(HostStateError):
                    # already running (e.g. resume) → keep the prior state
                    record_transition(
                        session,
                        host._run_snapshots,
                        HostRunStatus.RUNNING,
                        reason=(
                            HostReason.SWARM_WAKE
                            if source is Source.SWARM
                            else HostReason.USER_SUBMISSION
                        ),
                        cycle=1,
                        max_cycles=goal_cycles,
                    )
            with bind_session(session_id):
                try:
                    frontend_result = await host._run_turn_body(
                        ctx,
                        on_turn,
                        admission,
                        session,
                        source,
                        is_current=lambda: host.is_current(session_id, generation[0]),
                    )
                except TimeoutError:
                    # A timeout is non-fatal: PAUSED/timeout is resumable.
                    if processed and host.is_current(session_id, generation[0]):
                        with suppress(HostStateError):
                            record_transition(
                                session,
                                host._run_snapshots,
                                HostRunStatus.PAUSED,
                                reason=HostReason.TIMEOUT,
                            )
                    frontend_result = HostTurnResult()
            result_slot.append(frontend_result)
            return frontend_result
        finally:
            # Release only a slot actually acquired: a cancel while queued
            # must not inflate the semaphore.
            if acquired:
                host._capacity.release()

    def _cleanup(done_task: asyncio.Task[HostTurnResult | None]) -> None:
        bucket = host._all_tasks.get(session_id)
        if bucket is not None:
            bucket.discard(done_task)
            if not bucket:
                host._all_tasks.pop(session_id, None)
        owns_slot = host._tasks.get(session_id) is done_task
        current = generation[0] is None or host.is_current(session_id, generation[0])
        if owns_slot and current:
            host._tasks.pop(session_id, None)

    async def run_turn() -> HostTurnResult | None:
        try:
            try:
                await manager.handle(
                    text,
                    images=images or None,
                    on_turn=adapted,
                    stream_sink=stream_sink,
                    busy_mode=busy_mode,
                    wait_when_busy=source is not Source.USER,
                )
            except asyncio.CancelledError:
                # cancel/pause record their own terminal transition at the call site.
                raise
            except Exception:
                if processed and host.is_current(session_id, generation[0]):
                    snap = host._run_snapshots.get(session_id)
                    if snap is not None and snap.status is HostRunStatus.RUNNING:
                        with suppress(HostStateError):
                            record_transition(
                                session,
                                host._run_snapshots,
                                HostRunStatus.FAILED,
                                reason=HostReason.TOOL_ERROR,
                            )
                raise
            if processed:
                host._finalize_turn(session, generation[0])
            return result_slot[0] if result_slot else None
        finally:
            current_task = asyncio.current_task()
            if current_task is not None:
                _cleanup(current_task)

    task = asyncio.create_task(run_turn(), name=f"host-turn-{session_id}")
    live = host._all_tasks.setdefault(session_id, set())
    live.add(task)
    task.add_done_callback(_cleanup)
    existing = host._tasks.get(session_id)
    if existing is None or existing is task or existing.done():
        if not task.done():
            host._tasks[session_id] = task
        elif existing is task:
            host._tasks.pop(session_id, None)
    else:

        def _retire(_t: object) -> None:
            if host._tasks.get(session_id) is existing:
                host._tasks.pop(session_id, None)

        existing.add_done_callback(_retire)
    return HostSubmission(task)
