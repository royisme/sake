"""Deterministic concurrency tests for ``AgentHost``.

Every race is synchronized with ``asyncio.Event`` barriers, tape-write
signals, and an injectable clock — never ``asyncio.sleep`` time waits
(``sleep(0)`` only as a single event-loop yield inside bounded barriers).

Covers: control action vs. concurrent submit (generation ownership);
capacity-queue cancellation; eviction safety, multi-owner pinning, and
``cycles.py`` guards; the complete ``stop()`` drain; pause reaching queued
tasks.
"""

import asyncio
import sys
from collections import deque
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from sake.agent.harness import AdmissionDecision
from sake.agent.loop import LoopStatus
from sake.host import (
    AgentHost,
    HostConfig,
    HostRunStatus,
    HostStoppingError,
    HostTurnContext,
    HostTurnResult,
)
from sake.host.cycles import continue_goal
from sake.host.types import Source
from sake.session import FileTapeStore


class _SignalSession:
    """Duck-typed session whose tape signals when a run_state reason lands.

    ``signals`` maps a run_state ``reason`` to an ``asyncio.Event`` set when
    an event with that reason is appended — a barrier on tape writes without
    polling or sleeping.
    """

    _next_id = 0

    def __init__(self, workspace: Path, *, session_id: str | None = None) -> None:
        cls = type(self)
        cls._next_id += 1
        sid = session_id or f"cs{cls._next_id}"
        self.signals: dict[str, asyncio.Event] = {}
        self.session = SimpleNamespace(
            stream_sinks=[],
            tape=SimpleNamespace(append_event=self._record_event, events=[]),
        )
        self.record = SimpleNamespace(meta=SimpleNamespace(id=sid, updated=sid))
        self.steering_queue: deque[str] = deque()
        self.follow_up_queue: deque[str] = deque()
        self.workspace = workspace

    def _record_event(self, event_type: str, data: dict) -> None:
        self.session.tape.events.append({"type": event_type, "data": data})
        if event_type == "host.run_state":
            event = self.signals.get(data.get("reason"))
            if event is not None:
                event.set()

    def steer(self, text: str) -> None:
        self.steering_queue.append(text)

    def follow_up(self, text: str) -> None:
        self.follow_up_queue.append(text)


def _factory(store: FileTapeStore, calls: list[str]):
    def factory(workspace: Path, **kwargs: object) -> _SignalSession:
        sid = kwargs.get("session_id")
        calls.append(sid or "")
        if sid is not None and not (store.sessions_dir / f"{sid}.jsonl").exists():
            msg = f"Unknown session: {sid}"
            raise FileNotFoundError(msg)
        return _SignalSession(workspace, session_id=sid)

    return factory


def _host(tmp_path: Path, **config_kwargs: object) -> AgentHost:
    store = FileTapeStore(tmp_path / "sessions")
    return AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(**config_kwargs),  # type: ignore[arg-type]
    )


def _run_states(session: _SignalSession) -> list[dict]:
    return [e for e in session.session.tape.events if e.get("type") == "host.run_state"]


async def _yield_until(predicate, what: str) -> None:
    """Bounded yield-based barrier (``sleep(0)`` only — never a time wait)."""
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0)
    pytest.fail(f"barrier never satisfied: {what}")


@pytest.mark.parametrize("action", ["cancel", "pause", "timeout"])
@pytest.mark.asyncio
async def test_control_action_vs_concurrent_submit_ownership(
    tmp_path: Path, action: str
) -> None:
    """A cancel/pause/timeout on Run A racing a new submit for the same sid.

    Run A's teardown is blocked on an ``asyncio.Event`` gate; the control
    action fires while it is stuck; Run B is submitted for the same sid; the
    gate is released. The final tape tail and ``HostRunSnapshot`` must belong
    to B, and zero A events may land after B's RUNNING.
    """
    config_kwargs = {"turn_timeout_seconds": 0.05} if action == "timeout" else {}
    host = _host(tmp_path, **config_kwargs)
    sid = host.open_session("s1").record.meta.id
    session = host._sessions[sid]
    started = asyncio.Event()
    teardown_started = asyncio.Event()
    gate = asyncio.Event()
    release = asyncio.Event()
    timeout_recorded = asyncio.Event()
    session.signals["timeout"] = timeout_recorded
    b_ran: list[AdmissionDecision] = []

    async def first(ctx: HostTurnContext) -> HostTurnResult | None:
        started.set()
        if action == "timeout":
            # The wall-clock budget cancels this await; the CancelledError
            # must propagate (no finally) so the timeout records PAUSED.
            await release.wait()
            return HostTurnResult()
        try:
            await release.wait()
        finally:
            # Gated teardown: hold the task open past the control action.
            # No ``return`` here — that would swallow the cancellation.
            teardown_started.set()
            await gate.wait()

    async def second(ctx: HostTurnContext) -> HostTurnResult | None:
        b_ran.append(ctx.decision)
        return HostTurnResult(command_result="b")

    sub_a = await host.submit(sid, "a", on_turn=first)
    await started.wait()
    generation_a = host._active_generation[sid]

    if action == "timeout":
        # Deterministic barrier: the tape signal fires when PAUSED/timeout is
        # recorded; A's task then unwinds synchronously.
        await timeout_recorded.wait()
        await sub_a.wait()
        release.set()
        sub_b = await host.submit(sid, "b", on_turn=second)
        result_b = await sub_b.wait()
    else:
        control = host.cancel(sid) if action == "cancel" else host.pause(sid)
        control_task = asyncio.create_task(control)
        # A's task received the cancellation and is stuck in its gated
        # teardown; the control writer awaits it (holding the admission lock).
        await teardown_started.wait()
        # B is submitted while A's teardown is still in flight: it must wait
        # for the admission window, then own the session as a fresh generation.
        submit_b = asyncio.create_task(host.submit(sid, "b", on_turn=second))
        gate.set()
        await control_task
        sub_b = await submit_b
        result_b = await sub_b.wait()
        assert sub_a.task.cancelled()

    assert result_b is not None and result_b.command_result == "b"
    assert b_ran == [AdmissionDecision.PROCESS]
    # Monotonic generation: B is a NEW generation, never a reuse of A's.
    generation_b = host._active_generation[sid]
    assert generation_b > generation_a

    states = _run_states(session)
    middle = "cancelled" if action == "cancel" else "paused"
    assert [s["data"]["status"] for s in states] == [
        "running",
        middle,
        "running",
        "completed",
    ]
    expected_reason = {
        "cancel": "user_cancel",
        "pause": "user_pause",
        "timeout": "timeout",
    }[action]
    assert states[1]["data"]["reason"] == expected_reason
    # Zero A events land after B's RUNNING: A's whole tape prefix precedes
    # B's terminal COMPLETED, and the durable snapshot is B's.
    assert host.snapshot(sid).status is HostRunStatus.COMPLETED


@pytest.mark.parametrize("action", ["cancel", "pause"])
@pytest.mark.asyncio
async def test_capacity_queued_run_controlled_before_start(
    tmp_path: Path, action: str
) -> None:
    """A PROCESS submission queued at full capacity, then cancelled/paused.

    The queued run never starts its ``on_turn`` body and leaves clean state,
    and the capacity semaphore is not inflated: a cancel while queued must not
    release a slot it never acquired.
    """
    host = _host(tmp_path, max_active_runs=1)
    sid_a = host.open_session("a").record.meta.id
    sid_b = host.open_session("b").record.meta.id
    a_started, a_release = asyncio.Event(), asyncio.Event()
    b_ran: list[AdmissionDecision] = []

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        a_started.set()
        await a_release.wait()
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        b_ran.append(ctx.decision)
        return HostTurnResult()

    sub_a = await host.submit(sid_a, "x", on_turn=on_a)
    await a_started.wait()  # A holds the single slot
    sub_b = await host.submit(sid_b, "y", on_turn=on_b)  # B queues at capacity
    await _yield_until(
        lambda: sid_b in host._capacity_waiting, "B reaching the capacity wait"
    )
    assert host.snapshot(sid_b).reason == "capacity_queue"

    control = host.cancel(sid_b) if action == "cancel" else host.pause(sid_b)
    control_task = asyncio.create_task(control)
    requested = (
        host._control.cancel_requested
        if action == "cancel"
        else host._control.pause_requested
    )
    await _yield_until(lambda: requested(sid_b), f"{action} intent marked")

    a_release.set()  # free the slot; B (already cancelled) must not start
    await control_task
    with suppress(asyncio.CancelledError):
        await sub_b.wait()
    with suppress(asyncio.CancelledError):
        await sub_a.wait()

    # The queued run never started its body and left clean state.
    assert b_ran == []
    assert sub_b.task.cancelled()
    session_b = host._sessions[sid_b]
    assert _run_states(session_b) == []
    assert host.snapshot(sid_b).status is HostRunStatus.IDLE

    # The semaphore was not inflated: with max_active_runs=1, two fresh runs
    # must still serialize. An over-release would let them overlap.
    c_started, c_release = asyncio.Event(), asyncio.Event()
    started_order: list[str] = []

    async def on_c(ctx: HostTurnContext) -> HostTurnResult | None:
        started_order.append("c")
        c_started.set()
        await c_release.wait()
        return HostTurnResult()

    async def on_d(ctx: HostTurnContext) -> HostTurnResult | None:
        started_order.append("d")
        return HostTurnResult()

    sid_c = host.open_session("c").record.meta.id
    sid_d = host.open_session("d").record.meta.id
    sub_c = await host.submit(sid_c, "z", on_turn=on_c)
    sub_d = await host.submit(sid_d, "w", on_turn=on_d)
    await c_started.wait()
    for _ in range(5):
        await asyncio.sleep(0)
    assert started_order == ["c"]  # d still blocked at capacity → semaphore clean
    c_release.set()
    await sub_c.wait()
    await sub_d.wait()
    assert started_order == ["c", "d"]


@pytest.mark.asyncio
async def test_pause_cancels_queued_tasks_behind_the_running_turn(
    tmp_path: Path,
) -> None:
    """pause cancels every live task for the session, not just the tracked one.

    A busy submission stuck in its turn body (queued behind the running turn)
    must not survive the pause.
    """
    host = _host(tmp_path)
    sid = host.open_session("s1").record.meta.id
    started, b_started = asyncio.Event(), asyncio.Event()

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        started.set()
        await asyncio.Event().wait()  # never resolves; pause cancels it
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        b_started.set()
        await asyncio.Event().wait()  # busy submission stuck in its turn body
        return None

    sub_a = await host.submit(sid, "a", on_turn=on_a)
    await started.wait()
    sub_b = await host.submit(sid, "b", on_turn=on_b)
    await b_started.wait()
    await host.pause(sid)
    assert sub_a.task.cancelled()
    assert sub_b.task.cancelled()
    assert host.snapshot(sid).status is HostRunStatus.PAUSED


@pytest.mark.asyncio
async def test_eviction_skips_queued_teardown_and_multi_owner_pins(
    tmp_path: Path,
) -> None:
    """The idle sweep never evicts a session with a queued live task, an
    active teardown, or any remaining pin owner."""
    now = [datetime(2026, 1, 1, tzinfo=UTC)]

    def clock() -> datetime:
        return now[0]

    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(idle_evict_seconds=60.0),
        clock=clock,
    )
    for sid in ("queued", "teardown", "pinned", "plain"):
        host.open_session(sid)

    # "queued": a tracked turn finishes while a busy submission stays live in
    # ``_all_tasks`` — the session must survive with an empty ``_tasks`` slot.
    q_started, q_release, q2_release = (asyncio.Event() for _ in range(3))

    async def on_q1(ctx: HostTurnContext) -> HostTurnResult | None:
        q_started.set()
        await q_release.wait()
        return HostTurnResult()

    async def on_q2(ctx: HostTurnContext) -> HostTurnResult | None:
        await q2_release.wait()
        return None

    sid_q = "queued"
    sub_q1 = await host.submit(sid_q, "a", on_turn=on_q1)
    await q_started.wait()
    sub_q2 = await host.submit(sid_q, "b", on_turn=on_q2)  # busy, queued behind
    q_release.set()
    await sub_q1.wait()
    await _yield_until(lambda: sid_q not in host._tasks, "the tracked task retiring")
    assert sid_q in host._all_tasks  # the queued busy task is still live

    # "teardown": a cancel whose task teardown is gated mid-flight.
    t_started, t_release = asyncio.Event(), asyncio.Event()

    async def on_t(ctx: HostTurnContext) -> HostTurnResult | None:
        t_started.set()
        try:
            await asyncio.Event().wait()  # never resolves; cancel arrives
        finally:
            # Stay mid-teardown (task not done) until the test releases it.
            await t_release.wait()

    sid_t = "teardown"
    await host.submit(sid_t, "c", on_turn=on_t)
    await t_started.wait()
    control_task = asyncio.create_task(host.cancel(sid_t))
    await _yield_until(
        lambda: host._control.cancel_requested(sid_t), "cancel intent marked"
    )

    # "pinned": two owners; "plain": idle, unpinned.
    host.pin_session("pinned", "tui")
    host.pin_session("pinned", "swarm")

    now[0] += timedelta(minutes=5)  # past the 60s idle threshold
    host._sweep_idle()
    assert sid_q in host._sessions  # queued live task in _all_tasks
    assert sid_t in host._sessions  # active teardown (live task + intent)
    assert "pinned" in host._sessions  # pinned by two owners
    assert "plain" not in host._sessions  # the only truly idle session

    # Unpinning one owner keeps the session pinned while the other remains.
    host.unpin_session("pinned", "tui")
    host._sweep_idle()
    assert "pinned" in host._sessions
    # Unpinning an absent owner is a safe no-op.
    host.unpin_session("pinned", "nobody")
    host.unpin_session("never-pinned", "tui")
    host._sweep_idle()
    assert "pinned" in host._sessions
    # The last owner unpins → now evictable.
    host.unpin_session("pinned", "swarm")
    host._sweep_idle()
    assert "pinned" not in host._sessions

    # Cleanup: let the gated teardown and the queued busy task finish.
    t_release.set()
    q2_release.set()
    await control_task
    with suppress(asyncio.CancelledError):
        await sub_q2.wait()


@pytest.mark.asyncio
async def test_continue_goal_terminates_cleanly_on_missing_or_stale_generation(
    tmp_path: Path,
) -> None:
    """``cycles.py`` must not KeyError or fabricate a snapshot when the
    projection is missing (evicted) or the generation went stale."""
    host = _host(tmp_path)
    sid = host.open_session("s1").record.meta.id
    session = host._sessions[sid]
    session.goal = None
    turn_result = HostTurnResult(
        loop_result=SimpleNamespace(status=LoopStatus.MAX_STEPS, steps=())
    )
    events_before = len(session.session.tape.events)

    # Missing projection (session evicted mid-cycle): clean abort, no KeyError.
    result = await continue_goal(
        session,
        turn_result,
        config=HostConfig(),
        snapshots={},
        source=Source.USER,
    )
    assert result is turn_result
    assert len(session.session.tape.events) == events_before

    # Stale generation: aborts silently with zero tape writes.
    snapshots = {sid: host.snapshot(sid)}
    result = await continue_goal(
        session,
        turn_result,
        config=HostConfig(),
        snapshots=snapshots,
        source=Source.USER,
        is_current=lambda: False,
    )
    assert result is turn_result
    assert len(session.session.tape.events) == events_before


@pytest.mark.asyncio
async def test_stop_drains_all_live_tasks_and_rejects_new_submissions(
    tmp_path: Path,
) -> None:
    """``stop()`` closes ingress, drains tasks queued behind the tracked run
    (not just a ``_tasks`` snapshot), and rejects new submissions."""
    host = _host(tmp_path, shutdown_grace_seconds=0.1)
    sid = host.open_session("s1").record.meta.id
    session = host._sessions[sid]
    a_started, service_stopped = asyncio.Event(), asyncio.Event()
    a_release, b_release = asyncio.Event(), asyncio.Event()

    class _SignallingService:
        async def start(self, host: object) -> None:
            return None

        async def stop(self) -> None:
            service_stopped.set()

    host.services.append(_SignallingService())  # type: ignore[arg-type]
    await host.start()

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        a_started.set()
        await a_release.wait()
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        await b_release.wait()  # stuck busy turn queued behind A's run
        return None

    sub_a = await host.submit(sid, "a", on_turn=on_a)
    await a_started.wait()
    sub_b = await host.submit(sid, "b", on_turn=on_b)
    assert not sub_b.task.done()  # B's task is live but not the tracked one

    stop_task = asyncio.create_task(host.stop())
    await service_stopped.wait()  # stop() began: ingress is closed

    with pytest.raises(HostStoppingError):
        await host.submit(sid, "c", on_turn=on_a)
    with pytest.raises(HostStoppingError):
        await host.resume(sid, on_turn=on_a)

    # The drain reaches BOTH tasks: the tracked run and the queued busy task
    # are cancelled and awaited within the grace budget.
    await asyncio.wait_for(stop_task, timeout=5.0)
    assert sub_a.task.cancelled()
    assert sub_b.task.cancelled()
    states = _run_states(session)
    assert states[-1]["data"]["status"] == "cancelled"
    assert states[-1]["data"]["reason"] == "shutdown_cancel"
    assert host.snapshot(sid).status is HostRunStatus.CANCELLED


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="asyncio.eager_task_factory was added in Python 3.12",
)
@pytest.mark.asyncio
async def test_launch_turn_safe_under_eager_task_factory(tmp_path: Path) -> None:
    loop = asyncio.get_running_loop()
    previous_factory = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        host = _host(tmp_path, max_concurrent_runs=2)
        session = _SignalSession(tmp_path)
        sid = host.adopt(session)  # type: ignore[arg-type]
        await host.start()
        seen: list[str] = []

        async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
            seen.append(ctx.session_id)
            await asyncio.sleep(0)
            return HostTurnResult()

        sub = await host.submit(sid, "hello under eager factory", on_turn=on_turn)
        await sub.wait()
        assert seen == [sid]
        assert host.snapshot(sid).status is HostRunStatus.COMPLETED
        assert sid not in host._tasks

        async def instant_turn(ctx: HostTurnContext) -> HostTurnResult | None:
            seen.append(f"instant:{ctx.session_id}")
            return HostTurnResult()

        sub2 = await host.submit(sid, "instant eager", on_turn=instant_turn)
        await sub2.wait()
        assert seen == [sid, f"instant:{sid}"]
        assert host.snapshot(sid).status is HostRunStatus.COMPLETED
        assert sid not in host._tasks
        await host.stop()
    finally:
        loop.set_task_factory(previous_factory)
