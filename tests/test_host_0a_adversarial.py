"""Card 0-A adversarial host concurrency tests: deterministic, black-box."""

import asyncio
from collections import deque
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
from sake.host.state import project_run_state
from sake.session import FileTapeStore


class _FakeSession:
    def __init__(
        self,
        workspace: Path,
        *,
        session_id: str | None = None,
        events: list[dict] | None = None,
    ) -> None:
        sid = session_id or "auto"
        self.session = SimpleNamespace(
            stream_sinks=[],
            tape=SimpleNamespace(
                append_event=self._record_event,
                events=[] if events is None else events,
            ),
        )
        self.record = SimpleNamespace(meta=SimpleNamespace(id=sid, updated=sid))
        self.steering_queue: deque[str] = deque()
        self.follow_up_queue: deque[str] = deque()
        self.submitted: list[str] = []
        self.workspace = workspace
        self.goal = None

    def _record_event(self, event_type: str, data: dict) -> None:
        self.session.tape.events.append({"type": event_type, "data": data})

    def steer(self, text: str) -> None:
        self.steering_queue.append(text)

    def follow_up(self, text: str) -> None:
        self.follow_up_queue.append(text)

    async def submit_user(self, text: str) -> Any:
        self.submitted.append(text)
        return SimpleNamespace(status=LoopStatus.COMPLETED)


class _GoalSession(_FakeSession):
    def __init__(
        self,
        workspace: Path,
        *,
        session_id: str | None = None,
        events: list[dict] | None = None,
    ) -> None:
        super().__init__(workspace, session_id=session_id, events=events)
        self.goal = SimpleNamespace(status="active", gate_kind="judge")
        self.continuation_started = asyncio.Event()
        self.continuation_teardown = asyncio.Event()
        self.continuation_gate = asyncio.Event()

    async def submit_user(self, text: str) -> Any:
        self.submitted.append(text)
        if len(self.submitted) == 1:
            return SimpleNamespace(status=LoopStatus.MAX_STEPS)
        self.continuation_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.continuation_teardown.set()
            await _hold_teardown(self.continuation_gate)
        return SimpleNamespace(status=LoopStatus.COMPLETED)


def _host(
    tmp_path: Path,
    *,
    clock: Any = None,
    session_cls: type[_FakeSession] = _FakeSession,
    **config: Any,
) -> tuple[AgentHost, list[str], FileTapeStore]:
    store = FileTapeStore(tmp_path / "sessions")
    calls: list[str] = []
    events: dict[str, list[dict]] = {}

    def factory(workspace: Path, **kwargs: object) -> _FakeSession:
        sid = kwargs.get("session_id")
        assert isinstance(sid, str)
        if not (store.sessions_dir / f"{sid}.jsonl").exists():
            raise FileNotFoundError(sid)
        calls.append(sid)
        session = session_cls(
            workspace, session_id=sid, events=events.setdefault(sid, [])
        )
        record = store.load(sid)
        inner = session.session.tape.append_event

        def append(
            event_type: str, data: dict, _inner: Any = inner, _rec: Any = record
        ) -> None:
            _inner(event_type, data)
            _rec.tape.append_event(event_type, data)

        session.session.tape.append_event = append
        return session

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=factory,
        config=HostConfig(**config),
        **({} if clock is None else {"clock": clock}),
    )
    return host, calls, store


async def _pump(rounds: int = 1) -> None:
    loop = asyncio.get_running_loop()
    for _ in range(rounds):
        await asyncio.wait({loop.create_future()}, timeout=0)


def _run_states(session: Any) -> list[dict]:
    return [
        entry["data"]
        for entry in session.session.tape.events
        if entry.get("type") == "host.run_state"
    ]


def _statuses(session: Any) -> list[str]:
    return [data["status"] for data in _run_states(session)]


async def _hold_teardown(gate: asyncio.Event, *, tolerance: int = 3) -> None:
    """Block inside teardown until ``gate`` opens; tolerate a bounded number of
    cancels so an early test failure can never leave an uncancellable task."""
    for _ in range(tolerance):
        try:
            await asyncio.shield(gate.wait())
        except asyncio.CancelledError:
            continue
        return


def _blocked_turn(
    entered: asyncio.Event, teardown: asyncio.Event, gate: asyncio.Event
) -> Any:
    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            teardown.set()
            await _hold_teardown(gate)

    return on_turn


def _frontend(
    session: Any, label: str, decisions: list[AdmissionDecision] | None = None
) -> Any:
    """Mirror the real front-end turn body: only PROCESS owns a run."""

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        if decisions is not None:
            decisions.append(ctx.decision)
        if ctx.decision is not AdmissionDecision.PROCESS:
            return None
        await session.submit_user(label)
        return HostTurnResult(command_result=label)

    return on_turn


def _no_stale_a_after_b(session: Any, a_terminals: set[str]) -> list[str]:
    statuses = _statuses(session)
    last_running = max(i for i, status in enumerate(statuses) if status == "running")
    trailing = [
        status
        for i, status in enumerate(statuses)
        if i > last_running and status in a_terminals
    ]
    assert trailing == [], f"stale A events landed after B's RUNNING: {statuses}"
    assert "idle" not in statuses, statuses
    assert statuses.count("completed") == 1, statuses
    assert statuses[-1] == "completed", statuses
    return statuses


@pytest.mark.asyncio
async def test_cancel_then_resubmit_same_sid_is_owned_by_the_new_run(
    tmp_path: Path,
) -> None:
    host, _, store = _host(tmp_path, max_active_runs=2)
    session = host.open_session("s1")
    sid = session.record.meta.id
    entered, teardown, gate = asyncio.Event(), asyncio.Event(), asyncio.Event()

    try:
        sub_a = await host.submit(
            sid, "A", on_turn=_blocked_turn(entered, teardown, gate)
        )
        await entered.wait()
        assert _statuses(session) == ["running"]

        cancel_task = asyncio.create_task(host.cancel(sid))
        await teardown.wait()
        submit_b = asyncio.create_task(
            host.submit(sid, "B", on_turn=_frontend(session, "B"))
        )
        await _pump()
        gate.set()

        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(sub_a.wait(), timeout=5.0)
        await asyncio.wait_for(cancel_task, timeout=5.0)
        sub_b = await asyncio.wait_for(submit_b, timeout=5.0)
        await asyncio.wait_for(sub_b.wait(), timeout=5.0)
    finally:
        gate.set()

    statuses = _no_stale_a_after_b(session, {"cancelled", "paused"})
    assert statuses.count("running") <= 2, statuses
    assert host.snapshot(sid).status is HostRunStatus.COMPLETED
    assert not sub_b.task.cancelled()
    assert session.submitted == ["B"]

    persisted = [
        entry.payload["data"]["status"]
        for entry in store.load(sid).tape.entries
        if getattr(entry, "kind_value", "") == "event"
        and entry.payload.get("type") == "host.run_state"
    ]
    assert persisted == statuses, "disk tape order diverges from in-memory order"


@pytest.mark.asyncio
async def test_pause_then_resubmit_same_sid_is_owned_by_the_new_run(
    tmp_path: Path,
) -> None:
    host, _, _ = _host(tmp_path, max_active_runs=2)
    session = host.open_session("s1")
    sid = session.record.meta.id
    entered, teardown, gate = asyncio.Event(), asyncio.Event(), asyncio.Event()

    try:
        sub_a = await host.submit(
            sid, "A", on_turn=_blocked_turn(entered, teardown, gate)
        )
        await entered.wait()

        pause_task = asyncio.create_task(host.pause(sid))
        await teardown.wait()
        submit_b = asyncio.create_task(
            host.submit(sid, "B", on_turn=_frontend(session, "B"))
        )
        await _pump()
        gate.set()

        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(sub_a.wait(), timeout=5.0)
        await asyncio.wait_for(pause_task, timeout=5.0)
        sub_b = await asyncio.wait_for(submit_b, timeout=5.0)
        await asyncio.wait_for(sub_b.wait(), timeout=5.0)
    finally:
        gate.set()

    _no_stale_a_after_b(session, {"paused", "cancelled"})
    assert host.snapshot(sid).status is HostRunStatus.COMPLETED
    assert not sub_b.task.cancelled(), "stale pause intent killed the new run"
    assert session.submitted == ["B"]


@pytest.mark.asyncio
async def test_timeout_then_resubmit_same_sid_is_owned_by_the_new_run(
    tmp_path: Path,
) -> None:
    host, _, _ = _host(tmp_path, max_active_runs=2, turn_timeout_seconds=0.05)
    session = host.open_session("s1")
    sid = session.record.meta.id
    entered, teardown, gate = asyncio.Event(), asyncio.Event(), asyncio.Event()

    try:
        sub_a = await host.submit(
            sid, "A", on_turn=_blocked_turn(entered, teardown, gate)
        )
        await entered.wait()
        await asyncio.wait_for(teardown.wait(), timeout=5.0)

        submit_b = asyncio.create_task(
            host.submit(sid, "B", on_turn=_frontend(session, "B"))
        )
        await _pump()
        gate.set()

        await asyncio.wait_for(sub_a.wait(), timeout=5.0)
        sub_b = await asyncio.wait_for(submit_b, timeout=5.0)
        await asyncio.wait_for(sub_b.wait(), timeout=5.0)
    finally:
        gate.set()

    statuses = _no_stale_a_after_b(session, {"paused", "cancelled"})
    assert statuses[0] == "running"
    snap = host.snapshot(sid)
    assert snap.status is HostRunStatus.COMPLETED
    assert snap.reason != "timeout"
    assert not sub_b.task.cancelled()
    assert session.submitted == ["B"]


@pytest.mark.asyncio
async def test_cancelled_queued_run_never_executes_and_leaks_no_capacity_slot(
    tmp_path: Path,
) -> None:
    host, _, _ = _host(tmp_path, max_active_runs=1)
    sid_a = host.open_session("a").record.meta.id
    session_b = host.open_session("b")
    sid_b = session_b.record.meta.id
    sid_c = host.open_session("c").record.meta.id
    a_started, a_release = asyncio.Event(), asyncio.Event()
    ran_b: list[str] = []
    ran_c: list[str] = []

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        a_started.set()
        await a_release.wait()
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        ran_b.append("b")
        await session_b.submit_user("B")
        return HostTurnResult()

    async def on_c(ctx: HostTurnContext) -> HostTurnResult | None:
        ran_c.append("c")
        return HostTurnResult()

    sub_a = await host.submit(sid_a, "A", on_turn=on_a)
    await a_started.wait()
    sub_b = await host.submit(sid_b, "B", on_turn=on_b)
    await _pump()
    queued = host.snapshot(sid_b)
    assert queued.status is HostRunStatus.PAUSED
    assert queued.reason == "capacity_queue"

    await host.cancel(sid_b)
    await _pump()

    a_release.set()
    await asyncio.wait_for(sub_a.wait(), timeout=5.0)
    sub_c = await host.submit(sid_c, "C", on_turn=on_c)
    await asyncio.wait_for(sub_c.wait(), timeout=5.0)

    assert ran_b == []
    assert sub_b.task.done() and sub_b.task.cancelled()
    assert "running" not in _statuses(session_b)
    assert "completed" not in _statuses(session_b)
    assert host.snapshot(sid_b).status is not HostRunStatus.RUNNING
    assert ran_c == ["c"]
    assert _statuses(host.open_session("c")) == ["running", "completed"]


@pytest.mark.asyncio
async def test_paused_queued_run_never_executes_after_slot_release(
    tmp_path: Path,
) -> None:
    host, _, _ = _host(tmp_path, max_active_runs=1)
    sid_a = host.open_session("a").record.meta.id
    session_b = host.open_session("b")
    sid_b = session_b.record.meta.id
    sid_c = host.open_session("c").record.meta.id
    a_started, a_release = asyncio.Event(), asyncio.Event()
    ran_b: list[str] = []
    ran_c: list[str] = []

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        a_started.set()
        await a_release.wait()
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        ran_b.append("b")
        return HostTurnResult()

    async def on_c(ctx: HostTurnContext) -> HostTurnResult | None:
        ran_c.append("c")
        return HostTurnResult()

    sub_a = await host.submit(sid_a, "A", on_turn=on_a)
    await a_started.wait()
    await host.submit(sid_b, "B", on_turn=on_b)
    await _pump()
    assert host.snapshot(sid_b).reason == "capacity_queue"

    await host.pause(sid_b)
    await _pump()

    a_release.set()
    await asyncio.wait_for(sub_a.wait(), timeout=5.0)
    sub_c = await host.submit(sid_c, "C", on_turn=on_c)
    await asyncio.wait_for(sub_c.wait(), timeout=5.0)

    assert ran_b == [], "pause of a queued run did not stop it from starting"
    assert ran_c == ["c"]
    assert "running" not in _statuses(session_b)
    assert host.snapshot(sid_b).status is not HostRunStatus.RUNNING
    assert _statuses(host.open_session("a")) == ["running", "completed"]


@pytest.mark.asyncio
async def test_busy_submit_acknowledges_without_new_generation(tmp_path: Path) -> None:
    host, _, _ = _host(tmp_path)
    session = host.open_session("s1")
    sid = session.record.meta.id
    started, release = asyncio.Event(), asyncio.Event()
    decisions: list[AdmissionDecision] = []

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        decisions.append(ctx.decision)
        started.set()
        await release.wait()
        return HostTurnResult()

    sub_a = await host.submit(sid, "A", on_turn=on_a)
    await started.wait()
    events_before = len(_run_states(session))

    sub_busy = await host.submit(sid, "B", on_turn=_frontend(session, "B", decisions))
    await _pump()
    assert await sub_busy.wait() is None

    release.set()
    await asyncio.wait_for(sub_a.wait(), timeout=5.0)

    assert decisions == [AdmissionDecision.PROCESS, AdmissionDecision.FOLLOW_UP]
    assert list(session.follow_up_queue) == ["B"]
    assert _statuses(session) == ["running", "completed"]
    assert len(_run_states(session)) == events_before + 1
    assert host.snapshot(sid).status is HostRunStatus.COMPLETED


@pytest.mark.asyncio
async def test_late_submit_in_teardown_window_is_not_lost_and_not_killed(
    tmp_path: Path,
) -> None:
    host, _, _ = _host(tmp_path, max_active_runs=2)
    session = host.open_session("s1")
    sid = session.record.meta.id
    entered, teardown, gate = asyncio.Event(), asyncio.Event(), asyncio.Event()

    try:
        sub_a = await host.submit(
            sid, "A", on_turn=_blocked_turn(entered, teardown, gate)
        )
        await entered.wait()

        cancel_task = asyncio.create_task(host.cancel(sid))
        await teardown.wait()
        submit_b = asyncio.create_task(
            host.submit(sid, "late", on_turn=_frontend(session, "late"))
        )
        await _pump(2)
        gate.set()

        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(sub_a.wait(), timeout=5.0)
        await asyncio.wait_for(cancel_task, timeout=5.0)
        sub_b = await asyncio.wait_for(submit_b, timeout=5.0)
        await asyncio.wait_for(sub_b.wait(), timeout=5.0)
    finally:
        gate.set()

    assert "late" in session.submitted or "late" in session.follow_up_queue, (
        "submission during teardown was silently dropped"
    )
    assert session.submitted.count("late") <= 1
    assert not sub_b.task.cancelled(), "old generation cleanup killed the new run"
    statuses = _no_stale_a_after_b(session, {"cancelled", "paused"})
    assert statuses.count("cancelled") <= 1, statuses


@pytest.mark.asyncio
async def test_pin_session_is_owner_idempotent_and_unpin_absent_owner_is_noop(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    host, calls, _ = _host(tmp_path, clock=lambda: now[0], idle_evict_seconds=60.0)
    session = host.open_session("s1")
    sid = session.record.meta.id
    other = host.open_session("other")
    sid_other = other.record.meta.id

    async def sweep() -> None:
        sub = await host.submit(sid_other, "nudge", on_turn=_frontend(other, "nudge"))
        await sub.wait()

    host.pin_session(sid, "tui")
    host.pin_session(sid, "tui")
    host.unpin_session(sid, "ghost")
    now[0] += timedelta(seconds=120)
    await sweep()
    assert sid in {meta.id for meta in host.list_sessions()}
    assert calls.count("s1") == 1

    host.unpin_session(sid, "tui")
    now[0] += timedelta(seconds=120)
    await sweep()
    assert sid not in {meta.id for meta in host.list_sessions()}

    sub = await host.submit(sid, "back", on_turn=_frontend(session, "back"))
    await sub.wait()
    assert calls.count("s1") == 2


@pytest.mark.asyncio
async def test_multi_owner_pin_survives_partial_unpin_until_last_owner(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    host, calls, _ = _host(tmp_path, clock=lambda: now[0], idle_evict_seconds=60.0)
    session = host.open_session("s1")
    sid = session.record.meta.id
    other = host.open_session("other")
    sid_other = other.record.meta.id

    async def sweep() -> None:
        sub = await host.submit(sid_other, "nudge", on_turn=_frontend(other, "nudge"))
        await sub.wait()

    host.pin_session(sid, "tui")
    host.pin_session(sid, "swarm")
    host.unpin_session(sid, "tui")
    host.unpin_session(sid, "tui")
    now[0] += timedelta(seconds=120)
    await sweep()
    assert sid in {meta.id for meta in host.list_sessions()}
    assert calls.count("s1") == 1

    host.unpin_session(sid, "nonexistent")
    now[0] += timedelta(seconds=120)
    await sweep()
    assert sid in {meta.id for meta in host.list_sessions()}
    assert calls.count("s1") == 1

    host.unpin_session(sid, "swarm")
    now[0] += timedelta(seconds=120)
    await sweep()
    assert sid not in {meta.id for meta in host.list_sessions()}

    sub = await host.submit(sid, "back", on_turn=_frontend(session, "back"))
    await sub.wait()
    assert calls.count("s1") == 2


@pytest.mark.asyncio
async def test_sweep_spares_capacity_queued_run_then_it_still_runs(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    host, calls, _ = _host(
        tmp_path,
        clock=lambda: now[0],
        idle_evict_seconds=60.0,
        max_active_runs=1,
    )
    sid_a = host.open_session("a").record.meta.id
    session_a = host.open_session("a")
    session_b = host.open_session("b")
    sid_b = session_b.record.meta.id
    session_c = host.open_session("c")
    sid_c = session_c.record.meta.id
    a_started, a_release = asyncio.Event(), asyncio.Event()
    ran_b: list[str] = []

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        a_started.set()
        await a_release.wait()
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        ran_b.append("b")
        await session_b.submit_user("B")
        return HostTurnResult()

    sub_a = await host.submit(sid_a, "A", on_turn=on_a)
    await a_started.wait()
    await host.submit(sid_b, "B", on_turn=on_b)
    await _pump()
    assert host.snapshot(sid_b).reason == "capacity_queue"

    now[0] += timedelta(seconds=600)
    sub_c = await host.submit(sid_c, "C", on_turn=_frontend(session_c, "C"))
    await _pump()
    assert sid_b in {meta.id for meta in host.list_sessions()}
    assert calls.count("b") == 1

    a_release.set()
    await asyncio.wait_for(sub_a.wait(), timeout=5.0)
    await asyncio.wait_for(sub_c.wait(), timeout=5.0)
    assert ran_b == ["b"]
    assert _statuses(session_a) == ["running", "completed"]


@pytest.mark.asyncio
async def test_sweep_spares_session_in_control_teardown(tmp_path: Path) -> None:
    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    host, calls, _ = _host(
        tmp_path,
        clock=lambda: now[0],
        idle_evict_seconds=60.0,
        max_active_runs=2,
    )
    session = host.open_session("s1")
    sid = session.record.meta.id
    other = host.open_session("other")
    sid_other = other.record.meta.id
    entered, teardown, gate = asyncio.Event(), asyncio.Event(), asyncio.Event()

    try:
        await host.submit(sid, "A", on_turn=_blocked_turn(entered, teardown, gate))
        await entered.wait()
        cancel_task = asyncio.create_task(host.cancel(sid))
        await teardown.wait()

        now[0] += timedelta(seconds=600)
        sub = await host.submit(sid_other, "nudge", on_turn=_frontend(other, "nudge"))
        await sub.wait()

        assert sid in {meta.id for meta in host.list_sessions()}
        assert calls.count("s1") == 1

        gate.set()
        await asyncio.wait_for(cancel_task, timeout=5.0)
    finally:
        gate.set()


@pytest.mark.asyncio
async def test_evict_reopen_run_never_reuses_generation_or_pollutes_new_run(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    host, calls, _ = _host(
        tmp_path,
        clock=lambda: now[0],
        idle_evict_seconds=60.0,
        max_active_runs=2,
    )
    session = host.open_session("s1")
    sid = session.record.meta.id
    other = host.open_session("other")
    sid_other = other.record.meta.id

    sub = await host.submit(sid, "A", on_turn=_frontend(session, "A"))
    await sub.wait()
    assert _statuses(session) == ["running", "completed"]

    now[0] += timedelta(seconds=600)
    sub = await host.submit(sid_other, "nudge", on_turn=_frontend(other, "nudge"))
    await sub.wait()
    assert sid not in {meta.id for meta in host.list_sessions()}

    reopened = host.open_session(sid)
    started, release = asyncio.Event(), asyncio.Event()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        started.set()
        await release.wait()
        await reopened.submit_user("B")
        return HostTurnResult()

    sub_b = await host.submit(sid, "B", on_turn=on_b)
    await asyncio.wait_for(started.wait(), timeout=5.0)
    release.set()
    await asyncio.wait_for(sub_b.wait(), timeout=5.0)

    assert calls.count("s1") == 2
    statuses = _statuses(reopened)
    assert statuses == ["running", "completed", "running", "completed"], statuses
    assert host.snapshot(sid).status is HostRunStatus.COMPLETED
    assert _statuses(host.open_session(sid)) == statuses


@pytest.mark.asyncio
async def test_unknown_session_lookups_raise_no_keyerror_and_fabricate_nothing(
    tmp_path: Path,
) -> None:
    host, _, store = _host(tmp_path)
    ghost = "never-opened"

    snap = host.snapshot(ghost)
    assert snap.status is HostRunStatus.IDLE
    assert host.get_session(ghost) is None

    await host.cancel(ghost)
    await host.pause(ghost)
    host.pin_session(ghost, "swarm")
    host.unpin_session(ghost, "swarm")

    assert host.get_session(ghost) is None
    assert ghost not in {meta.id for meta in host.list_sessions()}
    assert not (store.sessions_dir / f"{ghost}.jsonl").exists()
    assert host.snapshot(ghost).status is HostRunStatus.IDLE


@pytest.mark.asyncio
async def test_goal_continuation_with_invalidated_generation_aborts_without_fabrication(
    tmp_path: Path,
) -> None:
    host, _, _ = _host(tmp_path, max_active_runs=2, session_cls=_GoalSession)
    session = host.open_session("s1")
    assert isinstance(session, _GoalSession)
    sid = session.record.meta.id
    turns: list[int] = []

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        turns.append(1)
        return HostTurnResult(loop_result=SimpleNamespace(status=LoopStatus.MAX_STEPS))

    try:
        sub = await host.submit(sid, "A", on_turn=on_turn)
        await asyncio.wait_for(session.continuation_started.wait(), timeout=5.0)

        cancel_task = asyncio.create_task(host.cancel(sid))
        await asyncio.wait_for(session.continuation_teardown.wait(), timeout=5.0)
        session.continuation_gate.set()

        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(sub.wait(), timeout=5.0)
        await asyncio.wait_for(cancel_task, timeout=5.0)
    finally:
        session.continuation_gate.set()

    statuses = _statuses(session)
    assert len(session.submitted) == 2, session.submitted
    assert len(turns) == 1, "a stale generation started another turn body"
    assert "completed" not in statuses, statuses
    assert "idle" not in statuses, statuses
    assert statuses[-1] == "cancelled", statuses
    assert host.snapshot(sid).status is HostRunStatus.CANCELLED
    await _pump(3)
    assert len(session.submitted) == 2


def test_stale_or_missing_run_state_projects_without_fabricating_terminal() -> None:
    empty = project_run_state([], session_id="s")
    assert empty.snapshot.status is HostRunStatus.IDLE
    assert empty.correction is None

    stale = [{"type": "host.run_state", "data": {"status": "running", "cycle": 1}}]
    recovery = project_run_state(stale, session_id="s")
    assert recovery.snapshot.status is HostRunStatus.PAUSED
    assert recovery.snapshot.reason == "interrupted"
    assert recovery.correction is not None

    corrected = project_run_state(
        [stale[0], {"type": "host.run_state", "data": recovery.correction["data"]}],
        session_id="s",
    )
    assert corrected.snapshot.status is HostRunStatus.PAUSED
    assert corrected.correction is None


@pytest.mark.asyncio
async def test_stop_drains_queued_and_active_runs_then_rejects_new_submit(
    tmp_path: Path,
) -> None:
    host, _, _ = _host(tmp_path, max_active_runs=1, shutdown_grace_seconds=0.05)
    sid_a = host.open_session("a").record.meta.id
    session_b = host.open_session("b")
    sid_b = session_b.record.meta.id
    session_c = host.open_session("c")
    sid_c = session_c.record.meta.id
    a_started = asyncio.Event()
    ran_b: list[str] = []
    ran_c: list[str] = []
    ran_late: list[str] = []

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        a_started.set()
        await asyncio.Event().wait()
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        ran_b.append("b")
        return HostTurnResult()

    async def on_c(ctx: HostTurnContext) -> HostTurnResult | None:
        ran_c.append("c")
        return HostTurnResult()

    async def on_late(ctx: HostTurnContext) -> HostTurnResult | None:
        ran_late.append("late")
        return HostTurnResult()

    sub_a = await host.submit(sid_a, "A", on_turn=on_a)
    await a_started.wait()
    sub_b = await host.submit(sid_b, "B", on_turn=on_b)
    sub_c = await host.submit(sid_c, "C", on_turn=on_c)
    await _pump()

    stop_task = asyncio.create_task(host.stop())
    await _pump()
    with pytest.raises(HostStoppingError):
        await host.submit(sid_a, "late", on_turn=on_late)
    await asyncio.wait_for(stop_task, timeout=5.0)

    assert all(sub.task.done() for sub in (sub_a, sub_b, sub_c))
    assert all(sub.task.cancelled() for sub in (sub_a, sub_b, sub_c))
    assert ran_b == [] and ran_c == [] and ran_late == []
    await _pump(3)
    assert ran_b == [] and ran_c == [] and ran_late == []

    with pytest.raises(HostStoppingError):
        await host.submit(sid_a, "after", on_turn=on_late)
    assert ran_late == []
