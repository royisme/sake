"""AgentHost: process-local session/TurnManager registry + turn admission.

Phase C-H1. The host is application-neutral: it owns a registry of
``AgentSession``/``TurnManager`` instances and drives turn admission through the
existing harness ``TurnManager``. It never sees an ``Envelope`` or a frontend.
See ``docs/design/agent-host.md`` and
``docs/tasks/roadmap/phase-c-h1-shared-agent-host.md``.

The fake session here mirrors the duck-typed surface in ``test_turn_manager.py``:
the host only touches ``record.meta.id``, ``session.stream_sinks``, and the
steer/follow-up queues — enough to compose ``TurnManager`` without the full
coder wiring.
"""

import asyncio
from collections import deque
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest

from sake.agent.harness import AdmissionDecision
from sake.agent.loop import LoopStatus
from sake.host import (
    AgentHost,
    HostConfig,
    HostRunStatus,
    HostTurnContext,
    HostTurnResult,
)
from sake.host.types import Source
from sake.session import FileTapeStore


class _FakeSession:
    """Minimal duck-typed AgentSession surface the host actually touches."""

    _next_id = 0

    def __init__(self, workspace: Path, *, session_id: str | None = None) -> None:
        cls = type(self)
        cls._next_id += 1
        sid = session_id or f"s{cls._next_id}"
        # ``tape`` records appended events (H3: host.run_state persistence) as
        # raw ``{"type", "data"}`` dicts so control/recovery tests can inspect
        # what the host persisted without a real FileTape.
        self.session = SimpleNamespace(
            stream_sinks=[],
            tape=SimpleNamespace(
                append_event=self._record_event,
                events=[],
            ),
        )
        # ``list_sessions`` sorts by ``meta.updated``; mirror SessionMeta.
        self.record = SimpleNamespace(meta=SimpleNamespace(id=sid, updated=sid))
        self.steering_queue: deque[str] = deque()
        self.follow_up_queue: deque[str] = deque()
        self.submitted: list[str] = []
        self.workspace = workspace

    def _record_event(self, event_type: str, data: dict) -> None:
        self.session.tape.events.append({"type": event_type, "data": data})

    def steer(self, text: str) -> None:
        self.steering_queue.append(text)

    def follow_up(self, text: str) -> None:
        self.follow_up_queue.append(text)

    async def submit_user(self, text: str) -> None:
        self.submitted.append(text)


def _factory(store: FileTapeStore, calls: list[str]):
    """A fake factory that behaves like the real one against the store.

    It records the ``session_id`` kwarg of each call and mirrors
    ``build_app_runtime``: succeeds for ``None`` (new) or an existing JSONL,
    raises ``FileNotFoundError`` for an unknown id — so the host's
    create-then-load path is exercised faithfully.
    """

    def factory(workspace: Path, **kwargs: object) -> _FakeSession:
        sid = kwargs.get("session_id")
        calls.append(sid or "")
        if sid is not None and not (store.sessions_dir / f"{sid}.jsonl").exists():
            msg = f"Unknown session: {sid}"
            raise FileNotFoundError(msg)
        return _FakeSession(workspace, session_id=sid)

    return factory


# --- RED 1: session registry ------------------------------------------------


def test_open_same_id_twice_uses_one_session(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, session_id="known-1")  # seed so the id loads
    calls: list[str] = []
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, calls),
        config=HostConfig(),
    )

    first = host.open_session("known-1")
    second = host.open_session("known-1")

    assert first is second  # cached: one instance
    assert calls == ["known-1"]  # factory called once


def test_open_two_ids_returns_distinct_sessions_and_managers(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, session_id="a")
    store.create(cwd=tmp_path, session_id="b")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(),
    )

    a = host.open_session("a")
    b = host.open_session("b")

    assert a is not b
    assert a.record.meta.id != b.record.meta.id
    # One TurnManager per session, retained by the host.
    assert host._manager_for("a") is not host._manager_for("b")
    assert host._manager_for("a") is host._manager_for("a")  # stable


def test_open_none_creates_new_session(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    calls: list[str] = []
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, calls),
        config=HostConfig(),
    )

    created = host.open_session(None)
    assert created is not None
    assert calls == [""]  # no session_id passed on create
    # Reopening by the generated id returns the same instance.
    again = host.open_session(created.record.meta.id)
    assert again is created


def test_load_existing_session_preserves_tape_entries(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, session_id="seed")
    record.tape.append("user", {"content": "hello"})
    record.tape.append("assistant", {"content": "hi"})

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(),
    )
    loaded = host.open_session("seed")

    assert loaded.record.meta.id == "seed"
    # The fake factory doesn't replay the tape; but the host must NOT have wiped
    # it. The on-disk file still carries both entries.
    reloaded = store.load("seed")
    assert len(reloaded.tape.entries) == 2


def test_open_unknown_explicit_id_creates_then_loads(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    calls: list[str] = []
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, calls),
        config=HostConfig(),
    )

    # An id that has no JSONL yet: the host must create the tape then build.
    session = host.open_session("never-seen")
    assert session.record.meta.id == "never-seen"
    assert (tmp_path / "sessions" / "never-seen.jsonl").exists()


def test_list_sessions_reflects_loaded_sessions(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, session_id="a")
    store.create(cwd=tmp_path, session_id="b")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(),
    )
    a = host.open_session("a")
    b = host.open_session("b")
    ids = {m.id for m in host.list_sessions()}
    assert {a.record.meta.id, b.record.meta.id} <= ids


# --- RED 2: turn admission --------------------------------------------------


def _host(tmp_path: Path) -> AgentHost:
    store = FileTapeStore(tmp_path / "sessions")
    return AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(),
    )


def _ctx_recorder(decisions: list[AdmissionDecision]):
    """Build an on_turn that records the decision and returns a HostTurnResult."""

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        decisions.append(ctx.decision)
        return HostTurnResult(command_result=f"ran:{ctx.decision.value}")

    return on_turn


@pytest.mark.asyncio
async def test_submit_first_turn_processes(tmp_path: Path) -> None:
    host = _host(tmp_path)
    sid = host.open_session("s1").record.meta.id
    decisions: list[AdmissionDecision] = []

    submission = await host.submit(sid, "hi", on_turn=_ctx_recorder(decisions))
    # Non-blocking: submit returned a handle before the turn ran. wait() runs it.
    result = await submission.wait()

    assert decisions == [AdmissionDecision.PROCESS]
    assert result is not None
    assert result.command_result == "ran:process"
    # After the turn finishes the durable state is terminal COMPLETED (H3).
    assert host.snapshot(sid).status is HostRunStatus.COMPLETED


@pytest.mark.asyncio
async def test_submit_busy_same_session_is_follow_up(tmp_path: Path) -> None:
    host = _host(tmp_path)
    session = host.open_session("s1")
    sid = session.record.meta.id
    started, release = asyncio.Event(), asyncio.Event()
    decisions: list[AdmissionDecision] = []

    async def first(ctx: HostTurnContext) -> HostTurnResult | None:
        decisions.append(ctx.decision)
        started.set()
        await release.wait()
        return HostTurnResult(command_result="first")

    async def second(ctx: HostTurnContext) -> HostTurnResult | None:
        decisions.append(ctx.decision)
        return None  # busy turns only acknowledge

    sub1 = await host.submit(sid, "a", on_turn=first)
    await started.wait()
    # While the PROCESS turn runs, the host reports RUNNING for this session.
    assert host.snapshot(sid).status is HostRunStatus.RUNNING
    sub2 = await host.submit(sid, "b", on_turn=second)
    release.set()
    await sub1.wait()

    assert decisions == [AdmissionDecision.PROCESS, AdmissionDecision.FOLLOW_UP]
    assert list(session.follow_up_queue) == ["b"]  # routed, no second loop
    # The busy submission's wait() resolves to None once the inflight turn
    # admits it as FOLLOW_UP (no processing turn to await).
    assert await sub2.wait() is None
    # The PROCESS turn completed; durable state is terminal COMPLETED (H3).
    assert host.snapshot(sid).status is HostRunStatus.COMPLETED


@pytest.mark.asyncio
async def test_submit_cancel_running_turn(tmp_path: Path) -> None:
    host = _host(tmp_path)
    sid = host.open_session("s1").record.meta.id
    started, release = asyncio.Event(), asyncio.Event()

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        started.set()
        await release.wait()
        return HostTurnResult()

    await host.submit(sid, "hi", on_turn=on_turn)
    await started.wait()
    assert host.snapshot(sid).status is HostRunStatus.RUNNING
    # host.cancel cancels the running task and awaits its teardown.
    await host.cancel(sid)
    # After cancel the task is torn down and the durable state is terminal
    # CANCELLED (H3); no RUNNING overlay remains.
    assert host.snapshot(sid).status is HostRunStatus.CANCELLED
    release.set()  # the turn body never resumes past cancel


@pytest.mark.asyncio
async def test_cancel_cancels_queued_submission(tmp_path: Path) -> None:
    """``cancel`` also stops a submission queued behind the running turn.

    The second submit's task is not the tracked PROCESS task (``_tasks``), so
    it used to run after the cancel and process the user's text anyway. The
    host's per-session all-tasks registry must cancel it too.
    """
    host = _host(tmp_path)
    sid = host.open_session("s1").record.meta.id
    started, release = asyncio.Event(), asyncio.Event()
    decisions: list[AdmissionDecision] = []

    async def first(ctx: HostTurnContext) -> HostTurnResult | None:
        decisions.append(ctx.decision)
        started.set()
        await release.wait()
        return HostTurnResult()

    async def queued(ctx: HostTurnContext) -> HostTurnResult | None:
        decisions.append(ctx.decision)
        return HostTurnResult()

    sub1 = await host.submit(sid, "a", on_turn=first)
    await started.wait()
    # Created but not yet started: it would queue behind the running turn.
    sub2 = await host.submit(sid, "b", on_turn=queued)

    await host.cancel(sid)

    assert sub1.task.cancelled()
    assert sub2.task.cancelled()
    with pytest.raises(asyncio.CancelledError):
        await sub2.wait()
    # The queued submission never ran, so it added no decision/follow-up.
    assert decisions == [AdmissionDecision.PROCESS]
    assert list(host.open_session(sid).follow_up_queue) == []
    assert host.snapshot(sid).status is HostRunStatus.CANCELLED
    release.set()


@pytest.mark.asyncio
async def test_submit_different_sessions_run_concurrently(tmp_path: Path) -> None:
    host = _host(tmp_path)
    sid_a = host.open_session("a").record.meta.id
    sid_b = host.open_session("b").record.meta.id
    a_progress, b_progress = asyncio.Event(), asyncio.Event()
    both_running = asyncio.Event()
    decisions: list[AdmissionDecision] = []

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        decisions.append(ctx.decision)
        a_progress.set()
        await both_running.wait()
        return HostTurnResult(command_result="a")

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        decisions.append(ctx.decision)
        b_progress.set()
        await asyncio.sleep(0)  # yield
        return HostTurnResult(command_result="b")

    sub_a = await host.submit(sid_a, "x", on_turn=on_a)
    await a_progress.wait()
    sub_b = await host.submit(sid_b, "y", on_turn=on_b)
    await b_progress.wait()  # B started while A still running => concurrency
    both_running.set()
    await sub_a.wait()
    await sub_b.wait()

    assert decisions == [AdmissionDecision.PROCESS, AdmissionDecision.PROCESS]


@pytest.mark.asyncio
async def test_stream_sink_detached_on_success(tmp_path: Path) -> None:
    host = _host(tmp_path)
    sid = host.open_session("s1").record.meta.id
    session = host._manager_for(sid).session
    sink = object()
    seen: list[list[object]] = []

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        seen.append(list(session.session.stream_sinks))
        return HostTurnResult()

    submission = await host.submit(sid, "hi", on_turn=on_turn, stream_sink=sink)
    await submission.wait()  # the turn runs inside the host task

    assert seen == [[sink]]
    assert session.session.stream_sinks == []


@pytest.mark.asyncio
async def test_stream_sink_detached_on_failure(tmp_path: Path) -> None:
    host = _host(tmp_path)
    sid = host.open_session("s1").record.meta.id
    session = host._manager_for(sid).session
    sink = object()

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        raise RuntimeError("boom")

    submission = await host.submit(sid, "hi", on_turn=on_turn, stream_sink=sink)
    # The error surfaces when awaiting the task, not at submit time.
    with pytest.raises(RuntimeError):
        await submission.wait()

    # Detached in finally even when the body raised.
    assert session.session.stream_sinks == []


def test_snapshot_reports_idle_status(tmp_path: Path) -> None:
    host = _host(tmp_path)
    sid = host.open_session("s1").record.meta.id
    snap = host.snapshot(sid)
    assert snap.status is HostRunStatus.IDLE
    assert snap.session_id == sid
    sid = host.open_session("s1").record.meta.id
    snap = host.snapshot(sid)
    assert snap.status is HostRunStatus.IDLE
    assert snap.session_id == sid


# --- RED 3 (C-H3): host controls persist host.run_state + recover on load ---
#
# GREEN 3 (not yet implemented) wires AgentHost to append a host.run_state event
# on each transition (submit→RUNNING→COMPLETED, pause→PAUSED, cancel→CANCELLED)
# and to project that tape on open_session so a loaded session recovers a
# deterministic snapshot (RUNNING/WAITING from a prior process → PAUSED/
# interrupted, once). These tests pin the contract; they fail until GREEN 3.


def _run_states(session: _FakeSession) -> list[dict]:
    """The host.run_state events persisted on the session tape."""
    return [e for e in session.session.tape.events if e.get("type") == "host.run_state"]


@pytest.mark.asyncio
async def test_submit_persists_running_then_completed(tmp_path: Path) -> None:
    host = _host(tmp_path)
    session = host.open_session("s1")
    sid = session.record.meta.id

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        return HostTurnResult(command_result="done")

    await (await host.submit(sid, "hi", on_turn=on_turn)).wait()

    states = _run_states(session)
    statuses = [s["data"]["status"] for s in states]
    assert "running" in statuses
    assert statuses[-1] == "completed"


@pytest.mark.asyncio
async def test_pause_running_run_persists_paused(tmp_path: Path) -> None:
    host = _host(tmp_path)
    session = host.open_session("s1")
    sid = session.record.meta.id
    started, release = asyncio.Event(), asyncio.Event()

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        started.set()
        await release.wait()
        return HostTurnResult()

    await host.submit(sid, "hi", on_turn=on_turn)
    await started.wait()
    await host.pause(sid)
    release.set()

    states = _run_states(session)
    assert any(s["data"]["status"] == "paused" for s in states)
    assert host.snapshot(sid).status is HostRunStatus.PAUSED


@pytest.mark.asyncio
async def test_pause_when_idle_is_idempotent_noop(tmp_path: Path) -> None:
    host = _host(tmp_path)
    session = host.open_session("s1")
    sid = session.record.meta.id

    await host.pause(sid)  # idle → no-op, no event appended

    assert _run_states(session) == []
    assert host.snapshot(sid).status is HostRunStatus.IDLE


@pytest.mark.asyncio
async def test_cancel_persists_cancelled(tmp_path: Path) -> None:
    host = _host(tmp_path)
    session = host.open_session("s1")
    sid = session.record.meta.id
    started, release = asyncio.Event(), asyncio.Event()

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        started.set()
        await release.wait()
        return HostTurnResult()

    await host.submit(sid, "hi", on_turn=on_turn)
    await started.wait()
    await host.cancel(sid)
    release.set()

    states = _run_states(session)
    assert any(s["data"]["status"] == "cancelled" for s in states)
    # Cancel persists the terminal CANCELLED state (H3). The inflight task is
    # torn down; no RUNNING overlay remains.
    assert host.snapshot(sid).status is HostRunStatus.CANCELLED


def test_snapshot_recovers_running_as_paused_interrupted_on_load(
    tmp_path: Path,
) -> None:
    # Seed a tape whose latest host.run_state is RUNNING (a prior process died).
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, session_id="crashed")
    record = store.load("crashed")
    record.tape.append_event(
        "host.run_state",
        {"status": "running", "reason": "user_submission", "cycle": 1},
    )
    # A factory that replays the on-disk tape events into the fake session, so
    # the host's projection reads what a real build_app_runtime would load.
    replayed = store.load("crashed")

    def factory(workspace: Path, **kwargs: object) -> _FakeSession:
        sess = _factory(store, [])(workspace, **kwargs)
        for entry in replayed.tape.entries:
            if getattr(entry, "kind_value", "") == "event":
                sess.session.tape.events.append(
                    {
                        "type": entry.payload.get("type"),
                        "data": entry.payload.get("data"),
                    }
                )
        return sess

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=factory,
        config=HostConfig(),
    )
    host.open_session("crashed")
    snap = host.snapshot("crashed")

    assert snap.status is HostRunStatus.PAUSED
    assert snap.reason == "interrupted"


# --- C-R Slice 2: global active-run cap -----------------------------------


@pytest.mark.asyncio
async def test_global_cap_serializes_runs(tmp_path: Path) -> None:
    """With max_active_runs=1, a second session's turn must not start until the
    first releases. No wall-clock sleeps — gate the fakes on asyncio.Event and
    assert start ordering.
    """
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(max_active_runs=1),
    )
    sid_a = host.open_session("a").record.meta.id
    sid_b = host.open_session("b").record.meta.id

    a_started, a_release = asyncio.Event(), asyncio.Event()
    b_started = asyncio.Event()
    start_order: list[str] = []

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        a_started.set()
        start_order.append("a")
        await a_release.wait()
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        start_order.append("b")
        b_started.set()
        return HostTurnResult()

    sub_a = await host.submit(sid_a, "x", on_turn=on_a)
    await a_started.wait()  # A is running, holding the single capacity slot.
    sub_b = await host.submit(sid_b, "y", on_turn=on_b)
    # B must NOT have started while A holds the slot. Yield to let any pending
    # task get a chance (it should still be blocked on the semaphore).
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not b_started.is_set()
    assert start_order == ["a"]

    a_release.set()  # release A → frees the slot → B may start
    await b_started.wait()
    await sub_a.wait()
    await sub_b.wait()

    assert start_order == ["a", "b"]


@pytest.mark.asyncio
async def test_at_cap_reports_capacity_queue(tmp_path: Path) -> None:
    """A session blocked at global capacity projects PAUSED/capacity_queue, NOT
    RUNNING — even though a non-done host task exists for it. (``agent-host.md``
    §Submission And Queueing; C-R Slice 2.)
    """
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(max_active_runs=1),
    )
    sid_a = host.open_session("a").record.meta.id
    sid_b = host.open_session("b").record.meta.id

    a_started, a_release = asyncio.Event(), asyncio.Event()

    async def on_a(ctx: HostTurnContext) -> HostTurnResult | None:
        a_started.set()
        await a_release.wait()
        return HostTurnResult()

    async def on_b(ctx: HostTurnContext) -> HostTurnResult | None:
        return HostTurnResult()

    await host.submit(sid_a, "x", on_turn=on_a)
    await a_started.wait()  # A holds the single slot
    await host.submit(sid_b, "y", on_turn=on_b)  # B queues at capacity
    # Let the queued turn settle into the waiting state.
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    snap_b = host.snapshot(sid_b)
    assert snap_b.status is HostRunStatus.PAUSED
    assert snap_b.reason == "capacity_queue"

    a_release.set()
    # Give B time to drain. Its snapshot should no longer be capacity_queue.
    await asyncio.sleep(0.05)


class _GoalCyclingSession(_FakeSession):
    """A fake session with an active judge goal that chains two goal cycles.

    First ``submit_user`` → MAX_STEPS (CONTINUE_GOAL), second → COMPLETED. The
    active judge goal + max_cycles>1 in the projection makes ``continue_goal``
    chain; the cycle completes within a single PROCESS turn, proving the global
    semaphore is held across the whole continuation (one slot, not re-acquired).
    """

    def __init__(self, workspace: Path, *, session_id: str | None = None) -> None:
        super().__init__(workspace, session_id=session_id)
        self.goal = SimpleNamespace(status="active", gate_kind="judge")
        self._n = 0

    async def submit_user(self, text: str) -> SimpleNamespace:
        self.submitted.append(text)
        self._n += 1
        status = LoopStatus.MAX_STEPS if self._n == 1 else LoopStatus.COMPLETED
        return SimpleNamespace(status=status)


def _cycling_factory(store: FileTapeStore, calls: list[str]):
    def factory(workspace: Path, **kwargs: object) -> _GoalCyclingSession:
        sid = kwargs.get("session_id")
        calls.append(sid or "")
        if sid is not None and not (store.sessions_dir / f"{sid}.jsonl").exists():
            msg = f"Unknown session: {sid}"
            raise FileNotFoundError(msg)
        return _GoalCyclingSession(workspace, session_id=sid)

    return factory


@pytest.mark.asyncio
async def test_multi_cycle_goal_uses_one_capacity_slot(tmp_path: Path) -> None:
    """A multi-cycle goal continuation consumes ONE global slot, not one per cycle.

    Under max_active_runs=1 with TWO such cycling sessions, both must complete
    (A's 2-cycle chain runs entirely while holding the slot, then releases; B's
    chain then runs). If the semaphore were re-acquired per cycle, B would
    deadlock. This is the C-H4 multi-cycle + C-R Slice 2 interaction invariant.
    """
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, session_id="a")
    store.create(cwd=tmp_path, session_id="b")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_cycling_factory(store, []),
        config=HostConfig(max_active_runs=1, max_goal_cycles=6),
    )
    sid_a = host.open_session("a").record.meta.id
    sid_b = host.open_session("b").record.meta.id

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        # The actual loop result is produced by submit_user during cycling;
        # the initial turn_result just kicks the chain off with MAX_STEPS.
        return HostTurnResult(loop_result=SimpleNamespace(status=LoopStatus.MAX_STEPS))

    sub_a = await host.submit(sid_a, "x", on_turn=on_turn)
    sub_b = await host.submit(sid_b, "y", on_turn=on_turn)
    # Both must complete — no deadlock. The chains serialize on the slot.
    await asyncio.wait_for(sub_a.wait(), timeout=5.0)
    await asyncio.wait_for(sub_b.wait(), timeout=5.0)

    session_a = host._sessions[sid_a]
    session_b = host._sessions[sid_b]
    # Each session ran exactly 2 cycles (initial + 1 continuation) → 2
    # submit_user calls each (the first MAX_STEPS, the second COMPLETED).
    assert len(session_a.submitted) == 2
    assert len(session_b.submitted) == 2


# --- C-R Slice 4: idle eviction + rehydrate + per-turn timeout -------------


@pytest.mark.asyncio
async def test_turn_timeout_is_non_fatal(tmp_path: Path) -> None:
    """A turn exceeding turn_timeout_seconds ends PAUSED/timeout, not raised.

    No exception escapes to the caller; the session is usable (resumable) after.
    (C-R Slice 4; resolved open question (b): PAUSED/timeout, NOT FAILED, NOT a
    new TIMEOUT status.)
    """
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(turn_timeout_seconds=0.05),
    )
    session = host.open_session("s1")
    sid = session.record.meta.id

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        await asyncio.sleep(1.0)  # exceeds the 0.05s timeout
        return HostTurnResult()

    submission = await host.submit(sid, "hi", on_turn=on_turn)
    # No exception escapes — wait() resolves normally (the timeout is a
    # host-internal transition, not a propagated error).
    result = await submission.wait()
    assert result is not None
    # PAUSED/timeout: non-terminal, resumable.
    snap = host.snapshot(sid)
    assert snap.status is HostRunStatus.PAUSED
    assert snap.reason == "timeout"
    # Persisted to the tape so a reload recovers PAUSED/timeout.
    states = _run_states(session)
    assert any(
        s["data"]["status"] == "paused" and s["data"]["reason"] == "timeout"
        for s in states
    )


@pytest.mark.asyncio
async def test_host_timeout_propagates_cancel_from_real_loop(tmp_path: Path) -> None:
    from sake.agent.harness import AgentSession, TurnManager
    from sake.agent.loop import LoopConfig, RetryConfig
    from sake.agent.runtime.engine import RuntimeSession
    from sake.agent.runtime.types import RuntimeConfig
    from sake.host.turn import launch_turn
    from sake.host.types import Source
    from sake.provider.types import StreamEvent
    from sake.provider.types.provider_config import ProviderConfig

    class BlockingProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.config = ProviderConfig()

        async def create_chat_completion(
            self,
            messages: list[object],
            model: str | None = None,
            **kwargs: object,
        ) -> object:
            raise AssertionError("streaming was requested")

        async def stream_chat_completion(
            self,
            messages: list[object],
            model: str | None = None,
            **kwargs: object,
        ):
            self.calls += 1
            if False:
                yield StreamEvent(type="stream_start")
            await asyncio.Event().wait()

        def request_options(self, **kwargs: object) -> dict[str, object]:
            return {}

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = FileTapeStore(tmp_path / "sessions")
    provider = BlockingProvider()

    def factory(workspace: Path, **kwargs: object) -> AgentSession:
        sid = kwargs.get("session_id")
        record = (
            store.create(cwd=workspace, profile="fake", model="fake-model")
            if sid is None
            else store.load(str(sid))
        )
        runtime = RuntimeSession(
            RuntimeConfig(workspace=workspace),
            tape=record.tape,
        )
        return AgentSession(
            workspace=workspace,
            store=store,
            record=record,
            session=runtime,
            provider=provider,  # type: ignore[arg-type]
            model="fake-model",
            loop_config=LoopConfig(
                stream=True,
                provider_retry=RetryConfig(
                    max_attempts=1,
                    base_delay_seconds=0,
                    jitter_seconds=0,
                ),
            ),
        )

    host = AgentHost(
        workspace=workspace,
        store=store,
        session_factory=factory,
        # Long enough for a loaded CI runner to reach the provider first.
        config=HostConfig(turn_timeout_seconds=2),
    )
    session = host.open_session(None)
    sid = session.record.meta.id
    manager = TurnManager(session)

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        result = await session.submit_user("hi")
        return HostTurnResult(loop_result=result)

    submission = await launch_turn(
        host,
        session,
        manager,
        sid,
        "hi",
        on_turn,
        None,
        Source.USER,
    )
    await submission.wait()

    assert provider.calls == 1
    snap = host.snapshot(sid)
    assert snap.status is HostRunStatus.PAUSED
    assert snap.reason == "timeout"


@pytest.mark.asyncio
async def test_idle_session_evicted_and_rehydrated(tmp_path: Path) -> None:
    """An idle session past idle_evict_seconds is dropped; next submit rehydrates.

    Eviction is lazy (swept on submit), never touches a session with an active
    task, and tracks last-activity via an injected clock (NOT
    HostRunSnapshot.updated_at, which only advances on transitions). Rehydrate
    reloads persisted state with no duplicate provider call. (C-R Slice 4.)
    """
    import datetime as _dt

    now = [_dt.datetime(2026, 1, 1, tzinfo=_dt.UTC)]

    def clock() -> _dt.datetime:
        return now[0]

    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(idle_evict_seconds=60.0),
        clock=clock,
    )
    sid = host.open_session("s1").record.meta.id
    assert sid in host._sessions

    # Advance the clock past the idle threshold and submit on ANOTHER session,
    # which triggers the lazy sweep. s1 has no active task → evicted.
    now[0] = now[0].replace(minute=2)  # +120s, past 60s threshold
    other = host.open_session("other").record.meta.id

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        return HostTurnResult()

    sub = await host.submit(other, "x", on_turn=on_turn)
    await sub.wait()
    assert sid not in host._sessions  # evicted from the in-memory registry

    # Next submit for the same id transparently rehydrates (same id).
    sub2 = await host.submit(sid, "hi", on_turn=on_turn)
    result = await sub2.wait()
    assert result is not None
    assert sid in host._sessions  # rehydrated


@pytest.mark.asyncio
async def test_pause_during_goal_cycle_is_persisted_as_pause(tmp_path: Path) -> None:
    """``host.pause()`` during a multi-cycle goal run must persist PAUSED.

    A pause cancels the in-flight task, which the loop reports as CANCELLED; only
    the host's ``_pause_intent`` flag (set before ``task.cancel()`` and passed to
    ``continue_goal``) keeps the cycle runner from recording a user cancel.
    """
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, session_id="a")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_cycling_factory(store, []),
        config=HostConfig(max_goal_cycles=6),
    )
    sid = host.open_session("a").record.meta.id
    cycle_started = asyncio.Event()
    release = asyncio.Event()

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        cycle_started.set()
        await release.wait()
        return HostTurnResult(loop_result=SimpleNamespace(status=LoopStatus.MAX_STEPS))

    submission = await host.submit(sid, "x", on_turn=on_turn)
    await cycle_started.wait()
    assert not host._control.pause_requested(sid)
    await host.pause(sid)
    release.set()
    with suppress(TimeoutError, asyncio.CancelledError):
        await asyncio.wait_for(submission.wait(), timeout=5.0)

    assert host._control.pause_requested(sid)  # intent survives the cycle
    snap = host.snapshot(sid)
    assert snap.status is HostRunStatus.PAUSED
    assert snap.reason == "user_pause"


@pytest.mark.asyncio
async def test_completed_turn_task_is_untracked(tmp_path: Path) -> None:
    """A finished PROCESS turn must not stay in ``host._tasks``: the entry pins
    its result (HostTurnResult → LoopResult → message history) for the process
    lifetime, and a long-lived server accumulates one per session."""
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(),
    )
    session = host.open_session("a")
    session.goal = None  # no goal: continue_goal decides COMPLETE immediately
    sid = session.record.meta.id

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        return HostTurnResult(loop_result=SimpleNamespace(status=LoopStatus.COMPLETED))

    submission = await host.submit(sid, "x", on_turn=on_turn)
    await asyncio.wait_for(submission.wait(), timeout=5.0)
    # Let the done-callbacks run.
    await asyncio.sleep(0)

    assert sid not in host._tasks
    assert sid not in host._all_tasks
    # Snapshot still reports the durable terminal state.
    assert host.snapshot(sid).status is HostRunStatus.COMPLETED


class _CountingService:
    """HostService stub that counts start/stop calls."""

    def __init__(self, *, fail: bool = False) -> None:
        self.starts = 0
        self.stops = 0
        self._fail = fail

    async def start(self, host: object) -> None:
        self.starts += 1
        if self._fail:
            raise RuntimeError("service failed to start")

    async def stop(self) -> None:
        self.stops += 1


@pytest.mark.asyncio
async def test_start_twice_starts_each_service_once(tmp_path: Path) -> None:
    from sake.host.lifecycle import HostLifecycle

    host = _host(tmp_path)
    svc = _CountingService()
    host.services.append(svc)

    await host.start()
    await host.start()

    assert svc.starts == 1
    assert host.lifecycle_state is HostLifecycle.STARTED


@pytest.mark.asyncio
async def test_concurrent_start_starts_each_service_once(tmp_path: Path) -> None:
    host = _host(tmp_path)
    svc = _CountingService()
    host.services.append(svc)

    await asyncio.gather(host.start(), host.start(), host.start())

    assert svc.starts == 1


@pytest.mark.asyncio
async def test_partial_start_failure_rolls_back_in_reverse(tmp_path: Path) -> None:
    from sake.host.lifecycle import HostLifecycle

    host = _host(tmp_path)
    first, second = _CountingService(), _CountingService(fail=True)
    host.services.extend([first, second])

    with pytest.raises(RuntimeError, match="service failed to start"):
        await host.start()

    assert first.starts == 1 and first.stops == 1
    assert second.starts == 1 and second.stops == 0
    assert host.lifecycle_state is HostLifecycle.STOPPED
    # A failed start is terminal: a retry must not half-revive the host.
    await host.start()
    assert first.starts == 1 and first.stops == 1


@pytest.mark.asyncio
async def test_stop_twice_stops_services_once(tmp_path: Path) -> None:
    from sake.host.lifecycle import HostLifecycle

    host = _host(tmp_path)
    svc = _CountingService()
    host.services.append(svc)

    await host.start()
    await host.stop()
    await host.stop()

    assert svc.stops == 1
    assert host.lifecycle_state is HostLifecycle.STOPPED


@pytest.mark.asyncio
async def test_stop_cancelled_mid_stop_does_not_restop_on_retry(tmp_path: Path) -> None:
    from sake.host.lifecycle import HostLifecycle

    host = _host(tmp_path)
    session = host.open_session("s1")
    close_counts: dict[str, int] = {}

    def _closer(name: str):
        async def close() -> None:
            close_counts[name] = close_counts.get(name, 0) + 1

        return close

    session.mcp_manager = SimpleNamespace(close_all=_closer("mcp"))
    session.job_manager = SimpleNamespace(aclose=_closer("jobs"))
    session.codemode = SimpleNamespace(aclose=_closer("codemode"))
    session.context_mode = SimpleNamespace(aclose=_closer("context"))

    entered, release = asyncio.Event(), asyncio.Event()

    class _StuckService:
        def __init__(self) -> None:
            self.stops = 0

        async def start(self, host: object) -> None:
            pass

        async def stop(self) -> None:
            self.stops += 1
            entered.set()
            await release.wait()

    stuck, normal = _StuckService(), _CountingService()
    host.services.extend([stuck, normal])
    await host.start()

    task = asyncio.create_task(host.stop())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()

    await host.stop()
    await host.stop()

    assert stuck.stops == 1
    assert normal.stops == 1
    assert close_counts == {"mcp": 1, "jobs": 1, "codemode": 1, "context": 1}
    assert host.lifecycle_state is HostLifecycle.STOPPED


@pytest.mark.asyncio
async def test_stop_cancelled_mid_resource_close_retries_same_close(
    tmp_path: Path,
) -> None:
    """Cancel during ``job_manager.aclose()`` must not mark it closed early:

    the retry stop() awaits the same in-flight close, ``closed`` becomes
    True only after it finishes, and completed resources close once.
    """
    from sake.host.lifecycle import HostLifecycle

    host = _host(tmp_path)
    session = host.open_session("s1")
    calls: dict[str, int] = {}

    def _fast(name: str):
        async def close() -> None:
            calls[name] = calls.get(name, 0) + 1

        return close

    entered, release = asyncio.Event(), asyncio.Event()
    job_closed = {"done": False}

    async def _slow_jobs_close() -> None:
        calls["jobs"] = calls.get("jobs", 0) + 1
        entered.set()
        await release.wait()
        job_closed["done"] = True

    session.mcp_manager = SimpleNamespace(close_all=_fast("mcp"))
    session.job_manager = SimpleNamespace(aclose=_slow_jobs_close)
    session.codemode = SimpleNamespace(aclose=_fast("codemode"))
    session.context_mode = SimpleNamespace(aclose=_fast("context"))

    await host.start()
    task = asyncio.create_task(host.stop())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert job_closed["done"] is False
    release.set()

    await host.stop()
    await host.stop()

    assert job_closed["done"] is True
    assert calls == {"mcp": 1, "jobs": 1, "codemode": 1, "context": 1}
    assert host.lifecycle_state is HostLifecycle.STOPPED


@pytest.mark.asyncio
async def test_stop_service_failure_does_not_block_remaining(tmp_path: Path) -> None:
    from sake.host.lifecycle import HostLifecycle

    class _FailingService(_CountingService):
        async def stop(self) -> None:
            self.stops += 1
            raise RuntimeError("stop failed")

    host = _host(tmp_path)
    failing, normal = _FailingService(), _CountingService()
    host.services.extend([failing, normal])
    await host.start()
    await host.stop()

    assert failing.stops == 1
    assert normal.stops == 1
    assert host.lifecycle_state is HostLifecycle.STOPPED


@pytest.mark.asyncio
async def test_scheduler_double_start_keeps_one_task_per_job() -> None:
    from typing import Any

    from sake.host.scheduler import Job, Scheduler

    entered = asyncio.Event()

    async def blocking_sleep(_interval: float) -> None:
        entered.set()
        await asyncio.Event().wait()

    class _StubHost:
        """The scheduler's host slice; never fired in this test."""

        async def submit(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def open_session(self, session_id: str | None = None) -> Any:
            return None

    jobs = [
        Job(
            name=name,
            session_id=f"s-{name}",
            prompt="p",
            trigger="interval",
            interval_seconds=60.0,
        )
        for name in ("a", "b")
    ]
    sched = Scheduler(jobs, sleep=blocking_sleep)
    stub = _StubHost()

    await sched.start(stub)
    await sched.start(stub)
    await entered.wait()

    assert len(sched._tasks) == 2  # one task per job, not two per job
    await sched.stop()
    assert sched._tasks == []


@pytest.mark.asyncio
async def test_idle_eviction_skips_session_with_pending_queue(tmp_path: Path) -> None:
    import datetime as _dt

    now = [_dt.datetime(2026, 1, 1, tzinfo=_dt.UTC)]
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(idle_evict_seconds=60.0),
        clock=lambda: now[0],
    )
    session = host.open_session("s1")
    sid = session.record.meta.id
    session.follow_up("still queued")

    now[0] = now[0].replace(minute=2)
    other = host.open_session("other").record.meta.id

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        return HostTurnResult()

    sub = await host.submit(other, "x", on_turn=on_turn)
    await sub.wait()
    assert sid in host._sessions

    session.follow_up_queue.clear()
    sub2 = await host.submit(other, "y", on_turn=on_turn)
    await sub2.wait()
    assert sid not in host._sessions


@pytest.mark.asyncio
async def test_synthetic_source_caps_interactive_session_at_sixty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SAKE_MAX_STEPS", raising=False)
    from sake.app.build import build_app_runtime
    from sake.host.types import Source

    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store, interactive=True)
    assert runtime.loop_config.max_steps is None
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(),
    )
    sid = host.adopt(runtime)
    captured: list[int | None] = []

    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        captured.append(runtime.loop_config.max_steps)
        return HostTurnResult()

    sub = await host.submit(sid, "cron poke", on_turn=on_turn, source=Source.CRON)
    await sub.wait()

    assert captured == [60]
    assert runtime.loop_config.max_steps is None


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [Source.CRON, Source.HEARTBEAT])
async def test_busy_synthetic_turn_waits_for_user_and_keeps_unattended_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: Source,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SAKE_MAX_STEPS", raising=False)
    from sake.agent.harness.run_flow import UNATTENDED_TURN
    from sake.app.build import build_app_runtime

    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store, interactive=True)
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(),
    )
    sid = host.adopt(runtime)
    user_started = asyncio.Event()
    release_user = asyncio.Event()
    events: list[tuple[str, AdmissionDecision, bool, int | None]] = []

    async def user_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        events.append(
            (
                "user_start",
                ctx.decision,
                UNATTENDED_TURN.get(),
                runtime.loop_config.max_steps,
            )
        )
        user_started.set()
        await release_user.wait()
        events.append(
            (
                "user_end",
                ctx.decision,
                UNATTENDED_TURN.get(),
                runtime.loop_config.max_steps,
            )
        )
        return HostTurnResult()

    async def synthetic_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        events.append(
            (
                source.value,
                ctx.decision,
                UNATTENDED_TURN.get(),
                runtime.loop_config.max_steps,
            )
        )
        return HostTurnResult()

    user_sub = await host.submit(sid, "hi", on_turn=user_turn, source=Source.USER)
    await asyncio.wait_for(user_started.wait(), timeout=2.0)

    synth_sub = await host.submit(
        sid, "scheduled", on_turn=synthetic_turn, source=source
    )
    await asyncio.sleep(0.05)

    assert not runtime.follow_up_queue
    assert not runtime.steering_queue
    assert [tag for tag, *_ in events] == ["user_start"]

    release_user.set()
    await asyncio.wait_for(user_sub.wait(), timeout=2.0)
    await asyncio.wait_for(synth_sub.wait(), timeout=2.0)

    assert events == [
        ("user_start", AdmissionDecision.PROCESS, False, None),
        ("user_end", AdmissionDecision.PROCESS, False, None),
        (source.value, AdmissionDecision.PROCESS, True, 60),
    ]
    assert runtime.loop_config.max_steps is None
    assert sid not in host._tasks
    assert sid not in host._all_tasks


@pytest.mark.asyncio
async def test_cancel_during_user_turn_also_cancels_waiting_cron_turn(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory(store, []),
        config=HostConfig(),
    )
    sid = "cancel-waiting-cron"
    user_started = asyncio.Event()
    cron_ran = False

    async def user_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        user_started.set()
        await asyncio.sleep(60)
        return HostTurnResult()

    async def cron_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        nonlocal cron_ran
        cron_ran = True
        return HostTurnResult()

    user_sub = await host.submit(sid, "hi", on_turn=user_turn, source=Source.USER)
    await asyncio.wait_for(user_started.wait(), timeout=2.0)
    cron_sub = await host.submit(sid, "cron", on_turn=cron_turn, source=Source.CRON)
    await asyncio.sleep(0.03)

    await host.cancel(sid)
    with pytest.raises(asyncio.CancelledError):
        await user_sub.wait()
    with pytest.raises(asyncio.CancelledError):
        await cron_sub.wait()

    assert not cron_ran
    assert sid not in host._tasks
    assert sid not in host._all_tasks
