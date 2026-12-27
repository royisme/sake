"""C-S Slice 1 — Scheduler: time-driven synthetic turns as a host service.

The scheduler fires ``interval`` and ``heartbeat`` jobs, each submitting a
synthetic turn to the host with ``source=Source.HEARTBEAT`` (or ``Source.CRON``
— the enum is shared; C-S ships interval+heartbeat, cron deferred). C-R's
``decide()`` skip-set ensures these synthetic turns never launch an autonomous
multi-cycle run.

These tests use a fake host + an injected ``sleep`` (gated on an ``Event``) so
there are zero wall-clock waits — the loop's timing is deterministic.
"""

from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from sake.agent.harness import AdmissionDecision
from sake.host import AgentHost, HostConfig, HostTurnResult
from sake.host.scheduler import Job, Scheduler, build_scheduler_service
from sake.host.types import Source
from sake.session import FileTapeStore


class _RecordingService:
    """A minimal HostService recording start/stop + the host it received."""

    def __init__(self) -> None:
        self.start_calls = 0
        self.stop_calls = 0
        self.started_with: list[object] = []

    async def start(self, host: object) -> None:
        self.start_calls += 1
        self.started_with.append(host)

    async def stop(self) -> None:
        self.stop_calls += 1


class _FakeHost:
    """Records ``submit`` calls so a test can assert fire order + args.

    ``submit`` resolves to a HostTurnResult immediately (the scheduler only
    needs the turn to run and land on the tape; it does not interpret results).
    """

    def __init__(self, submitted: asyncio.Event | None = None) -> None:
        self.submits: list[dict[str, object]] = []
        self._submitted = submitted

    async def submit(
        self,
        session_id: str,
        text: str,
        *,
        on_turn: object,
        source: Source = Source.USER,
        **_kwargs: object,
    ) -> object:
        self.submits.append({"session_id": session_id, "text": text, "source": source})
        if self._submitted is not None:
            self._submitted.set()

        class _Sub:
            async def wait(self) -> HostTurnResult:
                return HostTurnResult()

        return _Sub()


def _passthrough_sleep(ticks: int | None = None) -> object:
    """A fake ``sleep`` that yields once and returns (zero delay).

    With ``ticks``, only that many sleeps return; the next one blocks until the
    job is cancelled, so a test can count fires without racing ``stop()``.
    """
    remaining = ticks

    async def _sleep(_seconds: float) -> None:
        nonlocal remaining
        if remaining is not None:
            if remaining == 0:
                await asyncio.Event().wait()
            remaining -= 1
        await asyncio.sleep(0)

    return _sleep


# --- RED 1: an interval job fires once per interval with the right source ---


@pytest.mark.asyncio
async def test_interval_job_fires_with_heartbeat_source() -> None:
    submitted = asyncio.Event()
    host = _FakeHost(submitted=submitted)
    job = Job(
        name="check-inbox",
        session_id="s1",
        prompt="Check for new messages.",
        trigger="interval",
        interval_seconds=60.0,
        source=Source.HEARTBEAT,
    )

    async def turn_runner(_ctx: object) -> HostTurnResult:
        return HostTurnResult()

    scheduler = Scheduler(
        [job],
        turn_runner_factory=lambda _j: turn_runner,
        sleep=_passthrough_sleep(ticks=1),
    )

    await scheduler.start(host)
    await asyncio.wait_for(submitted.wait(), timeout=1.0)
    await scheduler.stop()

    assert len(host.submits) == 1
    call = host.submits[0]
    assert call["session_id"] == "s1"
    assert call["text"] == "Check for new messages."
    assert call["source"] is Source.HEARTBEAT


@pytest.mark.asyncio
async def test_stop_cancels_all_jobs_with_no_orphans() -> None:
    """stop() cancels every job task; none survives. Idempotent."""
    host = _FakeHost()
    jobs = [
        Job(
            name=f"j{i}",
            session_id=f"s{i}",
            prompt="x",
            trigger="interval",
            interval_seconds=1.0,
        )
        for i in range(3)
    ]

    async def turn_runner(_ctx: object) -> HostTurnResult:
        return HostTurnResult()

    scheduler = Scheduler(
        jobs, turn_runner_factory=lambda _j: turn_runner, sleep=_passthrough_sleep()
    )
    await scheduler.start(host)
    await asyncio.sleep(0)  # let the tasks spawn
    assert len(scheduler._tasks) == 3
    assert all(not t.done() for t in scheduler._tasks)

    await scheduler.stop()

    assert scheduler._tasks == []
    # Idempotent: a second stop is a no-op.
    await scheduler.stop()


@pytest.mark.asyncio
async def test_multiple_jobs_fire_independently() -> None:
    """Each job fires against its own session; fires are independent."""
    host = _FakeHost()
    jobs = [
        Job(
            name="a",
            session_id="s1",
            prompt="pa",
            trigger="interval",
            interval_seconds=1.0,
            source=Source.HEARTBEAT,
        ),
        Job(
            name="b",
            session_id="s2",
            prompt="pb",
            trigger="interval",
            interval_seconds=1.0,
            source=Source.CRON,
        ),
    ]

    async def turn_runner(_ctx: object) -> HostTurnResult:
        return HostTurnResult()

    scheduler = Scheduler(
        jobs, turn_runner_factory=lambda _j: turn_runner, sleep=_passthrough_sleep()
    )
    await scheduler.start(host)
    # Let both jobs fire at least once.
    await asyncio.sleep(0.05)
    await scheduler.stop()

    sessions = {c["session_id"] for c in host.submits}
    assert sessions == {"s1", "s2"}
    # Each submit carried its job's source.
    assert any(c["source"] is Source.HEARTBEAT for c in host.submits)
    assert any(c["source"] is Source.CRON for c in host.submits)


@pytest.mark.asyncio
async def test_should_fire_gate_suppresses_idle_heartbeat() -> None:
    """A heartbeat whose ``should_fire`` returns False no-ops the tick.

    The gate is the heartbeat's "stay quiet when idle" affordance: the
    composition root supplies a predicate (checks goal/task state) and the
    scheduler skips the submit when it says not-now.
    """
    submitted = asyncio.Event()
    host = _FakeHost(submitted=submitted)
    job = Job(
        name="heartbeat",
        session_id="s1",
        prompt="nudge",
        trigger="heartbeat",
        interval_seconds=1.0,
    )

    async def turn_runner(_ctx: object) -> HostTurnResult:
        return HostTurnResult()

    fire_decisions: list[bool] = [False, False, True]

    def should_fire(_job: Job) -> bool:
        return fire_decisions.pop(0) if fire_decisions else True

    scheduler = Scheduler(
        [job],
        turn_runner_factory=lambda _j: turn_runner,
        sleep=_passthrough_sleep(ticks=3),
        should_fire=should_fire,
    )
    await scheduler.start(host)
    await asyncio.wait_for(submitted.wait(), timeout=2.0)
    await scheduler.stop()

    # Two ticks were skipped (should_fire=False) before the third fired.
    assert len(host.submits) == 1


# --- Slice 2: job_from_config + make_heartbeat_gate ---


def test_job_from_config_heartbeat_source() -> None:
    """job_from_config converts a duck-typed config to a Job with Source.HEARTBEAT."""
    from sake.host.scheduler import job_from_config

    class _Cfg:
        name = "check"
        session_id = "s1"
        prompt = "Check for updates."
        trigger = "heartbeat"
        interval_seconds = 30.0
        source = "heartbeat"

    job = job_from_config(_Cfg())
    assert job.name == "check"
    assert job.session_id == "s1"
    assert job.prompt == "Check for updates."
    assert job.trigger == "heartbeat"
    assert job.interval_seconds == 30.0
    assert job.source is Source.HEARTBEAT


def test_job_from_config_cron_source() -> None:
    """job_from_config converts source='cron' to Source.CRON."""
    from sake.host.scheduler import job_from_config

    class _Cfg:
        name = "nightly"
        session_id = "s2"
        prompt = "Run nightly report."
        trigger = "interval"
        interval_seconds = 3600.0
        source = "cron"

    job = job_from_config(_Cfg())
    assert job.source is Source.CRON


def test_make_heartbeat_gate_interval_always_fires() -> None:
    """Interval jobs bypass the heartbeat gate (always True)."""
    from sake.host.scheduler import make_heartbeat_gate

    gate = make_heartbeat_gate(lambda _sid: None)
    job = Job(
        name="j", session_id="s1", prompt="x", trigger="interval", interval_seconds=1.0
    )
    assert gate(job) is True


def test_make_heartbeat_gate_missing_session_returns_false() -> None:
    """Heartbeat job with no loaded session → False (treated as idle)."""
    from sake.host.scheduler import make_heartbeat_gate

    gate = make_heartbeat_gate(lambda _sid: None)
    job = Job(
        name="j", session_id="s1", prompt="x", trigger="heartbeat", interval_seconds=1.0
    )
    assert gate(job) is False


def test_make_heartbeat_gate_active_goal_fires() -> None:
    """Heartbeat fires when the session has an active goal."""
    from sake.host.scheduler import make_heartbeat_gate

    class _Goal:
        status = "active"

    class _Tasks:
        def open_tasks(self) -> list[object]:
            return []

    class _Session:
        goal = _Goal()
        tasks = _Tasks()

    gate = make_heartbeat_gate(lambda _sid: _Session())
    job = Job(
        name="j", session_id="s1", prompt="x", trigger="heartbeat", interval_seconds=1.0
    )
    assert gate(job) is True


def test_make_heartbeat_gate_open_tasks_fires() -> None:
    """Heartbeat fires when the session has open tasks (goal may be None)."""
    from sake.host.scheduler import make_heartbeat_gate

    class _Tasks:
        def open_tasks(self) -> list[object]:
            return [object()]

    class _Session:
        goal = None
        tasks = _Tasks()

    gate = make_heartbeat_gate(lambda _sid: _Session())
    job = Job(
        name="j", session_id="s1", prompt="x", trigger="heartbeat", interval_seconds=1.0
    )
    assert gate(job) is True


def test_make_heartbeat_gate_idle_session_suppresses() -> None:
    """Heartbeat is suppressed when goal is None and open_tasks() is empty."""
    from sake.host.scheduler import make_heartbeat_gate

    class _Tasks:
        def open_tasks(self) -> list[object]:
            return []

    class _Session:
        goal = None
        tasks = _Tasks()

    gate = make_heartbeat_gate(lambda _sid: _Session())
    job = Job(
        name="j", session_id="s1", prompt="x", trigger="heartbeat", interval_seconds=1.0
    )
    assert gate(job) is False


# --- C-S proof: real AgentHost + Scheduler fires through to FakeSession ------


class _FakeSession:
    """Duck-typed AgentSession surface the host/TurnManager needs for the proof."""

    def __init__(self, workspace: Path, *, session_id: str = "sched-1") -> None:
        self.session = SimpleNamespace(
            stream_sinks=[],
            tape=SimpleNamespace(append_event=lambda *_: None, events=[]),
        )
        self.record = SimpleNamespace(
            meta=SimpleNamespace(id=session_id, updated=session_id)
        )
        self.steering_queue: deque[str] = deque()
        self.follow_up_queue: deque[str] = deque()
        self.submitted: list[str] = []
        self.workspace = workspace

    def steer(self, text: str) -> None:
        self.steering_queue.append(text)

    def follow_up(self, text: str) -> None:
        self.follow_up_queue.append(text)

    async def submit_user(self, text: str) -> None:
        self.submitted.append(text)


class _BlockingSession(_FakeSession):
    def __init__(self, workspace: Path, *, session_id: str = "sched-1") -> None:
        super().__init__(workspace, session_id=session_id)
        self.first_submit_started = asyncio.Event()
        self.second_submit_started = asyncio.Event()
        self.release_submit = asyncio.Event()
        self.followed = asyncio.Event()
        self.steered = asyncio.Event()
        self.active_submits = 0
        self.max_active_submits = 0

    def steer(self, text: str) -> None:
        super().steer(text)
        self.steered.set()

    def follow_up(self, text: str) -> None:
        super().follow_up(text)
        self.followed.set()

    async def submit_user(self, text: str) -> None:
        self.submitted.append(text)
        self.active_submits += 1
        self.max_active_submits = max(self.max_active_submits, self.active_submits)
        if len(self.submitted) == 1:
            self.first_submit_started.set()
        else:
            self.second_submit_started.set()
        try:
            await self.release_submit.wait()
        finally:
            self.active_submits -= 1


@pytest.mark.asyncio
async def test_scheduler_fires_through_real_host(tmp_path: Path) -> None:
    """C-S proof: Scheduler service → AgentHost.submit → _FakeSession.submit_user.

    Wires build_scheduler_service into a real AgentHost (no fake host), starts
    the host (which starts the scheduler), waits for one fire, and asserts the
    synthetic prompt reached the session.
    """
    store = FileTapeStore(tmp_path / "sessions")
    fired = asyncio.Event()
    fake = _FakeSession(tmp_path)

    original_submit = fake.submit_user

    async def _capturing_submit(text: str) -> None:
        await original_submit(text)
        fired.set()

    fake.submit_user = _capturing_submit  # type: ignore[method-assign]

    def session_factory(ws: Path, *, session_id: str | None = None, **_kw: object):
        return fake

    job = Job(
        name="proof",
        session_id="sched-1",
        prompt="hello from scheduler",
        trigger="interval",
        interval_seconds=0.05,
        source=Source.HEARTBEAT,
    )
    svc = build_scheduler_service([job])
    assert svc is not None

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=session_factory,
        config=HostConfig(),
        services=[svc],
    )

    await host.start()
    await asyncio.wait_for(fired.wait(), timeout=5.0)
    await host.stop()

    assert fake.submitted == ["hello from scheduler"]


@pytest.mark.asyncio
@pytest.mark.parametrize("steer_when_busy", [False, True])
async def test_default_scheduler_runner_waits_when_busy_real_host(
    tmp_path: Path,
    steer_when_busy: bool,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    session = _BlockingSession(tmp_path)

    def session_factory(_ws: Path, *, session_id: str | None = None, **_kw: object):
        return session

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=session_factory,
        config=HostConfig(max_active_runs=1),
    )
    host.open_session("sched-1")
    host._manager_for("sched-1").steer_when_busy = steer_when_busy

    async def held_turn(ctx: object) -> HostTurnResult:
        assert ctx.decision is AdmissionDecision.PROCESS
        return HostTurnResult(loop_result=await session.submit_user("held"))

    running = await host.submit("sched-1", "held", on_turn=held_turn)
    await asyncio.wait_for(session.first_submit_started.wait(), timeout=1.0)

    scheduler = Scheduler([])
    await scheduler.start(host)
    job = Job(
        name="busy",
        session_id="sched-1",
        prompt="scheduled nudge",
        trigger="interval",
        interval_seconds=60.0,
        source=Source.HEARTBEAT,
    )
    fire_task = asyncio.create_task(scheduler._fire(job))
    try:
        await asyncio.sleep(0.05)
        assert not fire_task.done()
        assert not session.follow_up_queue
        assert not session.steering_queue
        assert session.submitted == ["held"]
        assert session.max_active_submits == 1

        session.release_submit.set()
        await asyncio.wait_for(running.wait(), timeout=1.0)
        await asyncio.wait_for(fire_task, timeout=1.0)
        assert session.submitted == ["held", "scheduled nudge"]
        assert session.max_active_submits == 1
        assert "sched-1" not in host._tasks
    finally:
        session.release_submit.set()
        await asyncio.gather(running.wait(), fire_task, return_exceptions=True)
        await scheduler.stop()


# --- host lifecycle: AgentHost drives registered HostServices ---


@pytest.mark.asyncio
async def test_host_starts_and_stops_registered_services(tmp_path) -> None:
    """AgentHost.start/stop drive each registered HostService in order."""

    from sake.host import AgentHost, HostConfig
    from sake.session import FileTapeStore

    svc = _RecordingService()
    store = FileTapeStore(tmp_path / "sessions")

    def _factory(_ws: Path, **_kw: object):
        raise AssertionError("not used in this test")

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=_factory,
        config=HostConfig(),
        services=[svc],
    )

    await host.start()
    assert svc.start_calls == 1
    assert svc.started_with[0] is host

    await host.stop()
    assert svc.stop_calls == 1


@pytest.mark.asyncio
async def test_scheduler_fire_survives_only_submission_cancelled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    caplog.set_level(logging.INFO)
    from sake.host import HostSubmission

    child = asyncio.create_task(asyncio.sleep(3600))
    child.cancel()
    second_sleep = asyncio.Event()
    sleeps = 0
    gate = asyncio.Event()

    async def _sleep(_seconds: float) -> None:
        nonlocal sleeps
        sleeps += 1
        if sleeps >= 2:
            second_sleep.set()
            await gate.wait()

    class _Host:
        async def submit(self, *args: object, **kwargs: object) -> HostSubmission:
            return HostSubmission(child)

    job = Job(
        name="cancel-me",
        session_id="s1",
        prompt="x",
        trigger="interval",
        interval_seconds=0.01,
    )
    scheduler = Scheduler(
        [job],
        turn_runner_factory=lambda _j: lambda _ctx: None,
        sleep=_sleep,
    )
    await scheduler.start(_Host())
    try:
        await asyncio.wait_for(second_sleep.wait(), timeout=1.0)
    finally:
        await scheduler.stop()
        gate.set()
    assert "scheduler job cancel-me fire cancelled" in caplog.text


@pytest.mark.asyncio
async def test_scheduler_fire_reraises_when_caller_cancelled() -> None:
    from sake.host import HostSubmission

    child = asyncio.create_task(asyncio.sleep(3600))
    started = asyncio.Event()

    class _Host:
        async def submit(self, *args: object, **kwargs: object) -> HostSubmission:
            started.set()
            return HostSubmission(child)

    async def _never_sleep(_seconds: float) -> None:
        await asyncio.Event().wait()

    job = Job(
        name="cancel-caller",
        session_id="s1",
        prompt="x",
        trigger="interval",
        interval_seconds=60.0,
    )
    scheduler = Scheduler(
        [job],
        turn_runner_factory=lambda _j: lambda _ctx: None,
        sleep=_never_sleep,
    )
    await scheduler.start(_Host())
    fire = asyncio.create_task(scheduler._fire(job))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.sleep(0)
    fire.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await fire
    finally:
        await scheduler.stop()
        await asyncio.gather(child, return_exceptions=True)
