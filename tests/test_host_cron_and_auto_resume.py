"""Persistent cron scheduling and the crash-loop auto-resume guard."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest

from sake.host.auto_resume import (
    AutoResumeController,
    AutoResumePolicy,
    HostLifecycleMarker,
)
from sake.host.cron import CronExpression, JobState, SchedulerStateStore
from sake.host.scheduler import Job, Scheduler
from sake.host.types import Source

T0 = datetime(2026, 1, 1, 10, 0, 30, tzinfo=UTC)


def test_cron_expands_steps_and_lists() -> None:
    expr = CronExpression.parse("5-40/10,50 * * * *")
    assert sorted(expr.minutes) == [5, 15, 25, 35, 50]


def test_cron_crosses_midnight_into_the_next_day() -> None:
    expr = CronExpression.parse("0 0 * * *")
    assert expr.next_fire(datetime(2026, 1, 1, 23, 59)) == datetime(2026, 1, 2, 0, 0)


def test_cron_crosses_the_month_boundary() -> None:
    expr = CronExpression.parse("30 6 1 * *")
    assert expr.next_fire(datetime(2026, 1, 20)) == datetime(2026, 2, 1, 6, 30)


def test_cron_reaches_the_next_leap_day() -> None:
    expr = CronExpression.parse("0 0 29 2 *")
    assert expr.next_fire(datetime(2026, 3, 1)) == datetime(2028, 2, 29)


def test_cron_weekday_field_lands_on_that_weekday() -> None:
    expr = CronExpression.parse("0 9 * * 1")
    fired = expr.next_fire(datetime(2026, 1, 1))  # a Thursday
    assert fired == datetime(2026, 1, 5, 9, 0)
    assert fired.weekday() == 0


def test_cron_hour_and_minute_fields_are_respected() -> None:
    expr = CronExpression.parse("*/20 4 * * *")
    assert expr.next_fire(datetime(2026, 1, 1, 5, 0)) == datetime(2026, 1, 2, 4, 0)


def test_cron_keeps_utc_awareness_of_its_input() -> None:
    expr = CronExpression.parse("0 12 * * *")
    assert expr.next_fire(T0) == datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "expr",
    [
        "* * * *",
        "* * * * * *",
        "60 * * * *",
        "*/0 * * * *",
        "5-1 * * * *",
        "a * * * *",
        "* 24 * * *",
        "* * 32 * *",
        "* * * 13 *",
        "* * * * 8",
    ],
)
def test_cron_rejects_illegal_expressions(expr: str) -> None:
    with pytest.raises(ValueError):
        CronExpression.parse(expr)


def test_cron_rejects_a_date_that_never_comes() -> None:
    with pytest.raises(ValueError):
        CronExpression.parse("0 0 30 2 *").next_fire(datetime(2026, 1, 1))


# --- SchedulerStateStore ---------------------------------------------------


async def test_state_store_round_trips_through_an_atomic_replace(
    tmp_path: Path,
) -> None:
    path = tmp_path / "projects" / "-tmp-proj" / "scheduler_state.json"
    store = SchedulerStateStore(path)
    store.states["nightly"] = JobState(T0, T0 + timedelta(days=1))
    await store.save()

    reloaded = SchedulerStateStore(path)
    assert await reloaded.load() == store.states
    assert not path.with_suffix(".tmp").exists()


async def test_state_store_reads_an_absent_or_corrupt_file_as_empty(
    tmp_path: Path,
) -> None:
    missing = SchedulerStateStore(tmp_path / "scheduler_state.json")
    assert await missing.load() == {}

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert await SchedulerStateStore(corrupt).load() == {}


# --- cron ticks across a restart ------------------------------------------


class _Clock:
    """Virtual UTC clock; ``sleep`` advances it and holds after the first fire."""

    def __init__(self, start: datetime, host: _FakeHost) -> None:
        self.now = start
        self._host = host

    def __call__(self) -> datetime:
        return self.now

    async def sleep(self, seconds: float) -> None:
        if self._host.submits:
            await asyncio.Event().wait()
        self.now += timedelta(seconds=seconds)
        await asyncio.sleep(0)


class _FakeHost:
    def __init__(self) -> None:
        self.submits: list[str] = []
        self.fired = asyncio.Event()

    async def submit(
        self, session_id: str, text: str, *, on_turn: Any, source: Source, **_: Any
    ) -> Any:
        self.submits.append(text)
        self.fired.set()

        class _Submission:
            async def wait(self) -> None:
                return None

        return _Submission()


async def _runner(_ctx: Any) -> None:
    return None


def _cron_job(policy: Literal["skip", "fire_once"] = "skip") -> Job:
    return Job(
        name="nightly",
        session_id="s-body",
        prompt="cron poke",
        trigger="cron",
        cron="* * * * *",
        source=Source.CRON,
        misfire_policy=policy,
    )


def _scheduler(
    clock: _Clock, store: SchedulerStateStore, job: Job | None = None
) -> Scheduler:
    return Scheduler(
        [job or _cron_job()],
        turn_runner_factory=lambda _job: _runner,
        sleep=clock.sleep,
        now=clock,
        state_store=store,
    )


async def _missed_store(path: Path) -> SchedulerStateStore:
    """A store a previous host left behind: the 07:00 slot is already past."""
    store = SchedulerStateStore(path)
    fired = T0 - timedelta(hours=3)
    store.states["nightly"] = JobState(fired - timedelta(minutes=1), fired)
    await store.save()
    return store


async def test_restart_skip_jumps_past_the_missed_slots(tmp_path: Path) -> None:
    host = _FakeHost()
    clock = _Clock(T0, host)
    store = await _missed_store(tmp_path / "scheduler_state.json")
    scheduler = _scheduler(clock, store, _cron_job("skip"))

    await scheduler.start(host)
    await asyncio.wait_for(host.fired.wait(), 1.0)
    await scheduler.stop()

    assert host.submits == ["cron poke"]
    assert clock.now == datetime(2026, 1, 1, 10, 1, tzinfo=UTC)
    assert store.states["nightly"].next_due_at == datetime(
        2026, 1, 1, 10, 2, tzinfo=UTC
    )


async def test_restart_fire_once_catches_up_exactly_once(tmp_path: Path) -> None:
    host = _FakeHost()
    clock = _Clock(T0, host)
    path = tmp_path / "scheduler_state.json"
    store = await _missed_store(path)
    scheduler = _scheduler(clock, store, _cron_job("fire_once"))

    await scheduler.start(host)
    await asyncio.wait_for(host.fired.wait(), 1.0)
    await scheduler.stop()

    assert host.submits == ["cron poke"]
    assert clock.now == T0
    assert store.states["nightly"].last_fired_at == T0
    assert store.states["nightly"].next_due_at == T0 + timedelta(seconds=30)


async def test_restart_resumes_from_the_persisted_next_due(tmp_path: Path) -> None:
    path = tmp_path / "scheduler_state.json"
    first_host = _FakeHost()
    first_clock = _Clock(T0, first_host)
    first = _scheduler(first_clock, await _missed_store(path))
    await first.start(first_host)
    await asyncio.wait_for(first_host.fired.wait(), 1.0)
    await first.stop()

    second_host = _FakeHost()
    second_clock = _Clock(first_clock.now + timedelta(seconds=30), second_host)
    second = _scheduler(second_clock, SchedulerStateStore(path))
    await second.start(second_host)
    await asyncio.wait_for(second_host.fired.wait(), 1.0)
    await second.stop()

    assert second_host.submits == ["cron poke"]
    assert second_clock.now == datetime(2026, 1, 1, 10, 2, tzinfo=UTC)


async def test_invalid_cron_expression_fails_at_start(tmp_path: Path) -> None:
    store = SchedulerStateStore(tmp_path / "scheduler_state.json")
    job = Job(
        name="bad",
        session_id="s-body",
        prompt="x",
        trigger="cron",
        cron="not a cron",
        source=Source.CRON,
    )
    scheduler = Scheduler([job], state_store=store)
    with pytest.raises(ValueError):
        await scheduler.start(_FakeHost())


# --- AutoResumeController --------------------------------------------------


def _controller(
    path: Path, policy: AutoResumePolicy | None = None
) -> AutoResumeController:
    return AutoResumeController(path, policy)


async def test_first_start_without_a_marker_resumes(tmp_path: Path) -> None:
    ctrl = _controller(tmp_path / "marker.json")
    marker = await ctrl.record_start(now=T0)

    assert marker.started_at == T0
    assert marker.settled_at is None
    assert marker.clean_shutdown is False
    decisions = await ctrl.plan_recovery(["s1", "s2"], now=T0)
    assert [d.session_id for d in decisions] == ["s1", "s2"]
    assert {d.action for d in decisions} == {"resume"}


async def test_clean_shutdown_resumes_without_asking(tmp_path: Path) -> None:
    path = tmp_path / "marker.json"
    ctrl = _controller(path)
    await ctrl.record_start(now=T0)
    await ctrl.record_active_sessions(["s1"])
    await ctrl.record_clean_shutdown(now=T0 + timedelta(seconds=5))

    reboot = _controller(path)
    await reboot.record_start(now=T0 + timedelta(seconds=10))
    decisions = await reboot.plan_recovery(["s1"], now=T0 + timedelta(seconds=10))
    assert [d.action for d in decisions] == ["resume"]


async def test_early_exit_inside_the_settle_window_asks_once(tmp_path: Path) -> None:
    path = tmp_path / "marker.json"
    ctrl = _controller(path)
    await ctrl.record_start(now=T0)
    await ctrl.record_active_sessions(["s1"])

    reboot = _controller(path)
    await reboot.record_start(now=T0 + timedelta(seconds=5))
    decisions = await reboot.plan_recovery(["s1"], now=T0 + timedelta(seconds=5))
    assert [d.action for d in decisions] == ["ask"]
    assert decisions[0].reason.startswith("previous host exited")
    assert reboot.marker is not None and reboot.marker.consecutive_unsettled == 1


async def test_interrupted_sessions_survive_the_crash(tmp_path: Path) -> None:
    path = tmp_path / "marker.json"
    ctrl = _controller(path)
    await ctrl.record_start(now=T0)
    await ctrl.record_active_sessions(["s1", "s2"])

    reboot = _controller(path)
    marker = await reboot.record_start(now=T0 + timedelta(seconds=70))
    assert marker.interrupted_session_ids == ["s1", "s2"]


async def test_three_consecutive_early_exits_escalate_to_ignore(tmp_path: Path) -> None:
    path = tmp_path / "marker.json"
    actions: list[str] = []
    moment = T0
    for _ in range(4):
        ctrl = _controller(path)
        await ctrl.record_start(now=moment)
        decisions = await ctrl.plan_recovery(["s1"], now=moment + timedelta(seconds=5))
        actions.append(decisions[0].action)
        moment += timedelta(seconds=10)

    assert actions == ["resume", "ask", "ask", "ignore"]
    marker = HostLifecycleMarker.model_validate_json(path.read_text(encoding="utf-8"))
    assert marker.consecutive_unsettled == 3


async def test_settle_waits_for_the_whole_window(tmp_path: Path) -> None:
    ctrl = _controller(tmp_path / "marker.json")
    await ctrl.record_start(now=T0)

    await ctrl.mark_settled(now=T0 + timedelta(seconds=30))
    assert ctrl.marker is not None and ctrl.marker.settled_at is None

    await ctrl.mark_settled(now=T0 + timedelta(seconds=61))
    assert ctrl.marker is not None
    assert ctrl.marker.settled_at == T0 + timedelta(seconds=61)
    assert ctrl.marker.consecutive_unsettled == 0


async def test_settled_previous_run_resumes(tmp_path: Path) -> None:
    path = tmp_path / "marker.json"
    ctrl = _controller(path)
    await ctrl.record_start(now=T0)
    await ctrl.mark_settled(now=T0 + timedelta(seconds=61))

    reboot = _controller(path)
    await reboot.record_start(now=T0 + timedelta(seconds=120))
    decisions = await reboot.plan_recovery(["s1"], now=T0 + timedelta(seconds=120))
    assert [d.action for d in decisions] == ["resume"]


async def test_long_previous_run_counts_as_settled(tmp_path: Path) -> None:
    path = tmp_path / "marker.json"
    path.write_text(
        HostLifecycleMarker(
            pid=1, started_at=T0 - timedelta(hours=2)
        ).model_dump_json(),
        encoding="utf-8",
    )
    ctrl = _controller(path)
    await ctrl.record_start(now=T0)
    decisions = await ctrl.plan_recovery(["s1"], now=T0)
    assert [d.action for d in decisions] == ["resume"]
    assert "lived" in decisions[0].reason


async def test_no_interrupted_sessions_means_no_decisions(tmp_path: Path) -> None:
    ctrl = _controller(tmp_path / "marker.json", AutoResumePolicy(settle_seconds=5))
    await ctrl.record_start(now=T0)
    assert await ctrl.plan_recovery([], now=T0) == []
