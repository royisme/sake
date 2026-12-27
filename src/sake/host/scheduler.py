"""Scheduler: time-driven synthetic turns as a host service.

A ``Scheduler`` is an optional host service (``HostService``) that fires
``interval``, ``heartbeat``, and ``cron`` jobs. Each fire submits a
synthetic turn to the host with the job's ``Source`` (``HEARTBEAT`` by
default). The ``decide()`` skip-set ensures these synthetic turns never
launch an autonomous multi-cycle run — a scheduler poke runs one bounded
loop and stops.

Layering: the scheduler is host-layer. It holds a reference to the host (for
``submit``) and a ``turn_runner`` (the front-end's turn body, injected by the
composition root — mirrors how the TUI/server provide ``on_turn``). It must
NOT import ``sake.app``/``sake.server``.

Per ``agent-host.md``: no priority queues, no preemption, single-process. The
scheduler is a simple per-job ``while not stopped: sleep; fire`` loop.

``sleep`` is injectable (defaults to ``asyncio.sleep``) so tests are
deterministic with zero wall-clock waits.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol, runtime_checkable

from sake.agent.harness import AdmissionDecision
from sake.host.cron import CronExpression, JobState, SchedulerStateStore
from sake.host.types import HostTurnContext, HostTurnResult, Source

log = logging.getLogger(__name__)

JobTrigger = Literal["interval", "heartbeat", "cron"]
MisfirePolicy = Literal["skip", "fire_once"]


@dataclass(frozen=True)
class Job:
    """One scheduled synthetic turn.

    Attributes:
        name: human-readable id (for logs/tape; uniqueness is the caller's job).
        session_id: the session this job fires against.
        prompt: the text submitted as the synthetic turn.
        trigger: ``"interval"`` fires unconditionally on the cadence;
            ``"heartbeat"`` no-ops when the session is idle (no active goal
            and no open tasks) — it only fires when there's something to nudge;
            ``"cron"`` follows ``cron`` instead of a fixed cadence.
        interval_seconds: time between fires (unused by cron jobs).
        source: the ``Source`` tag on the submitted turn. Defaults to
            ``HEARTBEAT``.
        cron: the five-field expression a ``"cron"`` job fires on.
        misfire_policy: what a restart does with slots missed while down —
            ``"skip"`` jumps to the next future slot, ``"fire_once"`` catches
            up exactly once (never a replay storm).
    """

    name: str
    session_id: str
    prompt: str
    trigger: JobTrigger
    interval_seconds: float = 0.0
    source: Source = Source.HEARTBEAT
    cron: str | None = None
    misfire_policy: MisfirePolicy = "skip"


# The front-end's turn body, injected by the composition root. Mirrors the
# ``on_turn`` callable passed to ``host.submit``: it runs one bounded agent
# loop turn and returns a ``HostTurnResult`` (or ``None`` for a busy ack).
TurnRunner = Callable[[HostTurnContext], Awaitable[HostTurnResult | None]]


class _Submission(Protocol):
    """The slice of ``HostSubmission`` the scheduler needs: ``wait()``."""

    async def wait(self) -> object: ...


class _Session(Protocol):
    """The session slice the default turn-runner touches: ``submit_user``."""

    async def submit_user(self, text: str) -> object: ...


class _SchedulerHost(Protocol):
    """The host slice the scheduler touches: ``submit`` + ``open_session``.

    Keeps the scheduler typed without importing ``AgentHost`` (the scheduler is
    a host-layer service, but avoiding the concrete import keeps the cycle
    surface minimal). ``AgentHost`` satisfies this structurally.
    """

    async def submit(
        self,
        session_id: str,
        text: str,
        *,
        on_turn: TurnRunner,
        source: Source,
    ) -> _Submission: ...

    def open_session(self, session_id: str | None = ...) -> _Session: ...


@runtime_checkable
class HostService(Protocol):
    """An optional service the host starts/stops alongside its registry.

    A scheduler is the first implementation. The host calls ``start(self)``
    after its own setup and ``stop()`` during shutdown. Services are opt-in —
    the host is useful without any.
    """

    async def start(self, host: _SchedulerHost) -> None:
        """Begin the service, given the owning host (for submit/etc.)."""
        ...

    async def stop(self) -> None:
        """Cancel all background work and return promptly."""
        ...


class Scheduler:
    """Fires ``Job``s on a fixed cadence as a host service.

    Each job runs in its own ``asyncio.Task``: ``while not stopped: sleep;
    fire``. ``fire`` submits a synthetic turn to the host with the job's source
    and awaits its completion (so the host's ``max_active_runs`` cap naturally
    serializes overlapping fires across jobs).

    With a ``state_store`` the cron jobs persist to
    ``~/.sake/projects/<encoded-workspace>/scheduler_state.json``, so a restart
    resumes at the stored ``next_due_at`` and applies ``misfire_policy`` to
    whatever came due while the host was down.
    """

    def __init__(
        self,
        jobs: list[Job],
        *,
        turn_runner_factory: Callable[[Job], TurnRunner] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        should_fire: Callable[[Job], bool] | None = None,
        state_store: SchedulerStateStore | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._jobs = jobs
        # If None, start() resolves a default factory against the host that
        # opens the job's session and runs ``submit_user``. Tests inject one.
        self._turn_runner_factory = turn_runner_factory
        self._sleep = sleep
        # Optional gate: if it returns False for a job at tick time, the tick
        # is a no-op (no submit). A heartbeat uses this to stay quiet when the
        # session is idle (no active goal, no open tasks) — the composition root
        # supplies the predicate; the scheduler itself stays session-state-free.
        # Default None means always fire (the interval semantics).
        self._should_fire = should_fire
        self._state_store = state_store
        self._now = now or _utcnow
        self._cron_exprs: dict[str, CronExpression] = {}
        self._host: _SchedulerHost | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._stopped = asyncio.Event()
        self._started = False

    async def start(self, host: _SchedulerHost) -> None:
        """Launch one task per job; a second start is a no-op."""
        if self._started:
            return
        self._started = True
        self._host = host
        if self._turn_runner_factory is None:
            self._turn_runner_factory = _session_runner_factory(host)
        self._cron_exprs = {
            job.name: CronExpression.parse(job.cron or "")
            for job in self._jobs
            if job.trigger == "cron"
        }
        if self._state_store is not None:
            await self._state_store.load()
        self._stopped.clear()
        for job in self._jobs:
            runner = self._run_cron if job.trigger == "cron" else self._run_job
            self._tasks.append(asyncio.create_task(runner(job)))

    async def stop(self) -> None:
        """Signal all job loops to stop and await their teardown."""
        self._started = False
        self._stopped.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def _run_job(self, job: Job) -> None:
        """One job's tick loop. Runs until ``stop()`` cancels it."""
        try:
            while not self._stopped.is_set():
                await self._sleep(job.interval_seconds)
                if self._stopped.is_set():
                    return
                # heartbeat: skip the tick when the gate says the session is
                # idle. interval: no gate → always fire.
                if self._should_fire is not None and not self._should_fire(job):
                    continue
                await self._fire(job)
        except asyncio.CancelledError:
            # Normal shutdown path — stop() cancels every task.
            raise

    async def _run_cron(self, job: Job) -> None:
        """One cron job's tick loop: sleep to the due time, then fire once."""
        expr = self._cron_exprs[job.name]
        while not self._stopped.is_set():
            due = self._cron_due(job, expr)
            await self._sleep(max(0.0, (due - self._now()).total_seconds()))
            if self._stopped.is_set():
                return
            if self._should_fire is not None and not self._should_fire(job):
                await self._advance(job, expr, due, fired=False)
                continue
            await self._fire(job)
            await self._advance(job, expr, self._now(), fired=True)

    def _cron_due(self, job: Job, expr: CronExpression) -> datetime:
        """The instant to wait for; a slot missed while down follows policy."""
        now = self._now()
        state = self._state_store.states.get(job.name) if self._state_store else None
        due = state.next_due_at if state is not None else None
        if due is None:
            return expr.next_fire(now)
        if due > now:
            return due
        last_fired = state.last_fired_at if state is not None else None
        caught_up = last_fired is None or last_fired < due
        if job.misfire_policy == "fire_once" and caught_up:
            return now
        return expr.next_fire(now)

    async def _advance(
        self, job: Job, expr: CronExpression, at: datetime, *, fired: bool
    ) -> None:
        """Persist one slot as consumed, so a restart never replays it."""
        if self._state_store is None:
            return
        state = self._state_store.states.get(job.name) or JobState()
        self._state_store.states[job.name] = JobState(
            last_fired_at=at if fired else state.last_fired_at,
            next_due_at=expr.next_fire(at),
        )
        await self._state_store.save()

    async def _fire(self, job: Job) -> None:
        """Submit one synthetic turn for ``job`` and await its result."""
        if self._host is None or self._turn_runner_factory is None:
            # not started, or stopped mid-fire
            return
        # Each job gets its own turn runner (closes over the job's prompt/session
        # resolution) — the composition root builds it; the scheduler is
        # session-state-free.
        submission = await self._host.submit(
            job.session_id,
            job.prompt,
            on_turn=self._turn_runner_factory(job),
            source=job.source,
        )
        # Await so the host's global active-run cap serializes overlapping
        # fires (a held slot is released before the next tick). A fire error
        # is logged, not raised — one bad turn must not kill the job loop.
        try:
            await submission.wait()
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            if cur is not None and cur.cancelling() > 0:
                raise
            log.info("scheduler job %s fire cancelled", job.name)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("scheduler job %s fire failed: %s", job.name, exc)


def _session_runner_factory(host: _SchedulerHost) -> Callable[[Job], TurnRunner]:
    """Build a per-job ``turn_runner`` that resolves the session via the host.

    Each job's runner opens its session_id through the host (create-if-missing
    on a cache miss, like any submit) and runs one bounded agent loop turn via
    the harness ``submit_user``. The runner is session-state-free at the
    scheduler level — the host + harness own the session and loop.
    """

    def factory(job: Job) -> TurnRunner:
        async def runner(ctx: HostTurnContext) -> HostTurnResult | None:
            if ctx.decision is not AdmissionDecision.PROCESS:
                return None
            session = host.open_session(job.session_id)
            loop_result = await session.submit_user(job.prompt)
            return HostTurnResult(loop_result=loop_result)

        return runner

    return factory


def build_scheduler_service(
    jobs: list[Job],
    *,
    should_fire: Callable[[Job], bool] | None = None,
) -> Scheduler | None:
    """Build a ``Scheduler`` service from configured jobs, or None if empty.

    Returns ``None`` when ``jobs`` is empty — the scheduler is opt-in (default
    OFF; per ``agent-host.md`` it lands once "one real time-driven workflow
    exists"). The turn-runner factory is wired in ``start()`` once the host is
    known (the ``HostService`` contract), so callers don't pass it here.
    """
    if not jobs:
        return None
    # turn_runner_factory is resolved against the host in start(); None here.
    return Scheduler(jobs, should_fire=should_fire)  # type: ignore[arg-type]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class _JobConfigLike(Protocol):
    """Duck-typed config object readable by ``job_from_config``.

    Matches ``sake.config.JobConfig`` structurally; the host layer never
    imports ``sake.config`` directly (composition root passes the config in).
    """

    @property
    def name(self) -> str: ...

    @property
    def session_id(self) -> str: ...

    @property
    def prompt(self) -> str: ...

    @property
    def trigger(self) -> JobTrigger: ...

    @property
    def interval_seconds(self) -> float: ...

    @property
    def source(self) -> str: ...


def job_from_config(cfg: _JobConfigLike) -> Job:
    """Convert a duck-typed config object into a ``Job``.

    The ``source`` string (e.g. ``"heartbeat"``) is converted via
    ``Source(cfg.source)``; unknown values raise ``ValueError``.
    """
    return Job(
        name=cfg.name,
        session_id=cfg.session_id,
        prompt=cfg.prompt,
        trigger=cfg.trigger,
        interval_seconds=cfg.interval_seconds,
        source=Source(cfg.source),
        cron=getattr(cfg, "cron", None),
        misfire_policy=getattr(cfg, "misfire_policy", "skip"),
    )


class _GoalLike(Protocol):
    """Minimal goal slice needed by the heartbeat gate."""

    @property
    def status(self) -> str: ...


class _TasksLike(Protocol):
    """Minimal tasks slice needed by the heartbeat gate."""

    # ``Sequence`` (not ``list``) so a concrete ``list[Task]`` satisfies the
    # protocol — ``list`` is invariant, ``Sequence`` is covariant in its item.
    def open_tasks(self) -> Sequence[object]: ...


class _IdleSession(Protocol):
    """Session slice the heartbeat gate inspects for idle detection."""

    @property
    def goal(self) -> _GoalLike | None: ...

    @property
    def tasks(self) -> _TasksLike: ...


def make_heartbeat_gate(
    get_session: Callable[[str], _IdleSession | None],
) -> Callable[[Job], bool]:
    """Return a ``should_fire`` predicate for heartbeat idle-gating.

    The returned predicate fires only when the session is non-idle — defined as
    having an active goal (``goal.status == "active"``) OR at least one open
    task (``tasks.open_tasks()`` is non-empty).  Interval jobs bypass the gate
    entirely (always return ``True``).  A missing session (``get_session``
    returns ``None``) is treated as idle — no fire.
    """

    def should_fire(job: Job) -> bool:
        if job.trigger != "heartbeat":
            # Interval jobs are unconditionally gated-open.
            return True
        s = get_session(job.session_id)
        if s is None:
            return False
        active_goal = s.goal is not None and s.goal.status == "active"
        return active_goal or bool(s.tasks.open_tasks())

    return should_fire
