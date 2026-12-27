"""AgentHost — process-lifetime session/run owner shared by TUI and server.

Delegates lifecycle transitions to ``host/lifecycle.py`` and teardown/drain/sweep
to ``host/control_ops.py``; never imports ``sake.app`` or ``sake.server``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sake.agent.harness import (
    AgentSession,
    BusyMode,
    PoppedQueueItem,
    TurnAdmission,
    TurnManager,
)
from sake.agent.harness.run_flow import UNATTENDED_TURN
from sake.agent.runtime.stream import StreamSink
from sake.host.control import ControlIntent
from sake.host.control_ops import (
    finalize_turn,
    run_cancel,
    run_pause,
    run_resume,
    run_turn_body,
    sweep_idle,
)
from sake.host.lifecycle import HostLifecycle, run_start, run_stop
from sake.host.persistence import init_projection
from sake.host.scheduler import HostService
from sake.host.snapshot import project_snapshot
from sake.host.state import HostRunSnapshot, HostRunStatus
from sake.host.turn import launch_turn
from sake.host.types import (
    HostConfig,
    HostSubmission,
    HostTurnContext,
    HostTurnResult,
    Source,
)
from sake.provider.types import ImageAttachment
from sake.session import FileTapeStore, SessionMeta

# Mirrors ``server.session.SessionFactory``: workspace plus keyword overrides
# (``store``, ``provider``, ``ask_user``, ``session_id``). The host never
# resolves it via a lazy ``sake.app`` import.
SessionFactory = Callable[..., AgentSession]


class HostStoppingError(RuntimeError):
    """Raised when a submission arrives while the host is draining toward stop."""


@dataclass
class AgentHost:
    """Process-local registry of sessions and TurnManagers + turn admission."""

    workspace: Path
    store: FileTapeStore
    session_factory: SessionFactory
    config: HostConfig = field(default_factory=HostConfig)
    provider: object | None = None  # ProviderClient; untyped to stay app-neutral
    ask_user: Callable | None = None
    services: list[HostService] = field(default_factory=list)
    _sessions: dict[str, AgentSession] = field(default_factory=dict)
    _managers: dict[str, TurnManager] = field(default_factory=dict)
    # The running PROCESS task per session. Every live turn task — including
    # busy submissions queued behind the running turn — lives in ``_all_tasks``
    # so cancellation reaches queued submissions too.
    _tasks: dict[str, asyncio.Task] = field(default_factory=dict)
    _all_tasks: dict[str, set[asyncio.Task]] = field(default_factory=dict)
    # cancel/pause intent, recorded before the in-flight task is cancelled
    # (the loop reports both as CANCELLED). See host/control.py.
    _control: ControlIntent = field(default_factory=ControlIntent)
    _run_snapshots: dict[str, HostRunSnapshot] = field(default_factory=dict)
    # A PROCESS turn holds one capacity slot across its whole run; busy
    # (FOLLOW_UP/STEER) turns consume no slot — they only acknowledge.
    _capacity: asyncio.Semaphore = field(init=False)
    # A sid waiting here projects PAUSED/capacity_queue, not RUNNING, even
    # though a non-done task exists (``agent-host.md`` §Submission And Queueing).
    _capacity_waiting: set[str] = field(default_factory=set)
    # Last activity per session for idle eviction — separate from
    # HostRunSnapshot.updated_at, which only advances on transitions.
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    _last_activity: dict[str, datetime] = field(default_factory=dict)
    # Per-process monotonic run generation, assigned when a PROCESS turn takes
    # ownership of a sid (including while capacity-queued). Busy ACKs never
    # create or replace it; it never resets on evict/reopen. Every state writer
    # verifies ``_active_generation`` via ``is_current`` before writing.
    _generations: dict[str, int] = field(default_factory=dict)
    _active_generation: dict[str, int] = field(default_factory=dict)
    # Linearizes ``submit`` against ``cancel``/``pause`` teardown.
    _admission_locks: dict[str, asyncio.Lock] = field(default_factory=dict)
    # Owner-scoped idle-eviction pins, ``sid -> owners``.
    _pins: dict[str, set[str]] = field(default_factory=dict)
    _stopping: bool = False
    _lifecycle: HostLifecycle = HostLifecycle.NEW
    _lifecycle_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Services whose ``start`` returned; only these are stopped by ``stop``.
    _started_services: list[HostService] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._capacity = asyncio.Semaphore(self.config.max_active_runs)

    @property
    def lifecycle_state(self) -> HostLifecycle:
        return self._lifecycle

    async def start(self) -> None:
        """Start the host and its services at most once (idempotent).

        Concurrent callers wait on the lifecycle lock; a partial-start failure
        rolls back the started services in reverse order and re-raises.
        """
        await run_start(self)

    async def stop(self) -> None:
        """Stop services, drain ALL live turns, close MCP fleets, exactly once.

        New submissions are rejected with ``HostStoppingError`` from the first
        call; later calls no-op (concurrent ones wait for the drain).
        """
        await run_stop(self)

    def begin_run(self, session_id: str) -> int:
        """Assign the next per-process generation to a PROCESS run.

        Called when a PROCESS admission takes ownership of ``session_id`` —
        including while it still waits for a capacity slot. Monotonic: never
        reset on evict/reopen. Clears stale control intents.
        """
        generation = self._generations.get(session_id, 0) + 1
        self._generations[session_id] = generation
        self._active_generation[session_id] = generation
        self._control.clear(session_id)
        return generation

    def is_current(self, session_id: str, generation: int | None) -> bool:
        """Whether ``generation`` is still the owning run for ``session_id``."""
        return generation is not None and (
            self._active_generation.get(session_id) == generation
        )

    def _admission(self, session_id: str) -> asyncio.Lock:
        return self._admission_locks.setdefault(session_id, asyncio.Lock())

    def pin_session(self, session_id: str, owner: str) -> None:
        """Pin ``session_id`` against idle eviction for ``owner`` (idempotent).

        The session stays pinned while at least one owner holds a pin.
        """
        self._pins.setdefault(session_id, set()).add(owner)

    def unpin_session(self, session_id: str, owner: str) -> None:
        """Drop ``owner``'s pin (absent owner = safe no-op).

        The session unpins only when no owner remains.
        """
        owners = self._pins.get(session_id)
        if owners is None:
            return
        owners.discard(owner)
        if not owners:
            self._pins.pop(session_id, None)

    def get_session(self, session_id: str) -> AgentSession | None:
        """Return the cached session for ``session_id``, or None if not loaded."""
        return self._sessions.get(session_id)

    def runtimes_on(self, session_id: str) -> list[AgentSession]:
        """Every loaded runtime driving ``session_id``, under any cache key.

        A headless chat keeps its own key after ``/new`` or ``/resume``.
        """
        return [s for s in self._sessions.values() if s.record.meta.id == session_id]

    def open_session(self, session_id: str | None = None) -> AgentSession:
        """Return the cached session, or build/load it once.

        ``None`` creates a new session. An explicit id returns the cached
        session, loads an existing JSONL, or — for an unknown id — creates the
        tape then builds. Repeated opens return the same in-process instance.
        """
        if session_id is None:
            session = self._build()
            self._cache(session)
            return session
        cached = self._sessions.get(session_id)
        if cached is not None:
            return cached
        try:
            session = self._build(session_id=session_id)
        except FileNotFoundError:
            self.store.create(
                cwd=self.workspace,
                session_id=session_id,
            )
            session = self._build(session_id=session_id)
        # One tape per session: a second copy would miss what the first records
        # and number its own entries alongside it.
        if live := self.runtimes_on(session_id):
            session.replace_record(live[0].record)
        self._cache(session)
        return session

    def list_sessions(self) -> list[SessionMeta]:
        """Return metadata for loaded sessions, newest-updated first."""
        metas = [s.record.meta for s in self._sessions.values()]
        return sorted(metas, key=lambda m: m.updated, reverse=True)

    def adopt(self, session: AgentSession) -> str:
        """Register an already-built session and its TurnManager with the host.

        For composition roots that build outside the host's factory. Returns
        the session id; idempotent for an already-loaded id.
        """
        sid = session.record.meta.id
        if sid not in self._sessions:
            self._cache(session)
        return sid

    def snapshot(self, session_id: str) -> HostRunSnapshot:
        """Project one session's durable run state, overlaid with live state.

        The durable projection is the source of truth; the only live overlay
        is a task actively running right now.
        """
        snap = self._run_snapshots.get(
            session_id,
            HostRunSnapshot(session_id=session_id, status=HostRunStatus.IDLE),
        )
        task = self._tasks.get(session_id)
        has_active_task = task is not None and not task.done()
        return project_snapshot(
            session_id,
            snap,
            has_active_task=has_active_task,
            queued_at_capacity=session_id in self._capacity_waiting,
        )

    def _manager_for(self, session_id: str) -> TurnManager:
        """Return the cached TurnManager for a loaded session (test seam)."""
        return self._managers[session_id]

    async def submit(
        self,
        session_id: str,
        text: str,
        *,
        images: Sequence[ImageAttachment] | None = None,
        on_turn: Callable[[HostTurnContext], Awaitable[HostTurnResult | None]],
        stream_sink: StreamSink | None = None,
        source: Source = Source.USER,
        busy_mode: BusyMode | None = None,
    ) -> HostSubmission:
        """Admit ``text`` and run the front-end turn body via ``TurnManager``.

        Non-blocking: returns a ``HostSubmission`` immediately. ``wait()``
        yields the turn's result for a PROCESS admission, or ``None`` for an
        acknowledged busy (FOLLOW_UP/STEER) turn.

        Linearized against ``cancel``/``pause`` teardown by the per-session
        admission lock; after ``stop()`` begins, submissions are rejected with
        ``HostStoppingError``.
        """
        if self._stopping:
            raise HostStoppingError(
                f"host is stopping; cannot submit to session {session_id!r}"
            )
        async with self._admission(session_id):
            await self._await_dying_tasks(session_id)
            if self._stopping:
                raise HostStoppingError(
                    f"host is stopping; cannot submit to session {session_id!r}"
                )
            # Load/rehydrate, refresh activity, THEN sweep — order matters so
            # this session is never swept.
            session = self.open_session(session_id)
            manager = self._managers[session_id]
            self._last_activity[session_id] = self.clock()
            sweep_idle(self)
            return await launch_turn(
                self,
                session,
                manager,
                session_id,
                text,
                on_turn,
                stream_sink,
                source,
                images=images,
                busy_mode=busy_mode,
            )

    async def _await_dying_tasks(self, session_id: str) -> None:
        # A cancelled task (user cancel/pause, or the turn timeout) still
        # holds the TurnManager lock through its teardown; admitting now would
        # misroute the submission as FOLLOW_UP onto the dying run's queue and
        # lose it. Wait for those tasks so the next admission sees a free
        # manager lock and starts a fresh PROCESS turn.
        while True:
            dying = [
                task
                for task in self._all_tasks.get(session_id, ())
                if not task.done() and task.cancelling()
            ]
            if not dying:
                return
            await asyncio.wait(dying)

    async def _run_turn_body(
        self,
        ctx: HostTurnContext,
        on_turn: Callable[[HostTurnContext], Awaitable[HostTurnResult | None]],
        admission: TurnAdmission,
        session: AgentSession,
        source: Source,
        is_current: Callable[[], bool] | None = None,
    ) -> HostTurnResult | None:
        token = UNATTENDED_TURN.set(source is not Source.USER)
        try:
            return await run_turn_body(
                self, ctx, on_turn, admission, session, source, is_current
            )
        finally:
            UNATTENDED_TURN.reset(token)

    def steer(self, session_id: str, text: str) -> None:
        """Queue a steering message for the next turn boundary."""
        self.open_session(session_id).steer(text)

    def follow_up(self, session_id: str, text: str) -> None:
        """Queue a follow-up message after the current run would stop."""
        self.open_session(session_id).follow_up(text)

    def pop_pending(
        self,
        session_id: str,
        *,
        expected_rev: int | None = None,
        expected_mode: BusyMode | None = None,
    ) -> PoppedQueueItem | None:
        """Pop the bottom displayed pending message if the queue is unchanged."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        return session.pop_pending(
            expected_rev=expected_rev, expected_mode=expected_mode
        )

    async def cancel(self, session_id: str) -> None:
        """Cancel the active run and await its teardown (see ``control_ops``)."""
        await run_cancel(self, session_id)

    async def pause(self, session_id: str) -> None:
        """Pause the active run (see ``control_ops``; idempotent)."""
        await run_pause(self, session_id)

    async def resume(
        self,
        session_id: str,
        *,
        on_turn: Callable[[HostTurnContext], Awaitable[HostTurnResult | None]],
        stream_sink: StreamSink | None = None,
    ) -> HostSubmission:
        """Resume a paused/failed run via one normal host submission.

        Idempotent rejection on an already-active state; after ``stop()``
        begins, raises ``HostStoppingError``.
        """
        if self._stopping:
            raise HostStoppingError(
                f"host is stopping; cannot resume session {session_id!r}"
            )
        return await run_resume(
            self, session_id, on_turn=on_turn, stream_sink=stream_sink
        )

    def _finalize_turn(
        self, session: AgentSession, generation: int | None = None
    ) -> None:
        """Persist the terminal transition after a PROCESS turn completes."""
        finalize_turn(self, session, generation)

    def _sweep_idle(self) -> None:
        """Drop idle, task-free, unpinned sessions (lazy; see ``control_ops``)."""
        sweep_idle(self)

    def _build(self, *, session_id: str | None = None) -> AgentSession:
        kwargs: dict[str, object] = {"store": self.store}
        if self.provider is not None:
            kwargs["provider"] = self.provider
        if self.ask_user is not None:
            kwargs["ask_user"] = self.ask_user
        if session_id is not None:
            kwargs["session_id"] = session_id
        return self.session_factory(self.workspace, **kwargs)

    def _cache(self, session: AgentSession) -> None:
        sid = session.record.meta.id
        self._sessions[sid] = session
        self._managers.setdefault(sid, TurnManager(session))
        # A non-resumable RUNNING/WAITING from a prior process is corrected to
        # PAUSED/interrupted once; the correction event makes a reload find
        # PAUSED and not re-correct.
        if sid not in self._run_snapshots:
            init_projection(session, self._run_snapshots)
        # A freshly-loaded session is never idle (so the first sweep does not
        # evict it before any submit).
        self._last_activity.setdefault(sid, self.clock())
