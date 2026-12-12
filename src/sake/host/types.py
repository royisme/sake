"""Host contracts: config, run status, snapshots, and submission result types.

These are the public application-neutral types consumed by front-ends (TUI,
server channels). The host itself lives in ``runtime.py``; see
``docs/design/agent-host.md``.

Phase C-H1 ships a minimal subset: the config, the status enum (IDLE/RUNNING
exercised; the rest are reserved for H3+), a thin snapshot, and the submission
handle. Continuation policy (H4), durable run-state projection (H3), and the
full state machine land in later phases — add fields only when a task requires
them.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from sake.agent.harness import AdmissionDecision


class HostRunStatus(StrEnum):
    """Run state of one session's active host-owned work.

    H1 only transitions between IDLE and RUNNING. The remaining members are
    part of the contract (``agent-host.md`` State Machine) and are exercised
    once H3 (durable run lifecycle) lands; do not remove them.
    """

    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Source(StrEnum):
    """Origin of one inbound turn (C-R Slice 1).

    Lives in the neutral host layer (imported by both ``server`` and ``host``;
    continuation stays duck-typed ``Any``, so it never imports server). The turn
    path gates reactions on it: a synthetic poke (cron/heartbeat/subagent/swarm) never
    launches an autonomous multi-cycle run. ``goal`` marks the host's own
    continuation turns so each cycle is observable on the tape. Defaults to
    ``user`` everywhere for back-compat (existing callers + the TUI unchanged).
    """

    USER = "user"
    CRON = "cron"
    HEARTBEAT = "heartbeat"
    SUBAGENT = "subagent"
    GOAL = "goal"
    SWARM = "swarm"


class HostConfig(BaseModel):
    """Process-level host tuning. H1 keeps the defaults; knobs are wired in H3+."""

    max_active_runs: int = Field(default=4, ge=1, le=32)
    max_goal_cycles: int = Field(default=6, ge=1, le=32)
    max_consecutive_cycle_failures: int = Field(default=3, ge=1, le=10)
    shutdown_grace_seconds: float = Field(default=10.0, ge=0.0, le=120.0)
    # C-R Slice 4: per-turn wall-clock budget. None = no timeout. On expiry the
    # turn ends PAUSED/timeout (non-terminal, resumable) — NOT FAILED.
    turn_timeout_seconds: float | None = Field(default=None, ge=0.0)
    # C-R Slice 4: drop a session from the in-memory registry once it has been
    # idle (no submit) this long; the next submit rehydrates from the tape.
    idle_evict_seconds: float = Field(default=3600.0, ge=0.0)


@dataclass(frozen=True)
class HostRunSnapshot:
    """Projection of one session's host run state.

    H1 reports IDLE/RUNNING with a null reason and zero cycle; H3 fills in the
    durable projection (reason, cycle, queue depth, task id, started entry id).
    """

    session_id: str
    status: HostRunStatus
    reason: str | None = None
    cycle: int = 0
    max_cycles: int = 0
    queue_depth: int = 0
    started_entry_id: int | None = None
    current_task_id: str | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class HostTurnResult:
    """Outcome of one host-owned turn: a loop result and/or a command result.

    ``command_result`` is opaque (duck-typed ``.message``/``.prompt``/
    ``.should_quit``); the concrete type lives in ``sake.app.commands``, which
    the host never imports.
    """

    loop_result: Any | None = None
    command_result: Any | None = None


# The front-end turn body injected into ``AgentHost.submit``. Keyed off the
# admission decision (PROCESS vs FOLLOW_UP/STEER) exactly like the harness
# ``TurnManager.handle`` contract. Returns the turn's result for a PROCESS turn
# (the host does not interpret loop vs. command output) or ``None`` for an
# acknowledged busy turn.
OnTurn = Callable[["HostTurnContext"], Awaitable["HostTurnResult | None"]]


@dataclass(frozen=True)
class HostTurnContext:
    """Admission handed to the front-end's ``on_turn`` body.

    Mirrors ``sake.agent.harness.TurnAdmission`` so the host is a thin composer
    over the harness rather than re-defining admission semantics.
    """

    session_id: str
    decision: AdmissionDecision
    queue_depth: int = 0
    # C-R Slice 1: origin of this turn, threaded from the front-end. Defaults to
    # ``user`` for back-compat. The host's own continuation turns set ``goal``.
    source: Source = Source.USER


class HostSubmission:
    """Handle returned by ``AgentHost.submit``.

    The turn runs as a background ``asyncio.Task`` owned by the host; ``wait()``
    awaits it. A PROCESS submission's task completes with the turn's
    ``HostTurnResult``; a busy submission (FOLLOW_UP/STEER) is acknowledged by
    the harness ``TurnManager`` without starting a second loop, so its task
    completes with ``None`` once the inflight turn admits it (the busy text was
    routed onto the running turn's queue). ``wait()`` is idempotent: awaiting an
    already-finished submission returns the stored result.
    """

    __slots__ = ("_task",)

    def __init__(self, task: asyncio.Task[HostTurnResult | None]) -> None:
        self._task = task

    @property
    def task(self) -> asyncio.Task[HostTurnResult | None]:
        """The host-owned task running this submission's turn."""
        return self._task

    @property
    def done(self) -> bool:
        """True once the submission's task has finished."""
        return self._task.done()

    async def wait(self) -> HostTurnResult | None:
        """Await the turn's result, or ``None`` for an acknowledged busy turn."""
        return await self._task


# Back-compat alias for any H1 caller that referenced the old factory form.
HostSubmissionFactory = Callable[[], Awaitable[HostTurnResult | None]]
