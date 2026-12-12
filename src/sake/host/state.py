"""Host run-state machine, typed errors, and the durable run-state projection.

Phase C-H3. Pure mechanism — no asyncio, no TUI, no host task ownership. The
``AgentHost`` (``runtime.py``) and the ``/run`` command (``app/commands``) build
on this; the projection recovers a deterministic ``HostRunSnapshot`` from the
session tape without a second state file.

See ``docs/design/agent-host.md`` (Run-State Persistence, State Machine) and
``docs/tasks/roadmap/phase-c-h3-durable-run-lifecycle.md``.

Persistence shape: one ``TapeEntryKind.EVENT`` with ``type="host.run_state"`` per
successful transition. ``updated_at`` is read from the tape entry's
``created_at`` (the host layers that on at snapshot time), not duplicated inside
``data``; ``project_run_state`` therefore leaves ``updated_at`` at its default
and the host overlays the real ``created_at`` when producing the live snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from sake.host.types import HostRunSnapshot, HostRunStatus

# Re-exported so callers can import the full H3 state surface from one module.
__all__ = [
    "HOST_RUN_STATE_EVENT",
    "HostReason",
    "HostRunSnapshot",
    "HostRunStatus",
    "HostStateError",
    "SnapshotRecovery",
    "project_run_state",
    "transition",
    "valid_transitions",
]

# Tape-event type marker for host run-state transitions (additive; old tapes
# that predate host events simply have none and project to IDLE).
HOST_RUN_STATE_EVENT = "host.run_state"

# Statuses that survive a process restart as-is (no interrupted correction).
_TERMINAL = frozenset(
    {HostRunStatus.COMPLETED, HostRunStatus.FAILED, HostRunStatus.CANCELLED}
)

# Statuses that are non-resumable across a restart: they imply in-flight work
# whose Python future no longer exists, so load corrects them to PAUSED once.
_NON_RESUMABLE = frozenset({HostRunStatus.RUNNING, HostRunStatus.WAITING})


class HostReason(StrEnum):
    """Free-form-but-stable reason identifiers carried on a run transition.

    Reasons are *not* statuses: they describe why a transition happened, so a
    snapshot can show ``paused · interrupted`` or ``failed · provider error``
    without inventing a status per cause. Add reasons only when a transition's
    cause needs to be observable; unknown reasons survive round-trip untouched.
    """

    USER_SUBMISSION = "user_submission"
    SWARM_WAKE = "swarm_wake"
    OWNER_INPUT = "owner_input"
    USER_PAUSE = "user_pause"
    INTERRUPTED = "interrupted"
    PROVIDER_ERROR = "provider_error"
    TIMEOUT = "timeout"
    CAPACITY_QUEUE = "capacity_queue"
    GOAL_CYCLE = "goal_cycle"
    GOAL_MET = "goal_met"
    GOAL_BLOCKED = "goal_blocked"
    GOAL_UNVERIFIED = "goal_unverified"
    GOAL_REACTION_BUDGET_EXHAUSTED = "goal_reaction_budget_exhausted"
    GOAL_CYCLE_BUDGET_EXHAUSTED = "goal_cycle_budget_exhausted"
    CONTEXT_IRREDUCIBLE = "context_irreducible"
    TOOL_ERROR = "tool_error"
    USER_CANCEL = "user_cancel"
    SHUTDOWN_CANCEL = "shutdown_cancel"
    NORMAL_COMPLETION = "normal_completion"


class HostStateError(Exception):
    """Raised when a run-state transition is not in the valid-edge table."""


# Frozen transition map (spec §Valid transitions). Module-level so tests can
# assert the table mirrors the spec exactly.
_TRANSITIONS: dict[HostRunStatus, frozenset[HostRunStatus]] = {
    HostRunStatus.IDLE: frozenset({HostRunStatus.RUNNING}),
    HostRunStatus.RUNNING: frozenset(
        {
            HostRunStatus.RUNNING,
            HostRunStatus.WAITING,
            HostRunStatus.PAUSED,
            HostRunStatus.COMPLETED,
            HostRunStatus.FAILED,
            HostRunStatus.CANCELLED,
        }
    ),
    HostRunStatus.WAITING: frozenset(
        {HostRunStatus.RUNNING, HostRunStatus.PAUSED, HostRunStatus.CANCELLED}
    ),
    HostRunStatus.PAUSED: frozenset({HostRunStatus.RUNNING, HostRunStatus.CANCELLED}),
    HostRunStatus.COMPLETED: frozenset({HostRunStatus.RUNNING}),
    HostRunStatus.FAILED: frozenset({HostRunStatus.RUNNING, HostRunStatus.CANCELLED}),
    HostRunStatus.CANCELLED: frozenset({HostRunStatus.RUNNING}),
}


def valid_transitions() -> dict[HostRunStatus, set[HostRunStatus]]:
    """Return a copy of the transition table (for spec-equality assertions)."""
    return {frm: set(targets) for frm, targets in _TRANSITIONS.items()}


def transition(
    frm: HostRunStatus,
    to: HostRunStatus,
    *,
    reason: HostReason | str,
) -> HostRunStatus:
    """Validate ``frm → to`` against the table; return ``to`` or raise.

    ``reason`` is carried on the persisted event by the caller (the host), not
    by this pure function — it is accepted here so the call site documents intent
    and a future typed-reason check has a home. Self-transitions are not in the
    table; idempotent *controls* (pause-when-paused, cancel-when-cancelled) are
    handled at the host layer, which chooses not to call ``transition`` rather
    than treating them as edges.
    """
    if to in _TRANSITIONS.get(frm, frozenset()):
        return to
    msg = f"invalid host run-state transition: {frm.value} -> {to.value}"
    raise HostStateError(msg)


@dataclass(frozen=True)
class SnapshotRecovery:
    """Result of projecting a tape's host run-state events on load.

    ``snapshot`` is the deterministic projection (terminal preserved,
    non-resumable corrected to PAUSED/interrupted). ``correction`` is the single
    additive ``host.run_state`` event the host should append once when a
    non-resumable state was found — ``None`` when no correction is needed (idle,
    terminal, or already-corrected). Reopening a corrected tape yields
    ``correction is None``.
    """

    snapshot: HostRunSnapshot
    correction: dict | None = None


def project_run_state(
    events: list[dict],
    *,
    session_id: str = "",
) -> SnapshotRecovery:
    """Project the latest valid ``host.run_state`` event into a snapshot.

    Replay rules (spec §Persistence):
      1. scan in append order; ignore unrelated/unknown event types;
      2. ignore events whose status value is not a known ``HostRunStatus``;
      3. the last valid run event wins (no run event → IDLE);
      4. a non-resumable RUNNING/WAITING from a prior process → PAUSED/
         interrupted, with one correction event to append;
      5. once a PAUSED/interrupted correction is already on the tape, a reload
         finds PAUSED and appends no second correction.

    ``updated_at`` is intentionally left at the snapshot default; the host
    overlays the originating tape entry's ``created_at`` when building the live
    snapshot (it is not duplicated inside the event ``data``).
    """
    latest: dict | None = None
    for raw in events:
        if not isinstance(raw, dict):
            continue
        if raw.get("type") != HOST_RUN_STATE_EVENT:
            continue
        data = raw.get("data")
        if not isinstance(data, dict):
            continue
        status_value = data.get("status")
        try:
            status = HostRunStatus(status_value)  # type: ignore[arg-type]
        except ValueError:
            continue  # unknown future status — ignore safely
        latest = data
        _ = status  # validated; the last valid one wins below

    if latest is None:
        return SnapshotRecovery(
            HostRunSnapshot(session_id=session_id, status=HostRunStatus.IDLE)
        )

    final_status = HostRunStatus(latest["status"])
    reason = latest.get("reason")
    # If the latest event is itself the interrupted-correction (PAUSED/
    # interrupted), do not re-correct: reopening a corrected tape is stable.
    if final_status in _NON_RESUMABLE:
        snapshot = HostRunSnapshot(
            session_id=session_id,
            status=HostRunStatus.PAUSED,
            reason=HostReason.INTERRUPTED.value,
            cycle=int(latest.get("cycle", 0) or 0),
            max_cycles=int(latest.get("max_cycles", 0) or 0),
            started_entry_id=latest.get("started_entry_id"),
            current_task_id=latest.get("current_task_id"),
        )
        correction = _run_state_event(snapshot)
        return SnapshotRecovery(snapshot, correction)

    snapshot = HostRunSnapshot(
        session_id=session_id,
        status=final_status,
        reason=reason,
        cycle=int(latest.get("cycle", 0) or 0),
        max_cycles=int(latest.get("max_cycles", 0) or 0),
        started_entry_id=latest.get("started_entry_id"),
        current_task_id=latest.get("current_task_id"),
    )
    return SnapshotRecovery(snapshot)


def _run_state_event(snapshot: HostRunSnapshot) -> dict:
    """Build the additive ``host.run_state`` event payload for a snapshot."""
    return {
        "type": HOST_RUN_STATE_EVENT,
        "data": {
            "status": snapshot.status.value,
            "reason": snapshot.reason,
            "cycle": snapshot.cycle,
            "max_cycles": snapshot.max_cycles,
            "started_entry_id": snapshot.started_entry_id,
            "current_task_id": snapshot.current_task_id,
        },
    }
