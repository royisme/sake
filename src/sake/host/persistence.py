"""Host run-state persistence + projection helpers.

Phase C-H3. Split out of ``host/runtime.py`` to keep that module under the
500-line budget: this file owns the *tape-mediated* persistence concern (read
events from a session tape, write run-state transitions back to it). The
``AgentHost`` composes these helpers; it never inspects raw tape shapes itself.

The helpers are free functions, not methods, so they can be unit-tested without
spinning up a full host and the host can call them with whatever projection
storage it owns (a plain dict today).
"""

from __future__ import annotations

from typing import Any

from sake.host.state import (
    HOST_RUN_STATE_EVENT,
    HostReason,
    HostRunSnapshot,
    HostRunStatus,
    project_run_state,
    transition,
)

# ``session`` is duck-typed (``record.meta.id`` + ``session.tape.append_event``);
# typed ``Any`` so we avoid an ``AgentSession`` import cycle into ``agent.harness``.


def tape_run_events(tape: object) -> list[dict]:
    """Extract ``host.run_state`` event dicts from a session tape.

    Handles both a real ``FileTape`` (entries are ``TapeEntry`` models with
    ``.kind_value``/``.payload``) and a test-fake tape (a ``SimpleNamespace``
    whose ``.events`` holds raw ``{"type", "data"}`` dicts). Unknown shapes
    yield an empty list, projecting to IDLE.
    """
    if tape is None:
        return []
    entries = getattr(tape, "entries", None)
    if entries is not None:
        out: list[dict] = []
        for e in entries:
            if getattr(e, "kind_value", "") != "event":
                continue
            payload = getattr(e, "payload", None) or {}
            if payload.get("type") != HOST_RUN_STATE_EVENT:
                continue
            out.append({"type": payload.get("type"), "data": payload.get("data", {})})
        return out
    raw = getattr(tape, "events", None)
    if raw is None:
        return []
    return [
        {"type": e.get("type"), "data": e.get("data", {})}
        for e in raw
        if isinstance(e, dict) and e.get("type") == HOST_RUN_STATE_EVENT
    ]


def append_run_state(session: Any, data: dict) -> None:
    """Persist one ``host.run_state`` event on the session tape (if supported)."""
    tape = getattr(session.session, "tape", None)
    if tape is not None and hasattr(tape, "append_event"):
        tape.append_event(HOST_RUN_STATE_EVENT, data)


def init_projection(session: Any, snapshots: dict[str, HostRunSnapshot]) -> None:
    """Initialize ``snapshots[sid]`` from the session tape; apply one correction.

    A non-resumable ``RUNNING``/``WAITING`` from a previous process is
    corrected to ``PAUSED``/``interrupted`` exactly once — the correction event
    is appended here so a reload finds ``PAUSED`` and does not re-correct.
    """
    sid = session.record.meta.id  # type: ignore[attr-defined]
    tape = getattr(session.session, "tape", None)
    events = tape_run_events(tape)
    recovery = project_run_state(events, session_id=sid)
    snapshots[sid] = recovery.snapshot
    if recovery.correction is not None:
        append_run_state(session, recovery.correction["data"])


def record_transition(
    session: Any,
    snapshots: dict[str, HostRunSnapshot],
    to: HostRunStatus,
    *,
    reason: HostReason | str,
    cycle: int | None = None,
    max_cycles: int | None = None,
) -> None:
    """Validate + persist a transition and update the projection.

    Invalid transitions raise ``HostStateError`` and append nothing. The
    snapshot's ``cycle``/``max_cycles``/task metadata carry forward from the
    prior projection unless overridden. ``updated_at`` comes from the tape
    entry's ``created_at`` (set by append), not duplicated inside ``data``.
    """
    sid = session.record.meta.id  # type: ignore[attr-defined]
    prior = snapshots.get(
        sid, HostRunSnapshot(session_id=sid, status=HostRunStatus.IDLE)
    )
    transition(prior.status, to, reason=reason)
    snap = HostRunSnapshot(
        session_id=sid,
        status=to,
        reason=reason.value if isinstance(reason, HostReason) else str(reason),
        cycle=prior.cycle if cycle is None else cycle,
        max_cycles=prior.max_cycles if max_cycles is None else max_cycles,
        started_entry_id=prior.started_entry_id,
        current_task_id=prior.current_task_id,
    )
    append_run_state(
        session,
        {
            "status": snap.status.value,
            "reason": snap.reason,
            "cycle": snap.cycle,
            "max_cycles": snap.max_cycles,
            "started_entry_id": snap.started_entry_id,
            "current_task_id": snap.current_task_id,
        },
    )
    snapshots[sid] = snap


__all__ = [
    "append_run_state",
    "init_projection",
    "record_transition",
    "tape_run_events",
]
