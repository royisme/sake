"""Host run-state machine — pure transitions, tape replay, and recovery.

Phase C-H3. The durable run lifecycle: a ``HostRunStatus`` state machine, a
typed ``HostStateError`` for invalid transitions, and an append-only
``host.run_state`` tape-event projection that recovers a deterministic snapshot
on load. See ``docs/tasks/roadmap/phase-c-h3-durable-run-lifecycle.md``.

This module covers the *pure* mechanism (no TUI/commands/host task ownership):
the transition table, idempotent controls, and tape replay. Host control
behavior (pause/resume/cancel against live tasks) lives in ``test_host.py``;
the ``/run`` command + statusline in ``test_app_runtime`` / ``test_statusbar``.
"""

import pytest

from sake.host.state import (
    HOST_RUN_STATE_EVENT,
    HostReason,
    HostRunStatus,
    HostStateError,
    project_run_state,
    transition,
    valid_transitions,
)

# --- RED 1: pure transition table -------------------------------------------


@pytest.mark.parametrize(
    "frm,to",
    [
        (HostRunStatus.IDLE, HostRunStatus.RUNNING),
        (HostRunStatus.RUNNING, HostRunStatus.RUNNING),
        (HostRunStatus.RUNNING, HostRunStatus.WAITING),
        (HostRunStatus.RUNNING, HostRunStatus.PAUSED),
        (HostRunStatus.RUNNING, HostRunStatus.COMPLETED),
        (HostRunStatus.RUNNING, HostRunStatus.FAILED),
        (HostRunStatus.RUNNING, HostRunStatus.CANCELLED),
        (HostRunStatus.WAITING, HostRunStatus.RUNNING),
        (HostRunStatus.WAITING, HostRunStatus.PAUSED),
        (HostRunStatus.WAITING, HostRunStatus.CANCELLED),
        (HostRunStatus.PAUSED, HostRunStatus.RUNNING),
        (HostRunStatus.PAUSED, HostRunStatus.CANCELLED),
        (HostRunStatus.COMPLETED, HostRunStatus.RUNNING),
        (HostRunStatus.FAILED, HostRunStatus.RUNNING),
        (HostRunStatus.FAILED, HostRunStatus.CANCELLED),
        (HostRunStatus.CANCELLED, HostRunStatus.RUNNING),
    ],
)
def test_valid_transition_returns_new_status(
    frm: HostRunStatus, to: HostRunStatus
) -> None:
    """Every documented edge is accepted and yields the target status."""
    assert transition(frm, to, reason=HostReason.USER_SUBMISSION) == to


@pytest.mark.parametrize(
    "frm,to",
    [
        # RUNNING -> RUNNING is the H4 next-cycle transition; other self-edges fail.
        (HostRunStatus.IDLE, HostRunStatus.IDLE),
        (HostRunStatus.IDLE, HostRunStatus.PAUSED),
        (HostRunStatus.IDLE, HostRunStatus.COMPLETED),
        (HostRunStatus.IDLE, HostRunStatus.WAITING),
        (HostRunStatus.IDLE, HostRunStatus.FAILED),
        (HostRunStatus.IDLE, HostRunStatus.CANCELLED),
        (HostRunStatus.WAITING, HostRunStatus.COMPLETED),
        (HostRunStatus.WAITING, HostRunStatus.FAILED),
        (HostRunStatus.PAUSED, HostRunStatus.WAITING),
        (HostRunStatus.PAUSED, HostRunStatus.COMPLETED),
        (HostRunStatus.PAUSED, HostRunStatus.FAILED),
        (HostRunStatus.COMPLETED, HostRunStatus.PAUSED),
        (HostRunStatus.COMPLETED, HostRunStatus.WAITING),
        (HostRunStatus.COMPLETED, HostRunStatus.FAILED),
        (HostRunStatus.COMPLETED, HostRunStatus.CANCELLED),
        (HostRunStatus.FAILED, HostRunStatus.PAUSED),
        (HostRunStatus.FAILED, HostRunStatus.WAITING),
        (HostRunStatus.FAILED, HostRunStatus.COMPLETED),
        (HostRunStatus.CANCELLED, HostRunStatus.PAUSED),
        (HostRunStatus.CANCELLED, HostRunStatus.WAITING),
        (HostRunStatus.CANCELLED, HostRunStatus.COMPLETED),
        (HostRunStatus.CANCELLED, HostRunStatus.FAILED),
    ],
)
def test_invalid_transition_raises_and_appends_nothing(
    frm: HostRunStatus, to: HostRunStatus
) -> None:
    """Undocumented transitions raise HostStateError and append no event."""
    with pytest.raises(HostStateError):
        transition(frm, to, reason=HostReason.USER_SUBMISSION)


def test_valid_transitions_table_matches_spec() -> None:
    """The transition map mirrors the H3 spec's allowed-edges table exactly."""
    expected = {
        HostRunStatus.IDLE: {HostRunStatus.RUNNING},
        HostRunStatus.RUNNING: {
            HostRunStatus.RUNNING,
            HostRunStatus.WAITING,
            HostRunStatus.PAUSED,
            HostRunStatus.COMPLETED,
            HostRunStatus.FAILED,
            HostRunStatus.CANCELLED,
        },
        HostRunStatus.WAITING: {
            HostRunStatus.RUNNING,
            HostRunStatus.PAUSED,
            HostRunStatus.CANCELLED,
        },
        HostRunStatus.PAUSED: {HostRunStatus.RUNNING, HostRunStatus.CANCELLED},
        HostRunStatus.COMPLETED: {HostRunStatus.RUNNING},
        HostRunStatus.FAILED: {HostRunStatus.RUNNING, HostRunStatus.CANCELLED},
        HostRunStatus.CANCELLED: {HostRunStatus.RUNNING},
    }
    assert valid_transitions() == expected


# --- RED 2: tape replay + recovery ------------------------------------------


def _run_event(
    status: HostRunStatus,
    reason: HostReason | str = HostReason.USER_SUBMISSION,
    *,
    cycle: int = 1,
    max_cycles: int = 6,
    entry_id: int | None = None,
    task_id: str | None = None,
) -> dict:
    """One ``host.run_state`` event payload as it appears on the tape."""
    return {
        "type": HOST_RUN_STATE_EVENT,
        "data": {
            "status": status.value,
            "reason": reason.value if isinstance(reason, HostReason) else str(reason),
            "cycle": cycle,
            "max_cycles": max_cycles,
            "started_entry_id": entry_id,
            "current_task_id": task_id,
        },
    }


def test_legacy_tape_with_no_run_event_projects_idle() -> None:
    """A session JSONL that predates host run events → IDLE."""
    events = [
        {"type": "user_message", "data": {"content": "hi"}},
        {"type": "turn.admission", "data": {"decision": "process"}},
    ]
    recovery = project_run_state(events)
    assert recovery.snapshot.status is HostRunStatus.IDLE
    assert recovery.snapshot.reason is None
    assert recovery.correction is None  # nothing to fix


def test_event_sequence_projects_latest_state() -> None:
    """The latest valid host.run_state event wins; earlier ones are shadowed."""
    events = [
        _run_event(HostRunStatus.IDLE),  # stray/legacy ignored at projection
        _run_event(HostRunStatus.RUNNING, HostReason.USER_SUBMISSION),
        _run_event(HostRunStatus.COMPLETED, HostReason.NORMAL_COMPLETION),
    ]
    recovery = project_run_state(events)
    assert recovery.snapshot.status is HostRunStatus.COMPLETED
    assert recovery.snapshot.reason == HostReason.NORMAL_COMPLETION.value


def test_unknown_event_status_is_ignored_safely() -> None:
    """An event whose status value is unknown is skipped, not an error."""
    events = [
        _run_event(HostRunStatus.RUNNING),
        {"type": HOST_RUN_STATE_EVENT, "data": {"status": "teleported"}},
        _run_event(HostRunStatus.PAUSED, HostReason.INTERRUPTED),
    ]
    recovery = project_run_state(events)
    assert recovery.snapshot.status is HostRunStatus.PAUSED


def test_terminal_state_survives_reload_without_correction() -> None:
    """COMPLETED/FAILED/CANCELLED are terminal: reload keeps them, no correction."""
    for terminal, reason in (
        (HostRunStatus.COMPLETED, HostReason.NORMAL_COMPLETION),
        (HostRunStatus.FAILED, HostReason.PROVIDER_ERROR),
        (HostRunStatus.CANCELLED, HostReason.USER_CANCEL),
    ):
        recovery = project_run_state([_run_event(terminal, reason)])
        assert recovery.snapshot.status is terminal
        assert recovery.correction is None


def test_running_reload_becomes_paused_interrupted_with_one_correction() -> None:
    """A RUNNING state from a previous process → PAUSED/interrupted, once."""
    recovery = project_run_state([_run_event(HostRunStatus.RUNNING)])
    assert recovery.snapshot.status is HostRunStatus.PAUSED
    assert recovery.snapshot.reason == HostReason.INTERRUPTED.value
    # The correction is exactly the event to append once (additive).
    assert recovery.correction is not None
    assert recovery.correction["data"]["status"] == HostRunStatus.PAUSED.value
    assert recovery.correction["data"]["reason"] == HostReason.INTERRUPTED.value


def test_waiting_reload_also_corrects_to_paused_interrupted() -> None:
    """WAITING from a previous process is also non-resumable → PAUSED/interrupted."""
    recovery = project_run_state(
        [_run_event(HostRunStatus.WAITING, HostReason.OWNER_INPUT)]
    )
    assert recovery.snapshot.status is HostRunStatus.PAUSED
    assert recovery.snapshot.reason == HostReason.INTERRUPTED.value
    assert recovery.correction is not None


def test_corrected_tape_appends_no_second_correction() -> None:
    """Once the interrupted-correction is on the tape, reload is stable."""
    events = [
        _run_event(HostRunStatus.RUNNING),
        _run_event(HostRunStatus.PAUSED, HostReason.INTERRUPTED),
    ]
    recovery = project_run_state(events)
    assert recovery.snapshot.status is HostRunStatus.PAUSED
    assert recovery.correction is None  # already corrected — do not re-correct


def test_recovery_preserves_cycle_and_task_metadata() -> None:
    """The snapshot carries cycle/max_cycles/started_entry_id/current_task_id."""
    events = [
        _run_event(
            HostRunStatus.RUNNING,
            HostReason.USER_SUBMISSION,
            cycle=2,
            max_cycles=6,
            entry_id=184,
            task_id="T2",
        ),
    ]
    recovery = project_run_state(events)
    snap = recovery.snapshot
    assert snap.cycle == 2
    assert snap.max_cycles == 6
    assert snap.started_entry_id == 184
    assert snap.current_task_id == "T2"
    # updated_at comes from the tape entry's created_at, not duplicated in data.
    assert "updated_at" not in events[0]["data"]


def test_unknown_additive_event_fields_ignored() -> None:
    """Future-safe: extra data fields the projection doesn't know are ignored."""
    events = [
        _run_event(HostRunStatus.COMPLETED, HostReason.NORMAL_COMPLETION),
    ]
    events[0]["data"]["future_field"] = "ignored"
    recovery = project_run_state(events)
    assert recovery.snapshot.status is HostRunStatus.COMPLETED
    assert recovery.correction is None  # terminal survives reload


# --- Recovery type ----------------------------------------------------------


def test_snapshot_recovery_is_frozen_dataclass() -> None:
    """SnapshotRecovery is immutable: callers can't mutate the projection."""
    recovery = project_run_state([_run_event(HostRunStatus.RUNNING)])
    with pytest.raises((AttributeError, Exception)):
        recovery.snapshot = None  # type: ignore[misc]


def test_snapshot_carries_session_id_and_queue_depth_overlay() -> None:
    """project_run_state does not know live queue depth — caller overlays it."""
    recovery = project_run_state([_run_event(HostRunStatus.RUNNING)], session_id="s1")
    assert recovery.snapshot.session_id == "s1"
    # queue_depth is live state; the projection leaves it at the default 0 for
    # the caller (host.snapshot) to overlay the real depth.
    assert recovery.snapshot.queue_depth == 0
