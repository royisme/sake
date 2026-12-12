"""Snapshot projection: durable run state overlaid with live task state.

Extracted from ``runtime.py`` so the host stays under its module line budget.
This is a pure function over the host's projection map plus live-task and
capacity-queue lookups — it holds no state of its own.

Layering: imports only ``host.state`` (the contract types). It must never import
``sake.app``/``sake.server`` — the host is application-neutral.
"""

from __future__ import annotations

from sake.host.state import HostReason, HostRunSnapshot, HostRunStatus


def project_snapshot(
    session_id: str,
    durable: HostRunSnapshot,
    *,
    has_active_task: bool,
    queued_at_capacity: bool,
) -> HostRunSnapshot:
    """Overlay live task/capacity state onto the durable projection.

    Args:
        session_id: the session being projected.
        durable: the last-persisted ``HostRunSnapshot`` (or IDLE default).
        has_active_task: True when a non-done host task exists for the session.
        queued_at_capacity: True when the session's PROCESS turn is blocked
            waiting for a global capacity slot (C-R Slice 2).

    Returns:
        The effective snapshot. ``queued_at_capacity`` wins (PAUSED/
        capacity_queue); otherwise an active task overlays RUNNING when the
        durable projection has not landed there yet.
    """
    # C-R Slice 2: a turn waiting at global capacity is PAUSED/capacity_queue,
    # NOT RUNNING — even though a non-done host task exists. Wins over the
    # RUNNING overlay.
    if queued_at_capacity and has_active_task:
        return HostRunSnapshot(
            session_id=session_id,
            status=HostRunStatus.PAUSED,
            reason=HostReason.CAPACITY_QUEUE,
            cycle=durable.cycle,
            max_cycles=durable.max_cycles,
            started_entry_id=durable.started_entry_id,
            current_task_id=durable.current_task_id,
        )
    # If a host task is in flight, the session is RUNNING regardless of the
    # projection's last-persisted status (it has not landed yet).
    if has_active_task and durable.status is not HostRunStatus.RUNNING:
        return HostRunSnapshot(
            session_id=session_id,
            status=HostRunStatus.RUNNING,
            reason=durable.reason,
            cycle=durable.cycle,
            max_cycles=durable.max_cycles,
            started_entry_id=durable.started_entry_id,
            current_task_id=durable.current_task_id,
        )
    return durable
