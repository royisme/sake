"""Run-summary text for the sidebar."""

from sake.host import HostRunSnapshot, HostRunStatus
from sake.host.state import HostReason


def run_summary_wanted(snapshot: HostRunSnapshot) -> bool:
    """True when the run carries supervisory state worth a sidebar panel."""
    if snapshot.status in (
        HostRunStatus.PAUSED,
        HostRunStatus.WAITING,
        HostRunStatus.FAILED,
        HostRunStatus.CANCELLED,
    ):
        return True
    return snapshot.status is HostRunStatus.RUNNING and (
        snapshot.max_cycles > 1
        or snapshot.queue_depth > 0
        or bool(snapshot.current_task_id)
        or snapshot.reason not in (None, "", HostReason.USER_SUBMISSION)
    )


def render_run_summary(snapshot: HostRunSnapshot) -> str:
    """Render the active session's compact run-control summary."""
    parts = [snapshot.status.value]
    if snapshot.max_cycles:
        parts.append(f"{snapshot.cycle}/{snapshot.max_cycles}")
    if snapshot.queue_depth:
        parts.append(f"queue {snapshot.queue_depth}")
    if snapshot.current_task_id:
        parts.append(snapshot.current_task_id)
    if snapshot.reason:
        parts.append(snapshot.reason)
    return " · ".join(parts)
