"""``/run`` — host-level run lifecycle control.

Phase C-H3 §Command Surface. ``/run`` operates on the host-level execution
lifecycle (pause/resume/cancel) of the active session, distinct from ``/goal``
which is the *goal* lifecycle. The handler reads host snapshots and calls
public host control methods; it never inspects task or worker internals.

Grammar (spec §Command Surface):

::

    /run                  show the active-session run snapshot
    /run pause            pause the active run
    /run resume           explicitly resume a paused/failed run
    /run cancel           cancel the active run

The router exposes ``host`` and ``active_session_id`` via constructor injection;
when either is missing (e.g. headless server-side router without host plumbing)
``/run`` reports that host controls are unavailable rather than crashing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from sake.app.commands.effects import ResumeRunEffect
from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter


_USAGE = (
    "Usage: /run [pause | resume | cancel]\n"
    "  /run         show the run snapshot\n"
    "  /run pause   pause the active run\n"
    "  /run resume  resume a paused/failed run\n"
    "  /run cancel  cancel the active run"
)


async def handle_run(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Handle ``/run`` and its pause/resume/cancel subcommands."""
    host: Any = router.host  # AgentHost; typed Any to avoid an import cycle
    sid = router.active_session_id
    if host is None or sid is None:
        return CommandResult(
            "/run is unavailable: this router is not connected to an AgentHost."
        )

    if not args:
        return CommandResult(_render_snapshot(host.snapshot(sid)))

    if args == ["pause"]:
        snap = host.snapshot(sid)
        if snap.status.value not in ("running", "waiting"):
            return CommandResult(f"Nothing to pause: run is {snap.status.value}.")
        await host.pause(sid)
        return CommandResult(_render_snapshot(host.snapshot(sid)))

    if args == ["cancel"]:
        snap = host.snapshot(sid)
        if snap.status.value in ("idle", "completed", "cancelled"):
            return CommandResult(f"Nothing to cancel: run is {snap.status.value}.")
        await host.cancel(sid)
        return CommandResult(_render_snapshot(host.snapshot(sid)))

    if args == ["resume"]:
        snap = host.snapshot(sid)
        if snap.status.value not in ("paused", "failed"):
            return CommandResult(f"Nothing to resume: run is {snap.status.value}.")
        if router.frontend in ("tui", "inline"):
            return CommandResult("", effect=ResumeRunEffect())
        return CommandResult(
            "Resume not yet wired from /run; submit any message to resume "
            "(host.resume requires a frontend on_turn body)."
        )

    return CommandResult(_USAGE)


def _render_snapshot(snap: Any) -> str:
    """Render one ``HostRunSnapshot`` as a compact status line."""
    status = getattr(snap, "status", None)
    if status is None:
        return "No run state."
    label = status.value
    reason = getattr(snap, "reason", None)
    cycle = getattr(snap, "cycle", 0)
    max_cycles = getattr(snap, "max_cycles", 0)
    parts = [cast(str, label)]
    if cycle and max_cycles:
        parts.append(f"cycle {cycle}/{max_cycles}")
    if reason:
        parts.append(reason)
    return " · ".join(parts)
