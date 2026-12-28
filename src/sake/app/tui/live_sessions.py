"""Bind one mounted TUI view to a host-managed session."""

from __future__ import annotations

from contextlib import suppress
from typing import Any

from textual.containers import VerticalScroll
from textual.css.query import NoMatches

from sake.agent.runtime.events import PromptSuggestion, RuntimeEvent
from sake.app.commands import SlashCommandRouter
from sake.app.tui import ui_sync
from sake.app.tui.tape_replay import replay_tape
from sake.host import HostRunSnapshot, HostRunStatus
from sake.session import SessionMeta

STATUS_GLYPHS = {
    HostRunStatus.RUNNING: "●",
    HostRunStatus.WAITING: "◐",
    HostRunStatus.PAUSED: "Ⅱ",
    HostRunStatus.COMPLETED: "✓",
    HostRunStatus.FAILED: "!",
    HostRunStatus.CANCELLED: "×",  # noqa: RUF001 - required status glyph
    HostRunStatus.IDLE: " ",
}


def render_session_row(
    meta: SessionMeta,
    snapshot: HostRunSnapshot | None,
    *,
    width: int = 72,
) -> str:
    """Render one compact live/saved session row."""
    status = snapshot.status if snapshot is not None else HostRunStatus.IDLE
    state = "" if status is HostRunStatus.IDLE else status.value
    cycle = (
        f" {snapshot.cycle}/{snapshot.max_cycles}"
        if snapshot is not None
        and status is HostRunStatus.RUNNING
        and snapshot.max_cycles
        else ""
    )
    row = (
        f"{STATUS_GLYPHS[status]} {meta.title}  {state}{cycle}  "
        f"updated {meta.updated:%H:%M}"
    ).rstrip()
    if width > 0 and len(row) > width:
        return row[: max(0, width - 1)].rstrip() + "…"
    return row


def _listener_target(app: Any) -> Any:
    controller = getattr(app, "controller", None)
    return controller if controller is not None else app


def _unbind_bus_listeners(target: Any) -> None:
    for unsub in list(getattr(target, "_runtime_bus_unsubs", ()) or ()):
        with suppress(Exception):
            unsub()
    target._runtime_bus_unsubs = []
    target._runtime_bus = None


def detach_runtime_listeners(app: Any, runtime: Any) -> None:
    """Detach stream, tool, and runtime event listeners from ``runtime``."""
    target = _listener_target(app)
    session = getattr(runtime, "session", None)
    if session is not None:
        on_stream = getattr(target, "_on_stream_event", None)
        sinks = getattr(session, "stream_sinks", None)
        if on_stream is not None and sinks is not None:
            with suppress(ValueError):
                sinks.remove(on_stream)
        on_tool = getattr(target, "_on_tool_event", None)
        tool_sinks = getattr(session, "tool_event_sinks", None)
        if on_tool is not None and tool_sinks is not None:
            with suppress(ValueError):
                tool_sinks.remove(on_tool)
    bus = getattr(session, "bus", None) if session is not None else None
    bound_bus = getattr(target, "_runtime_bus", None)
    if getattr(target, "_runtime_bus_unsubs", None) and (
        bound_bus is None
        or bus is None
        or bound_bus is bus
        or runtime is getattr(target, "runtime", None)
    ):
        _unbind_bus_listeners(target)


def attach_runtime_listeners(app: Any, runtime: Any = None) -> None:
    """Attach stream, tool, and runtime event listeners to ``runtime``."""
    target = _listener_target(app)
    if runtime is None:
        runtime = getattr(target, "runtime", None)
    session = getattr(runtime, "session", None)
    if session is None:
        return
    on_stream = getattr(target, "_on_stream_event", None)
    sinks = getattr(session, "stream_sinks", None)
    if on_stream is not None and sinks is not None and on_stream not in sinks:
        sinks.append(on_stream)
    on_tool = getattr(target, "_on_tool_event", None)
    tool_sinks = getattr(session, "tool_event_sinks", None)
    if on_tool is not None and tool_sinks is not None and on_tool not in tool_sinks:
        tool_sinks.append(on_tool)
    bus = getattr(session, "bus", None)
    if bus is None or getattr(target, "_runtime_bus", None) is bus:
        return
    _unbind_bus_listeners(target)
    on_runtime = getattr(target, "_on_runtime_event", None)
    on_suggestion = getattr(target, "_on_prompt_suggestion", None)
    unsubs: list[Any] = []
    if on_runtime is not None:
        unsubs.append(bus.subscribe(on_runtime, event_type=RuntimeEvent))
    if on_suggestion is not None:
        unsubs.append(bus.subscribe(on_suggestion, event_type=PromptSuggestion))
    if not unsubs:
        return
    target._runtime_bus_unsubs = unsubs
    target._runtime_bus = bus


async def replay_session(app: Any) -> None:
    """Render the active tape branch without invoking providers or tools."""
    async with app._transcript.replay_lock:
        await app._stop_stream()
        app._stop_spinner()
        transcript = app.query_one("#transcript", VerticalScroll)
        await transcript.remove_children()
        app._transcript.clear()
        await replay_tape(app)


async def switch_session(app: Any, session_id: str) -> None:
    """Rebind the single mounted transcript to one host session."""
    assert app.host is not None and app.runtime is not None
    if session_id == app.app.active_session_id:
        return
    old_runtime = app.runtime
    detach_runtime_listeners(app, old_runtime)
    runtime = app.host.open_session(session_id)
    attach_runtime_listeners(app, runtime)
    app.runtime = runtime
    app.app.active_session_id = session_id
    from sake.app.tui.turn_settlement import seed_success_dedup

    seed_success_dedup(app, session_id, runtime)
    app.turns = app.host._manager_for(session_id)
    app.router = SlashCommandRouter(
        runtime,
        app.ask_user,
        host=app.host,
        active_session_id=session_id,
        frontend="tui",
        picker=app.app.pick,
    )
    with suppress(NoMatches, AttributeError):
        dock = app._dock()
        dock.composer.suggestion = ""
        dock.sync_pending_from_runtime(runtime)
    _listener_target(app)._deferred_prompt_suggestion = None
    await replay_session(app)
    ui_sync.sync_chrome(app)
    app._refresh_goal_bar()
    app._refresh_task_tree()
    app.query_one("#transcript", VerticalScroll).anchor()


async def create_and_switch_session(app: Any) -> str:
    """Create a fresh host-managed session and bind the mounted TUI view to it."""
    assert app.host is not None
    new_runtime = app.host.open_session(None)
    new_id = new_runtime.record.meta.id
    await switch_session(app, new_id)
    return new_id


async def fork_and_switch_session(app: Any) -> str | None:
    """Fork the active tape into a new host-managed session and switch to it."""
    assert app.host is not None and app.runtime is not None
    forked = app.runtime.session.tape.fork().entries
    if not forked:
        return None
    old_title = app.runtime.record.meta.title or "session"
    record = app.runtime.store.create(
        cwd=app.runtime.workspace,
        profile=app.runtime.profile,
        model=app.runtime.model,
        title=f"Fork of {old_title}",
        entries=forked,
    )
    await switch_session(app, record.meta.id)
    return record.meta.id
