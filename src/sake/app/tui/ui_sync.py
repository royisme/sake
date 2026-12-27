"""Sync the session bar, dock, and status bar with turn state."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Coroutine
from typing import Any

from textual.css.query import NoMatches

from sake.app.tui import chrome, live_sessions
from sake.app.tui.pending_queue_bar import PendingQueueBar
from sake.app.tui.session_bar import SessionBar, build_session_bar_data
from sake.app.tui.statusbar import StatusBar, build_status_data
from sake.app.tui.tool_views import ToolCallView
from sake.app.tui.turn_state import StepState, TurnState
from sake.app.tui.turn_view import (
    ActivityGroupView,
    ThinkingBlock,
    TurnDivider,
    TurnHeader,
)
from sake.app.tui.views.dock import DockView

SHORTCUTS_HELP = (
    "Enter Send · Ctrl+J Newline · ↑/↓ Select block · Enter Expand/collapse · "
    "Ctrl+O Reasoning/output · Ctrl+B Background · Esc Esc Interrupt · "
    "Alt+R Retry · Alt+F Fix · F1 Help · "
    "Ctrl+P Switch model · Ctrl+D Quit · / Commands"
)

_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _spawn(coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    task = asyncio.get_running_loop().create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


BLOCK_TYPES = (ThinkingBlock, ActivityGroupView, ToolCallView)


def _transcript(app: Any) -> Any:
    return getattr(app, "_transcript", None)


def _state_machine(app: Any) -> Any:
    transcript = _transcript(app)
    if transcript is not None:
        return transcript.state_machine
    return getattr(app, "_state_machine", None)


def _active_session_id(app: Any) -> str | None:
    inner = getattr(app, "app", None)
    for candidate in (inner, app):
        if candidate is None or (candidate is app and inner is not None):
            continue
        value = getattr(candidate, "active_session_id", None)
        if value is not None:
            return str(value)
    return getattr(app, "active_session_id", None)


def _is_narrow(app: Any) -> bool:
    with contextlib.suppress(Exception):
        width = int(getattr(app.size, "width", 0) or 0)
        return 0 < width < chrome.NARROW_WIDTH
    return False


def _bind_job_listener(app: Any, runtime: Any) -> None:
    jm = getattr(runtime, "job_manager", None)
    add = getattr(jm, "add_listener", None)
    if jm is None or not callable(add):
        return
    if getattr(app, "_job_listener_manager", None) is jm:
        return
    prev = getattr(app, "_job_listener_manager", None)
    prev_cb = getattr(app, "_job_listener_cb", None)
    if prev is not None and prev_cb is not None:
        remove = getattr(prev, "remove_listener", None)
        if callable(remove):
            with contextlib.suppress(Exception):
                remove(prev_cb)

    def _on_job_change() -> None:
        with contextlib.suppress(Exception):
            sync_chrome(app)

    add(_on_job_change)
    app._job_listener_manager = jm
    app._job_listener_cb = _on_job_change


def finish_turn_chrome(app: Any) -> None:
    """Settle spinner, task tree and chrome in one frame once the host state landed."""
    with app.app.batch_update():
        app._stop_spinner()
        app._refresh_task_tree()
        sync_chrome(app)


def sync_chrome(app: Any) -> None:
    """Repaint the status bar, session bar, dock, and active turn header."""
    sm = _state_machine(app)
    runtime = getattr(app, "runtime", None)
    transcript = _transcript(app)
    ctx_pct: float | None = None
    if runtime is not None:
        session = getattr(runtime, "session", None)
        if getattr(session, "bus", None) is not None:
            live_sessions.attach_runtime_listeners(app, runtime)
        _bind_job_listener(app, runtime)
        turn = getattr(sm, "current_turn", None) if sm is not None else None
        elapsed = (
            max(0.0, time.monotonic() - turn.started_at)
            if turn is not None and turn.started_at
            else None
        )
        errors = 0
        if sm is not None:
            errors = sum(
                1
                for record in [*sm.history, sm.current_turn]
                if record is not None
                for step in record.steps
                if step.state is StepState.FAILED
            )
        with contextlib.suppress(Exception):
            data = build_status_data(
                runtime,
                host=getattr(app, "host", None),
                active_session_id=_active_session_id(app),
                turn_state=sm.state.value if sm is not None else "idle",
                state_elapsed_s=elapsed,
                error_count=errors,
            )
            ctx_pct = data.ctx_pct
            if sm is not None:
                sm.set_context_usage(ctx_pct)
            with contextlib.suppress(NoMatches):
                status = app.query_one("#status-line", StatusBar)
                status.update(data)
            with contextlib.suppress(NoMatches):
                bar = app.query_one("#session-bar", SessionBar)
                bar.update_data(
                    build_session_bar_data(
                        runtime,
                        turn_number=sm.turn_count if sm is not None else 0,
                    )
                )
    if sm is not None:
        with contextlib.suppress(NoMatches, Exception):
            app.query_one("#dock", DockView).apply_turn_state(
                sm.state.value,
                context_warn=sm.context_warn,
                ctx_pct=ctx_pct,
                narrow=_is_narrow(app),
            )
        with contextlib.suppress(Exception):
            osc = getattr(getattr(app, "app", app), "_osc_status", None)
            if osc is not None:
                driver = getattr(getattr(app, "app", app), "_driver", None)
                osc.emit(sm.state.value, driver=driver)
    header = getattr(transcript, "active_turn_header", None) if transcript else None
    turn = getattr(sm, "current_turn", None) if sm is not None else None
    if header is not None and turn is not None:
        with contextlib.suppress(Exception):
            header.update_turn(turn)


def selectable_blocks(app: Any) -> list[Any]:
    """Return focusable transcript blocks in DOM order."""
    blocks: list[Any] = []
    with contextlib.suppress(NoMatches, Exception):
        transcript_widget = app.query_one("#transcript")
        blocks = [w for w in transcript_widget.query("*") if isinstance(w, BLOCK_TYPES)]
    if blocks:
        return blocks
    for block_type in BLOCK_TYPES:
        with contextlib.suppress(NoMatches, Exception):
            blocks.extend(app.query(block_type))
    return blocks


def enter_block_selection(app: Any, *, prefer_first_tool: bool = False) -> bool:
    """Focus a transcript block and switch to transcript focus mode."""
    blocks = selectable_blocks(app)
    if not blocks:
        return False
    target: Any = blocks[-1]
    if prefer_first_tool:
        target = next((b for b in blocks if isinstance(b, ToolCallView)), blocks[0])
    with contextlib.suppress(Exception):
        target.focus()
    return True


def move_block_focus(app: Any, direction: str) -> None:
    """Move focus up/down across selectable blocks."""
    blocks = selectable_blocks(app)
    if not blocks:
        return
    focused = getattr(app, "focused", None)
    candidates: list[Any] = blocks
    if isinstance(focused, ToolCallView):
        candidates = [b for b in blocks if isinstance(b, ToolCallView)] or blocks
    if focused not in candidates:
        (candidates[-1] if direction == "up" else candidates[0]).focus()
        return
    index = candidates.index(focused)
    if direction == "down" and index + 1 < len(candidates):
        candidates[index + 1].focus()
    elif direction == "down":
        enter_composer = getattr(app, "_enter_composer_mode", None)
        if callable(enter_composer):
            enter_composer()
    elif direction == "up" and index > 0:
        candidates[index - 1].focus()


def toggle_ctrl_o(app: Any) -> None:
    """Toggle reasoning detail or full tool output for the current context."""
    focused = getattr(app, "focused", None)
    if isinstance(focused, ThinkingBlock):
        focused.toggle_expand()
        return
    if isinstance(focused, ActivityGroupView):
        focused.toggle_full_output()
        return
    transcript = _transcript(app)
    sm = _state_machine(app)
    turn = getattr(sm, "current_turn", None) if sm is not None else None
    thinking = getattr(transcript, "active_thinking", None) if transcript else None
    group = getattr(transcript, "active_activity_group", None) if transcript else None
    if (
        turn is not None
        and sm is not None
        and sm.state is TurnState.THINKING
        and thinking is not None
    ):
        thinking.toggle_expand()
        return
    if group is not None:
        group.toggle_full_output()
        return
    if thinking is not None:
        thinking.toggle_expand()
        return
    blocks = selectable_blocks(app)
    for block in reversed(blocks):
        if isinstance(block, ActivityGroupView):
            block.toggle_full_output()
            return
        if isinstance(block, ThinkingBlock):
            block.toggle_expand()
            return


def show_shortcuts_help(app: Any) -> None:
    """Append the active shortcut list as a system message."""
    coro = app._append_message("system", SHORTCUTS_HELP)
    try:
        _spawn(coro)
    except RuntimeError:
        run_worker = getattr(app, "run_worker", None)
        if callable(run_worker):
            run_worker(coro, exclusive=False)
        else:
            coro.close()


def refresh_after_theme_change(app: Any) -> None:
    """Repaint chrome and mounted turn widgets after a theme switch."""
    for selector in ("#session-bar", "#status-line", "#key-hints"):
        with contextlib.suppress(NoMatches, Exception):
            app.query_one(selector).refresh(repaint=True)
    for cls in (
        TurnDivider,
        TurnHeader,
        ThinkingBlock,
        ActivityGroupView,
        PendingQueueBar,
    ):
        for widget in list(app.query(cls)):
            widget.refresh_theme()
    chrome.refresh_welcome_banner(app)
    sync_chrome(app)


__all__ = [
    "BLOCK_TYPES",
    "SHORTCUTS_HELP",
    "enter_block_selection",
    "move_block_focus",
    "refresh_after_theme_change",
    "selectable_blocks",
    "show_shortcuts_help",
    "sync_chrome",
    "toggle_ctrl_o",
]
