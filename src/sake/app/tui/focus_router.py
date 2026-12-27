"""Central focus movement and Esc arbitration for the TUI shell."""

from __future__ import annotations

import contextlib
from typing import Any

from textual import events
from textual.css.query import NoMatches
from textual.widgets import Input, OptionList

from sake.app.tui.approval_panel import ApprovalPanel
from sake.app.tui.dock_picker import DockPicker
from sake.app.tui.tool_views import ToolCallView
from sake.app.tui.turn_view import ActivityGroupView, ThinkingBlock
from sake.app.tui.views import DockView
from sake.app.tui.views.sidebar import overview as _ov
from sake.app.tui.views.sidebar import picker as _picker
from sake.app.tui.views.sidebar.rows import TaskRow
from sake.app.tui.views.sidebar.workspace import WorkspaceSidebar
from sake.app.tui.widgets import Composer


def _sidebar(app: Any) -> WorkspaceSidebar | None:
    with contextlib.suppress(NoMatches, Exception):
        return app.query_one("#sidebar", WorkspaceSidebar)
    return None


def _dock(app: Any) -> DockView | None:
    with contextlib.suppress(NoMatches, Exception):
        return app.query_one("#dock", DockView)
    return None


def _inside(widget: Any, ancestor_type: type) -> bool:
    current = widget
    while current is not None:
        if isinstance(current, ancestor_type):
            return True
        current = getattr(current, "parent", None)
    return False


def has_blocking_overlay(app: Any) -> bool:
    """Return True when a modal or dock overlay owns the keyboard."""
    if app.screen is not app.screen_stack[0]:
        return True
    with contextlib.suppress(Exception):
        if app.query("InlineRadioSelect"):
            return True
    if isinstance(getattr(app, "focused", None), OptionList):
        return True
    dock = _dock(app)
    if dock is None:
        return False
    return bool(
        dock.dock_picker.is_open
        or dock.approval_panel.is_open
        or dock.slash_complete.display
        or dock.file_complete.display
    )


def on_screen_focused(app: Any, _old: Any, new: Any) -> None:
    """Return focus to the composer when nothing else claims it."""
    if new is not None:
        sidebar = _sidebar(app)
        if sidebar is not None and _inside(new, WorkspaceSidebar):
            sidebar._hold_focus = False
        return
    if getattr(app, "controller", None) is None:
        return
    if app.screen is not app.screen_stack[0]:
        return
    sidebar = _sidebar(app)
    if sidebar is not None and sidebar.page_switching:
        return
    if sidebar is not None and getattr(sidebar, "_hold_focus", False):
        sidebar._hold_focus = False
        app.call_after_refresh(lambda: _ov.focus_detail(sidebar))
        return
    with contextlib.suppress(Exception):
        if app.query("InlineRadioSelect"):
            return
    dock = _dock(app)
    if (
        dock is not None
        and not dock.dock_picker.is_open
        and not dock.approval_panel.is_open
    ):
        app.call_after_refresh(dock.focus_input)


def toggle_sidebar(app: Any, mode: str | None = None) -> None:
    """Toggle the sidebar, or force it open/closed when ``mode`` is given."""
    sidebar = _sidebar(app)
    if sidebar is None or has_blocking_overlay(app):
        return
    changed = False
    if mode == "open":
        if sidebar.mode == "hidden":
            sidebar.open_sidebar(app.size.width)
            changed = True
    elif mode == "close":
        if sidebar.mode != "hidden":
            sidebar.close_sidebar()
            changed = True
    else:
        sidebar.toggle_sidebar(app.size.width)
        changed = True
    if changed:
        controller = getattr(app, "controller", None)
        if controller is not None:
            from sake.app.tui import ui_sync

            with contextlib.suppress(
                NoMatches, RuntimeError, AttributeError, LookupError
            ):
                ui_sync.sync_chrome(controller)


def switch_pane_focus(app: Any) -> None:
    """Swap focus between the composer and a visible sidebar."""
    sidebar = _sidebar(app)
    if sidebar is None or sidebar.mode == "hidden" or has_blocking_overlay(app):
        return
    focused = getattr(app, "focused", None)
    if focused is not None and _inside(focused, WorkspaceSidebar):
        dock = _dock(app)
        if dock is not None:
            dock.focus_input()
        return
    sidebar.focus_sidebar()


def handle_key(app: Any, event: events.Key) -> bool:
    """Route one key through the Esc priority stack; return True when consumed."""
    controller = getattr(app, "controller", None)
    if controller is None:
        return False
    focused = getattr(app, "focused", None)

    if event.key == "escape":
        return _handle_escape(app, event, controller, focused)

    if _inside(focused, WorkspaceSidebar) and focused is not None:
        sidebar = _sidebar(app)
        typing = isinstance(focused, Input)
        if (
            sidebar is not None
            and sidebar.picker_open
            and event.key in ("up", "down", "enter")
        ):
            return True
        if (
            sidebar is not None
            and event.key in ("/", "slash")
            and sidebar.page == "detail"
            and not typing
            and not sidebar.picker_open
        ):
            event.stop()
            sidebar.open_search()
            return True
        if (
            sidebar is not None
            and event.key == "f"
            and sidebar.page == "detail"
            and not typing
            and not sidebar.picker_open
            and sidebar.formatted_tab()
        ):
            event.stop()
            sidebar.toggle_formatted()
            return True
        if (
            sidebar is not None
            and event.key == "n"
            and sidebar.search_active
            and not typing
        ):
            event.stop()
            sidebar.next_match()
            return True
        if event.key in ("tab", "shift+tab"):
            if sidebar is not None:
                cycle_sidebar_focus(
                    sidebar, -1 if event.key == "shift+tab" else 1, event
                )
            return True
        if (
            sidebar is not None
            and sidebar.page == "detail"
            and event.key
            in (
                "up",
                "down",
                "pageup",
                "pagedown",
            )
        ):
            event.prevent_default()
            event.stop()
            scroll_sidebar_content(sidebar, event.key)
            return True
        if event.key == "up":
            event.stop()
            sidebar = _sidebar(app)
            if sidebar is not None:
                sidebar.move_selection(-1)
            return True
        if event.key == "down":
            event.stop()
            sidebar = _sidebar(app)
            if sidebar is not None:
                sidebar.move_selection(1)
            return True
        if event.key == "enter" and not isinstance(focused, TaskRow):
            from textual.widgets import Button as _Button

            sidebar = _sidebar(app)
            if (
                sidebar is not None
                and sidebar.page == "overview"
                and not isinstance(focused, _Button)
            ):
                event.stop()
                sidebar.activate_selected()
                return True
        return False

    if getattr(controller, "_transcript_mode", False):
        if event.key in ("up", "down"):
            event.stop()
            from sake.app.tui import ui_sync

            ui_sync.move_block_focus(controller, event.key)
            return True
        if event.key == "enter":
            if isinstance(focused, (ToolCallView, ActivityGroupView, ThinkingBlock)):
                event.stop()
                focused.toggle_expand()
                return True
            return False
        if event.character == "?" and not has_blocking_overlay(app):
            event.stop()
            app.run_worker(controller.action_show_shortcuts())
            return True
        return False

    if not isinstance(focused, Composer):
        failed = controller._transcript.state_machine.state.value == "failed"
        if event.key == "r" and failed:
            event.stop()
            app.run_worker(controller.action_retry_failed())
            return True
        if event.key == "f" and failed:
            event.stop()
            app.run_worker(controller.action_fix_failed())
            return True
        if event.character == "?" and not has_blocking_overlay(app):
            event.stop()
            app.run_worker(controller.action_show_shortcuts())
            return True
    return False


def _handle_escape(app: Any, event: events.Key, controller: Any, focused: Any) -> bool:
    if app.screen is not app.screen_stack[0]:
        return False
    dock = _dock(app)
    if dock is not None and dock.approval_panel.is_open:
        if not _inside(focused, ApprovalPanel):
            dock.approval_panel.on_key(event)
        event.stop()
        return True
    if dock is not None and dock.dock_picker.is_open:
        if not _inside(focused, DockPicker):
            dock.dock_picker.on_key(event)
        event.stop()
        return True
    if dock is not None and dock.slash_complete.display:
        dock.hide_slash_complete()
        event.stop()
        return True
    if dock is not None and dock.file_complete.display:
        from sake.app.tui.file_complete import hide_file_complete

        hide_file_complete(dock, refocus=False)
        event.stop()
        return True
    sidebar = _sidebar(app)
    if (
        sidebar is not None
        and focused is not None
        and _inside(focused, WorkspaceSidebar)
    ):
        event.stop()
        sidebar.handle_escape()
        return True
    if getattr(controller, "_transcript_mode", False):
        event.stop()
        controller._enter_composer_mode()
        return True
    if isinstance(focused, Composer):
        event.stop()
        app.run_worker(controller.action_escape())
        return True
    return False


def visible_sidebar_focusables(sidebar: Any) -> list[Any]:
    """Return the currently visible focusable controls inside ``sidebar``."""
    return _picker.focusables(sidebar)


def cycle_sidebar_focus(
    sidebar: Any, direction: int, event: events.Key | None = None
) -> None:
    """Cycle focus among the sidebar page's controls without leaving it."""
    if event is not None:
        event.prevent_default()
        event.stop()
    focusables = visible_sidebar_focusables(sidebar)
    if not focusables:
        return
    focused = sidebar.app.focused if sidebar.is_running else None
    index = focusables.index(focused) if focused in focusables else -1
    if index < 0:
        index = 0 if direction < 0 else -1
    target = focusables[(index + direction) % len(focusables)]
    target.focus()
    if isinstance(target, TaskRow):
        sidebar.select_task(target.task_id)


def scroll_sidebar_content(sidebar: Any, key: str) -> None:
    """Scroll the sidebar's own scroll region for ``key``."""
    from textual.containers import VerticalScroll

    with contextlib.suppress(NoMatches):
        scroll = sidebar.query_one("#sidebar-scroll", VerticalScroll)
        if key == "pageup":
            scroll.scroll_page_up(animate=False)
        elif key == "pagedown":
            scroll.scroll_page_down(animate=False)
        else:
            y = scroll.scroll_y + (1 if key == "down" else -1)
            scroll.scroll_to(y=max(0, y), animate=False)


def return_focus(app: Any) -> None:
    """Return focus to a blocking dock panel, else the composer."""
    dock = _dock(app)
    if dock is None:
        return
    if dock.approval_panel.is_open:
        panel = dock.approval_panel
        edit_input = getattr(panel, "_edit_input", None)
        editing = getattr(panel, "_editing", False) or (
            edit_input is not None and edit_input.has_class("visible")
        )
        if editing and edit_input is not None:
            edit_input.focus()
        else:
            panel.focus()
        return
    if dock.dock_picker.is_open:
        picker = dock.dock_picker
        focus_input = getattr(picker, "_focus_active_input", None)
        if callable(focus_input):
            focus_input()
        else:
            picker.focus()
        return
    dock.focus_input()


__all__ = [
    "cycle_sidebar_focus",
    "handle_key",
    "has_blocking_overlay",
    "on_screen_focused",
    "return_focus",
    "scroll_sidebar_content",
    "switch_pane_focus",
    "toggle_sidebar",
]
