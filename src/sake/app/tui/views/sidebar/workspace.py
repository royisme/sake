"""Workspace sidebar: four-group overview, tabs, preview, picker, search."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, HorizontalScroll, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Button, Input, Static

from sake.app.tui.blocks import TaskTree
from sake.app.tui.views.sidebar import overview as _ov
from sake.app.tui.views.sidebar import picker as _picker
from sake.app.tui.views.sidebar import preview as _pv
from sake.app.tui.views.sidebar.layout import SidebarLayout, compute_sidebar_layout
from sake.app.tui.views.sidebar.providers import SidebarData
from sake.app.tui.views.sidebar.rows import TaskRow
from sake.app.tui.views.sidebar.state import (
    SidebarState,
    SidebarTab,
    bind_session_state,
    render_count,
    schedule_data_refresh,
)


class TaskRows(Vertical):
    """Task row container that re-fits its rows whenever its width changes.

    The scrollbar can appear after the sidebar's own layout passes settled; that
    narrows this container without resizing the sidebar.
    """

    _fitted_width = 0

    def on_resize(self, event: events.Resize) -> None:
        if event.size.width == self._fitted_width:
            return
        self._fitted_width = event.size.width
        with contextlib.suppress(NoMatches):
            _ov.render_task_rows(self.app.query_one("#sidebar"))


class SidebarDetail(Vertical):
    can_focus = True


class WorkspaceSidebar(Vertical):
    can_focus = True

    def __init__(self, **kwargs: Any) -> None:
        self._state = SidebarState()
        self._session_states: dict[str, SidebarState] = {}
        self._tasks: list[Any] = []
        self._data = SidebarData()
        self._layout: SidebarLayout | None = None
        self._viewport_width = 0
        self.page_switching = False
        self._settled_width = 0
        self._layout_passes = 0
        self._refresh_task: asyncio.Task[None] | None = None
        self._refresh_gen = 0
        self._last_fetch = 0.0
        self._preview_cache: dict[str, Any] = {}
        self._change_status: dict[str, str] = {}
        self._turn_baseline: tuple[int, Any] = (-1, ())
        self._formatted: set[str] = set()
        self._data_signature: tuple[Any, ...] | None = None
        self._preview_gen = 0
        self._session_gen = 0
        self._rendered_tab_id: str | None = None
        super().__init__(**kwargs)

    @property
    def mode(self) -> str:
        return self._state.mode

    @property
    def page(self) -> str:
        return "detail" if self._state.active_tab() is not None else "overview"

    @property
    def selected_task_id(self) -> str | None:
        return self._state.selected_task_id

    @property
    def sidebar_layout(self) -> SidebarLayout | None:
        return self._layout

    picker_open = property(lambda self: self._state.picker_open)
    search_active = property(lambda self: self._state.search_active)

    @property
    def tabs(self) -> list[SidebarTab]:
        return self._state.tabs

    @property
    def active_tab(self) -> SidebarTab | None:
        return self._state.active_tab()

    def compose(self) -> ComposeResult:
        with Horizontal(id="sidebar-header"):
            yield Static("Workspace", id="sidebar-title", markup=False)
            yield Button("+", id="sidebar-add")
            yield Button("›", id="sidebar-collapse")  # noqa: RUF001
        yield HorizontalScroll(id="sidebar-tabbar", can_focus=False)
        picker = _picker.SidebarPicker(id="sidebar-picker")
        picker.display = False
        yield picker
        with VerticalScroll(id="sidebar-scroll", can_focus=False):
            with Vertical(id="sidebar-overview"):
                yield Static("", id="run-summary")
                yield _ov.GroupHeader("Tasks", "Tasks", id="group-header-tasks")
                yield TaskTree("", id="task-tree")
                yield Static("", id="task-count", markup=False)
                yield TaskRows(id="sidebar-task-rows")
                yield Vertical(id="sidebar-groups")
                yield Static("", id="sidebar-groups-error", markup=False)
                yield Static("No tasks yet", id="sidebar-empty", markup=False)
            with SidebarDetail(id="sidebar-detail"):
                yield Static("", id="sidebar-detail-text", markup=False)
                yield Vertical(id="sidebar-preview-host")
        search = Input(placeholder="/", id="sidebar-search-input")
        search.display = False
        yield search
        yield Static(
            "Enter 打开 · Esc 返回 · ↑↓ 移动", id="sidebar-hints", markup=False
        )

    def on_mount(self) -> None:
        _ov.apply_page(self)
        self.apply_viewport_width(self._app_width())
        _picker.render_tabbar(self)

    def _app_width(self) -> int:
        with contextlib.suppress(Exception):
            return int(self.app.size.width or 0)
        return 0

    def _outer_width(self) -> int:
        if self.size.width:
            return self.size.width
        if self._layout is not None and self._layout.width:
            return self._layout.width
        return self._viewport_width or 32

    def _runtime(self) -> Any:
        with contextlib.suppress(Exception):
            runtime = getattr(self.app, "runtime", None)
            if runtime is not None:
                return runtime
            return getattr(getattr(self.app, "controller", None), "runtime", None)
        return None

    def _controller(self) -> Any:
        with contextlib.suppress(Exception):
            return getattr(self.app, "controller", None) or self.app
        return self.app

    def _workspace_path(self) -> Path:
        workspace = getattr(self._runtime(), "workspace", None)
        if workspace is None:
            workspace = getattr(self.app, "workspace", None)
        return Path(workspace) if workspace is not None else Path.cwd()

    def _scroll_widget(self) -> VerticalScroll | None:
        with contextlib.suppress(NoMatches):
            return self.query_one("#sidebar-scroll", VerticalScroll)
        return None

    def apply_viewport_width(self, width: int) -> None:
        if width > 0:
            self._viewport_width = width
        layout = compute_sidebar_layout(self._state.mode, width or self._viewport_width)
        self._layout = layout
        self.display = layout.visible
        self.set_class(layout.overlay, "-overlay")
        self.styles.width = "100%" if layout.width is None else layout.width
        _ov.render_task_rows(self)
        if self.is_mounted:
            self._layout_passes = 0
            self.call_after_refresh(self._after_layout)

    def _after_layout(self) -> None:
        used_width = _ov.render_task_rows(self)
        _pv.render_hints(self)
        if not self.display or not used_width:
            self._settled_width = used_width
            return
        if used_width != self._settled_width:
            self._settled_width = used_width
            if self._layout_passes < 4:
                self._layout_passes += 1
                self.call_after_refresh(self._after_layout)

    def on_resize(self, _event: events.Resize) -> None:
        self.apply_viewport_width(self._app_width())

    def refresh_content(
        self,
        *,
        tasks: list[Any],
        tree_header: str,
        tree_children: list[str],
        run_summary: str,
        show_run_summary: bool,
    ) -> None:
        self._tasks = list(tasks)
        with contextlib.suppress(NoMatches):
            self.query_one("#task-tree", TaskTree).update_children(
                tree_header, tree_children
            )
        summary = self.query_one("#run-summary", Static)
        summary.update(run_summary if show_run_summary else "")
        summary.display = show_run_summary
        self._data.tasks = tuple(self._tasks)
        _ov.sync_selection(self)
        tab = self.active_tab
        if tab is not None and tab.kind == "task":
            task = _ov.task_by_id(self, tab.target)
            if task is not None:
                _pv.render_task_detail(self, task)
        render_count(self)
        _ov.render_task_rows(self)
        _ov.render_overview(self)
        schedule_data_refresh(self, force=show_run_summary)

    def _rows(self) -> list[TaskRow]:
        with contextlib.suppress(Exception):
            return list(self.query(TaskRow))
        return []

    def toggle_group(self, name: str) -> None:
        if name in self._state.collapsed_groups:
            self._state.collapsed_groups.discard(name)
        else:
            self._state.collapsed_groups.add(name)
        self._data_signature = None
        _ov.render_overview(self)
        with contextlib.suppress(NoMatches):
            if name == "Tasks":
                self.query_one("#group-header-tasks", _ov.GroupHeader).focus()
            else:
                for header in self.query(_ov.GroupHeader):
                    if header.group_name == name:
                        header.focus()
                        break

    def _return_focus(self) -> None:
        from sake.app.tui.focus_router import return_focus

        return_focus(self.app)

    def focus_sidebar(self) -> None:
        _ov.focus_selected(self)

    def set_mode(self, mode: str, viewport_width: int | None = None) -> None:
        self._state.mode = mode  # type: ignore[assignment]
        if mode != "hidden":
            self._state.last_visible_mode = mode  # type: ignore[assignment]
            if mode in ("overview", "expanded"):
                self._state.last_open_mode = mode  # type: ignore[assignment]
        self.apply_viewport_width(
            viewport_width or self._app_width() or self._viewport_width
        )

    def _defer_focus(self, callback: Any) -> None:
        self.call_later(lambda: self.call_after_refresh(callback))

    def open_sidebar(self, viewport_width: int | None = None) -> None:
        mode = "expanded" if self.active_tab else self._state.last_visible_mode
        self.set_mode(mode, viewport_width)
        tab = self.active_tab
        if tab is not None:
            _picker.restore_scroll_deferred(self, tab)
        self._defer_focus(lambda: _ov.focus_selected(self))
        schedule_data_refresh(self, force=True)

    def close_sidebar(self) -> None:
        _picker.save_scroll(self)
        self._state.mode = "hidden"
        self.apply_viewport_width(self._app_width() or self._viewport_width)
        self._return_focus()

    def toggle_sidebar(self, viewport_width: int | None = None) -> None:
        if self._state.mode == "hidden":
            self.open_sidebar(viewport_width)
        else:
            self.close_sidebar()

    def bind_session(self, session_id: str | None) -> None:
        bind_session_state(self, session_id)

    def back_to_overview(self) -> None:
        _picker.back_to_overview(self)

    def open_task(self, task_id: str) -> None:
        _picker.open_task(self, task_id)

    def open_entry(self, kind: str, target: str) -> None:
        _picker.open_entry(self, kind, target)

    def close_tab(self, tab_id: str) -> None:
        _picker.close_tab(self, tab_id)

    def _activate_tab(self, tab_id: str) -> None:
        _picker.activate_tab(self, tab_id)

    def select_task(self, task_id: str) -> None:
        _ov.select_task(self, task_id)

    def note_selected_key(self, key: str) -> None:
        _ov.note_selected_key(self, key)

    def move_selection(self, delta: int) -> None:
        _ov.move_selection(self, delta)

    def activate_selected(self) -> None:
        _ov.activate_selected(self)

    def open_picker(self) -> None:
        _picker.open_picker(self)

    def close_picker(self) -> None:
        _picker.close_picker(self)

    def _render_picker(self) -> None:
        _picker.render_picker(self)

    def set_picker_query(self, query: str) -> None:
        _picker.set_picker_query(self, query)

    def move_picker_selection(self, delta: int) -> None:
        _picker.move_picker_selection(self, delta)

    def activate_picker_selection(self) -> None:
        _picker.activate_picker_selection(self)

    def open_search(self) -> None:
        _pv.open_search(self)

    def close_search(self) -> None:
        _pv.close_search(self)

    def next_match(self) -> None:
        _pv.next_match(self)

    def formatted_tab(self) -> bool:
        tab = self.active_tab
        return (
            tab is not None
            and tab.kind == "file"
            and _pv.suffix_of(tab.target) in _pv.JSON_SUFFIXES | _pv.YAML_SUFFIXES
        )

    def toggle_formatted(self) -> None:
        tab = self.active_tab
        if tab is None:
            return
        _picker.save_scroll(self)
        if tab.tab_id in self._formatted:
            self._formatted.discard(tab.tab_id)
        else:
            self._formatted.add(tab.tab_id)
        _pv.render_cached_preview(self, tab, restore=True)
        _pv.render_hints(self)

    def handle_escape(self) -> bool:
        if self._state.picker_open:
            self._hold_focus = True
            if self.page == "detail":
                _ov.focus_detail(self)
            else:
                _ov.focus_selected(self)
            self.close_picker()
            return True
        if self._state.search_active:
            self.close_search()
            return True
        if self.page == "detail":
            self.back_to_overview()
            return True
        self._return_focus()
        return True

    def on_key(self, event: events.Key) -> None:
        from sake.app.tui.focus_router import (
            cycle_sidebar_focus,
            scroll_sidebar_content,
        )

        focused = None
        with contextlib.suppress(Exception):
            focused = self.app.focused
        typing = isinstance(focused, Input)
        if event.key in ("tab", "shift+tab"):
            cycle_sidebar_focus(self, -1 if event.key == "shift+tab" else 1, event)
            return
        if (
            event.key in ("/", "slash")
            and self.page == "detail"
            and not typing
            and not self._state.picker_open
        ):
            event.prevent_default()
            event.stop()
            self.open_search()
            return
        if (
            event.key == "f"
            and self.page == "detail"
            and not typing
            and not self._state.picker_open
            and self.formatted_tab()
        ):
            event.prevent_default()
            event.stop()
            self.toggle_formatted()
            return
        if event.key == "n" and self._state.search_active and not typing:
            event.stop()
            self.next_match()
            return
        if event.key in ("pageup", "pagedown") or (
            self.page == "detail" and event.key in ("up", "down")
        ):
            event.prevent_default()
            event.stop()
            scroll_sidebar_content(self, event.key)
            self.call_after_refresh(lambda: _pv.render_hints(self))
            return
        if (
            self.page == "overview"
            and not self._state.picker_open
            and event.key in ("up", "down")
        ):
            event.prevent_default()
            event.stop()
            self.move_selection(-1 if event.key == "up" else 1)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "sidebar-search-input":
            _pv.apply_search(self, event.value)
        elif event.input.id == "sidebar-picker-input":
            self.set_picker_query(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "sidebar-search-input":
            self.next_match()
        elif event.input.id == "sidebar-picker-input":
            self.activate_picker_selection()

    def on_click(self, event: events.Click) -> None:
        from sake.app.tui.focus_router import has_blocking_overlay, return_focus

        if has_blocking_overlay(self.app):
            event.stop()
            return_focus(self.app)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "sidebar-collapse":
            event.stop()
            self.close_sidebar()
            return
        if event.button.id == "sidebar-add":
            event.stop()
            from sake.app.tui.focus_router import has_blocking_overlay

            if has_blocking_overlay(self.app):
                return
            if self._state.picker_open:
                self.close_picker()
                _ov.focus_selected(self)
            else:
                self.open_picker()
            return
        tab_id = getattr(event.button, "_tab_id", None)
        if tab_id:
            event.stop()
            from sake.app.tui.focus_router import has_blocking_overlay, return_focus

            if has_blocking_overlay(self.app):
                return_focus(self.app)
                return
            if "tab-close" in (event.button.classes or ""):
                self.close_tab(str(tab_id))
            else:
                self._activate_tab(str(tab_id))


__all__ = ["SidebarDetail", "SidebarState", "TaskRow", "WorkspaceSidebar"]
