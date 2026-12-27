"""In-sidebar content picker opened from the header ``+`` button."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import HorizontalScroll, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Button, Input, Static

from sake.app.tui.views.sidebar import overview as _ov
from sake.app.tui.views.sidebar import preview as _pv
from sake.app.tui.views.sidebar.overview import GroupHeader, ordered_tasks, task_by_id
from sake.app.tui.views.sidebar.rows import SidebarRow, TaskRow


@dataclass(frozen=True)
class PickerEntry:
    """One selectable picker item."""

    kind: str
    target: str
    title: str


def build_picker_entries(data: Any) -> list[PickerEntry]:
    """Flatten overview and shell data into picker entries."""
    entries: list[PickerEntry] = []
    for task in getattr(data, "tasks", []) or []:
        entries.append(
            PickerEntry("task", str(task.id), f"TASK {task.id} {task.summary}")
        )
    for agent in getattr(data, "agents", ()) or ():
        entries.append(PickerEntry("agent", agent.agent_id, f"AGENT {agent.name}"))
    changes = getattr(data, "changes", None)
    for change in getattr(changes, "items", ()) or ():
        entries.append(
            PickerEntry(
                "diff",
                change.rel_path,
                f"DIFF {change.status} {change.rel_path}",
            )
        )
    for file_entry in getattr(data, "files", ()) or ():
        entries.append(
            PickerEntry("file", file_entry.rel_path, f"FILE {file_entry.rel_path}")
        )
    for shell in getattr(data, "shells", ()) or ():
        entries.append(PickerEntry("shell", shell.shell_id, f"SHELL {shell.command}"))
    return entries


def filter_picker_entries(entries: list[PickerEntry], query: str) -> list[PickerEntry]:
    """Filter picker entries by case-insensitive substring."""
    if not query:
        return list(entries)
    needle = query.lower()
    return [
        entry
        for entry in entries
        if needle in entry.title.lower() or needle in entry.target.lower()
    ]


class SidebarPicker(Vertical):
    """Keyword-filterable content picker inside the sidebar."""

    can_focus = True

    DEFAULT_CSS = """
    #sidebar-picker {
        height: auto;
        max-height: 12;
        padding: 0 1;
        border-bottom: solid $border;
    }
    #sidebar-picker-input {
        height: 1;
        border: none;
        padding: 0;
    }
    #sidebar-picker-list {
        height: auto;
        max-height: 8;
    }
    """

    def compose(self) -> ComposeResult:
        yield Input(placeholder="filter…", id="sidebar-picker-input")
        yield Static("", id="sidebar-picker-empty", markup=False)
        yield VerticalScroll(id="sidebar-picker-list", can_focus=False)

    def _sidebar(self) -> Any | None:
        with contextlib.suppress(Exception):
            return self.app.query_one("#sidebar")
        return None

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "sidebar-picker-input":
            return
        sidebar = self._sidebar()
        if sidebar is not None:
            sidebar.set_picker_query(event.value)

    def on_key(self, event: Any) -> None:
        sidebar = self._sidebar()
        if sidebar is None:
            return
        if event.key == "down":
            event.stop()
            sidebar.move_picker_selection(1)
        elif event.key == "up":
            event.stop()
            sidebar.move_picker_selection(-1)
        elif event.key == "enter":
            event.stop()
            sidebar.activate_picker_selection()


def picker_entries(sb: Any) -> list[PickerEntry]:
    return filter_picker_entries(build_picker_entries(sb._data), sb._state.picker_query)


def render_picker(sb: Any) -> None:
    if not sb.is_mounted:
        return
    with contextlib.suppress(NoMatches):
        container = sb.query_one("#sidebar-picker-list", VerticalScroll)
        container.remove_children()
        entries = picker_entries(sb)
        if sb._state.picker_index >= len(entries):
            sb._state.picker_index = max(0, len(entries) - 1)
        for index, entry in enumerate(entries):
            row = SidebarRow(entry.kind, entry.target, entry.title)
            if index == sb._state.picker_index:
                row.add_class("-selected")
            container.mount(row)
        empty = sb.query_one("#sidebar-picker-empty", Static)
        empty.update("No matching content" if not entries else "")
        empty.display = not entries


def open_picker(sb: Any) -> None:
    sb._state.picker_open = True
    sb._state.picker_query = ""
    sb._state.picker_index = 0
    with contextlib.suppress(Exception):
        if sb.is_mounted:
            sb.query_one("#sidebar-picker", SidebarPicker).display = True
            sb.query_one("#sidebar-picker-input", Input).clear()
            render_picker(sb)
            sb.call_after_refresh(
                lambda: sb.query_one("#sidebar-picker-input", Input).focus()
            )
    _pv.render_hints(sb)


def close_picker(sb: Any) -> None:
    sb._state.picker_open = False
    with contextlib.suppress(Exception):
        if sb.is_mounted:
            sb.query_one("#sidebar-picker", SidebarPicker).display = False
            sb.query_one("#sidebar-picker-list", VerticalScroll).remove_children()
    if sb.is_mounted:
        _pv.render_hints(sb)


def set_picker_query(sb: Any, query: str) -> None:
    sb._state.picker_query = query
    sb._state.picker_index = 0
    render_picker(sb)


def move_picker_selection(sb: Any, delta: int) -> None:
    entries = picker_entries(sb)
    if entries:
        sb._state.picker_index = min(
            max(sb._state.picker_index + delta, 0), len(entries) - 1
        )
        render_picker(sb)
        index = sb._state.picker_index

        def reveal() -> None:
            with contextlib.suppress(NoMatches):
                rows = list(sb.query("#sidebar-picker-list SidebarRow"))
                if 0 <= index < len(rows):
                    rows[index].scroll_visible()

        sb.call_after_refresh(reveal)


def activate_picker_selection(sb: Any) -> None:
    entries = picker_entries(sb)
    if entries:
        entry = entries[min(sb._state.picker_index, len(entries) - 1)]
        sb.open_entry(entry.kind, entry.target)


def render_tabbar(sb: Any) -> None:
    """Rebuild the document tab bar for ``sb``."""
    if not sb.is_mounted:
        return
    with contextlib.suppress(NoMatches):
        bar = sb.query_one("#sidebar-tabbar", HorizontalScroll)
        bar.remove_children()
        active_button: Button | None = None
        for tab in sb.tabs:
            label_button = Button(Text(tab.title), classes="tab-button")
            label_button._tab_id = tab.tab_id  # type: ignore[attr-defined]
            if tab.tab_id == sb._state.active_tab_id:
                label_button.add_class("-active")
                active_button = label_button
            close_button = Button("×", classes="tab-close")  # noqa: RUF001
            close_button._tab_id = tab.tab_id  # type: ignore[attr-defined]
            bar.mount(label_button)
            bar.mount(close_button)
        bar.display = bool(sb.tabs)
        if active_button is not None:
            target = active_button
            sb.call_after_refresh(
                lambda: target.scroll_visible(animate=False, top=False)
            )


def focusables(sb: Any) -> list[Any]:
    items: list[Any] = []
    with contextlib.suppress(NoMatches):
        items.append(sb.query_one("#sidebar-add", Button))
        items.append(sb.query_one("#sidebar-collapse", Button))
    if sb._state.picker_open:
        with contextlib.suppress(NoMatches):
            items.append(sb.query_one("#sidebar-picker-input", Input))
        items.extend(sb.query("#sidebar-picker-list SidebarRow"))
        return items
    if sb.page == "detail":
        items.extend(sb.query(".tab-button"))
        items.extend(sb.query(".tab-close"))
        with contextlib.suppress(NoMatches):
            items.append(sb.query_one("#sidebar-detail", Vertical))
        if sb._state.search_active:
            with contextlib.suppress(NoMatches):
                items.append(sb.query_one("#sidebar-search-input", Input))
        return items
    with contextlib.suppress(NoMatches):
        header = sb.query_one("#group-header-tasks", GroupHeader)
        if header.display:
            items.append(header)
    items.extend(sb.query(TaskRow))
    items.extend(sb.query("#sidebar-groups GroupHeader"))
    items.extend(sb.query("#sidebar-groups SidebarRow"))
    return items


def restore_scroll_deferred(sb: Any, tab: Any) -> None:
    """Restore ``tab`` scroll after layout and focus settle."""
    sb.call_later(
        lambda: sb.call_after_refresh(
            lambda: sb.call_after_refresh(lambda: restore_scroll(sb, tab))
        )
    )


def save_scroll(sb: Any) -> None:
    tab, scroll = sb.active_tab, sb._scroll_widget()
    if tab is not None and scroll is not None:
        tab.scroll_y = float(scroll.scroll_y)


def restore_scroll(sb: Any, tab: Any, retries: int = 8) -> None:
    if not sb.is_mounted or sb.mode == "hidden" or sb.active_tab is not tab:
        return
    scroll = sb._scroll_widget()
    if scroll is None:
        return
    if scroll.max_scroll_y == 0 and tab.scroll_y > 0 and retries > 0:
        sb.call_after_refresh(lambda: restore_scroll(sb, tab, retries - 1))
        return
    scroll.scroll_to(y=min(tab.scroll_y, float(scroll.max_scroll_y)), animate=False)
    _pv.render_hints(sb)


def show_detail(sb: Any) -> None:
    sb.page_switching = True
    sb._state.page = "detail"
    sb._state.mode = "expanded"
    sb._state.last_visible_mode = "expanded"
    sb._state.last_open_mode = "expanded"
    _ov.apply_page(sb)
    sb.apply_viewport_width(sb._app_width() or sb._viewport_width)
    tab = sb.active_tab
    if tab is not None:
        sb._defer_focus(lambda: _ov.focus_detail(sb))
        sb.call_after_refresh(lambda: tab and restore_scroll(sb, tab))
    sb.call_after_refresh(lambda: setattr(sb, "page_switching", False))


def back_to_overview(sb: Any) -> None:
    save_scroll(sb)
    close_picker(sb)
    _pv.close_search_quiet(sb)
    sb._state.active_tab_id = None
    sb._state.page = "overview"
    sb._state.mode = "overview"
    sb._state.last_visible_mode = "overview"
    sb._state.last_open_mode = "overview"
    _ov.apply_page(sb)
    render_tabbar(sb)
    _ov.set_title(sb, "Workspace")
    sb.apply_viewport_width(sb._app_width() or sb._viewport_width)
    _ov.render_task_rows(sb)
    sb._defer_focus(lambda: _ov.focus_selected(sb))


def entry_title(sb: Any, kind: str, target: str) -> str:
    if kind == "agent":
        agent = next((a for a in sb._data.agents if a.agent_id == target), None)
        return agent.name if agent else target
    if kind == "shell":
        shell = next((s for s in sb._data.shells if s.shell_id == target), None)
        return f"Shell {shell.command[:40]}" if shell else f"Shell {target}"
    return Path(target).name or target


def open_task(sb: Any, task_id: str) -> None:
    from sake.app.tui.focus_router import has_blocking_overlay

    if has_blocking_overlay(sb.app):
        return
    task = task_by_id(sb, task_id)
    if task is None:
        return
    save_scroll(sb)
    sb._state.selected_task_id = task_id
    sb._state.selected_key = f"task:{task_id}"
    sb._state.selected_index = ordered_tasks(sb).index(task)
    sb._state.open_tab("task", task_id, f"{task.id} {task.summary}")
    close_picker(sb)
    render_tabbar(sb)
    show_detail(sb)
    _pv.render_task_detail(sb, task)
    _ov.render_task_rows(sb)


def open_entry(sb: Any, kind: str, target: str) -> None:
    from sake.app.tui.focus_router import has_blocking_overlay

    if has_blocking_overlay(sb.app):
        return
    if kind == "task":
        open_task(sb, target)
        return
    title = entry_title(sb, kind, target)
    save_scroll(sb)
    sb._state.selected_key = f"{kind}:{target}"
    tab = sb._state.open_tab(kind, target, title)
    close_picker(sb)
    render_tabbar(sb)
    show_detail(sb)
    _ov.set_title(sb, title)
    _pv.render_cached_preview(sb, tab, restore=True)
    sb.run_worker(_pv.load_preview(sb, tab), exclusive=False)


def close_tab(sb: Any, tab_id: str) -> None:
    save_scroll(sb)
    active = sb._state.close_tab(tab_id)
    sb._preview_cache.pop(tab_id, None)
    render_tabbar(sb)
    if active is None:
        back_to_overview(sb)
        return
    show_detail(sb)
    if active.kind == "task":
        task = task_by_id(sb, active.target)
        if task is not None:
            _pv.render_task_detail(sb, task)
    else:
        _pv.render_cached_preview(sb, active)
        sb.run_worker(_pv.load_preview(sb, active), exclusive=False)


def activate_tab(sb: Any, tab_id: str) -> None:
    if tab_id == sb._state.active_tab_id:
        return
    save_scroll(sb)
    sb._state.active_tab_id = tab_id
    sb._state.page = "detail"
    tab = sb.active_tab
    render_tabbar(sb)
    show_detail(sb)
    if tab is not None:
        _ov.set_title(sb, tab.title)
        if tab.kind == "task":
            task = task_by_id(sb, tab.target)
            if task is not None:
                _pv.render_task_detail(sb, task)
        else:
            _pv.render_cached_preview(sb, tab, restore=True)


def display_line(text: str, offset: int, width: int) -> int:
    """Return the wrapped display row containing ``offset``."""
    from rich.cells import cell_len

    width = max(1, width)
    rows = 0
    pos = 0
    for line in text.splitlines():
        line_end = pos + len(line)
        wrapped = max(1, -(-cell_len(line) // width))
        if offset < line_end:
            return rows + max(0, cell_len(line[: max(0, offset - pos)]) // width)
        rows += wrapped
        pos = line_end + 1
    return rows


def scroll_to_row_deferred(sb: Any, row: float) -> None:
    """Scroll the sidebar to ``row`` after layout settles."""
    scroll = sb._scroll_widget()
    if scroll is None:
        return

    def jump(retries: int = 25) -> None:
        if float(scroll.max_scroll_y) < row and retries > 0:
            sb.call_after_refresh(lambda: jump(retries - 1))
            return
        scroll.scroll_to(y=min(row, float(scroll.max_scroll_y)), animate=False)

    sb.call_after_refresh(lambda: sb.call_after_refresh(jump))


__all__ = [
    "PickerEntry",
    "SidebarPicker",
    "activate_picker_selection",
    "activate_tab",
    "back_to_overview",
    "build_picker_entries",
    "close_picker",
    "close_tab",
    "display_line",
    "entry_title",
    "filter_picker_entries",
    "focusables",
    "move_picker_selection",
    "open_entry",
    "open_picker",
    "open_task",
    "picker_entries",
    "render_picker",
    "render_tabbar",
    "restore_scroll",
    "restore_scroll_deferred",
    "save_scroll",
    "scroll_to_row_deferred",
    "set_picker_query",
    "show_detail",
]
