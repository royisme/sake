"""Overview group headers and two-line entry rendering."""

from __future__ import annotations

import contextlib
from typing import Any

from rich.text import Text
from textual import events
from textual.containers import HorizontalScroll, Vertical
from textual.css.query import NoMatches
from textual.widgets import Button, Static

from sake.app.tui.views.sidebar.providers import (
    AgentEntry,
    ChangeEntry,
    FileEntry,
)

GROUP_ORDER = ("Tasks", "Agents", "Changes", "Files")


def group_header_text(name: str, count_label: str = "", *, collapsed: bool) -> str:
    """Render one collapsible group heading line."""
    arrow = "▸" if collapsed else "▾"
    suffix = f"  {count_label}" if count_label else ""
    return f"{arrow} {name}{suffix}"


def _two_line(
    first: str, second: str, *, selected: bool, first_style: str = "bold"
) -> Text:
    text = Text()
    text.append("› " if selected else "  ", style="bold" if selected else "")  # noqa: RUF001
    text.append(first, style=first_style)
    if second:
        text.append("\n  ")
        text.append(second, style="dim")
    return text


def change_entry_text(entry: ChangeEntry, *, selected: bool) -> Text:
    """Render one git change as status/name plus muted directory."""
    line = f"{entry.status} {entry.name}"
    if entry.added is not None and entry.removed is not None:
        line += f"  +{entry.added} −{entry.removed}"  # noqa: RUF001
    elif entry.added is not None:
        line += f"  +{entry.added}"
    elif entry.removed is not None:
        line += f"  −{entry.removed}"  # noqa: RUF001
    return _two_line(line, entry.parent_dir, selected=selected)


def file_entry_text(entry: FileEntry, *, selected: bool) -> Text:
    """Render one session file as label plus muted directory."""
    return _two_line(entry.disambiguated_label, entry.parent_dir, selected=selected)


def agent_entry_text(entry: AgentEntry, *, selected: bool) -> Text:
    """Render one agent as name plus muted role/status detail."""
    second_parts = [entry.status]
    if entry.role:
        second_parts.append(str(entry.role))
    if entry.elapsed_s is not None:
        second_parts.append(f"{entry.elapsed_s:.1f}s")
    if entry.detail:
        second_parts.append(entry.detail)
    return _two_line(entry.name, " · ".join(second_parts), selected=selected)


class GroupHeader(Static):
    """One focusable, clickable overview group heading."""

    can_focus = True

    DEFAULT_CSS = """
    GroupHeader {
        height: 1;
        padding: 0 1;
        text-style: bold;
        color: $foreground;
    }
    GroupHeader:focus {
        background: $surface;
    }
    """

    def __init__(self, group: str, content: str = "", **kwargs: Any) -> None:
        self.group_name = group
        super().__init__(content, markup=False, **kwargs)

    def _sidebar(self) -> Any | None:
        with contextlib.suppress(Exception):
            return self.app.query_one("#sidebar")
        return None

    def _toggle(self) -> None:
        from sake.app.tui.focus_router import has_blocking_overlay, return_focus

        if has_blocking_overlay(self.app):
            return_focus(self.app)
            return
        sidebar = self._sidebar()
        if sidebar is not None:
            sidebar.toggle_group(self.group_name)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self._toggle()

    def on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            self._toggle()


def ordered_tasks(sb: Any) -> list[Any]:
    from sake.app.tui.views.sidebar.rows import flatten_tasks

    return [task for task, _ in flatten_tasks(sb._tasks)]


def task_by_id(sb: Any, task_id: str) -> Any | None:
    return next((t for t in sb._tasks if t.id == task_id), None)


def sync_selection(sb: Any) -> None:
    ordered = ordered_tasks(sb)
    if not ordered:
        sb._state.selected_task_id = None
        sb._state.selected_index = 0
        return
    for index, task in enumerate(ordered):
        if task.id == sb._state.selected_task_id:
            sb._state.selected_index = index
            return
    index = min(max(sb._state.selected_index, 0), len(ordered) - 1)
    sb._state.selected_index = index
    sb._state.selected_task_id = ordered[index].id
    if sb._state.selected_key is None:
        sb._state.selected_key = f"task:{ordered[index].id}"


def entry_keys(sb: Any) -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    collapsed = sb._state.collapsed_groups
    if sb._tasks and "Tasks" not in collapsed:
        entries.extend((f"task:{t.id}", "task", str(t.id)) for t in ordered_tasks(sb))
    data = sb._data
    if data.agents and "Agents" not in collapsed:
        entries.extend(
            (f"agent:{a.agent_id}", "agent", a.agent_id) for a in data.agents
        )
    changes = data.changes
    if changes is not None and changes.items and "Changes" not in collapsed:
        entries.extend(
            (f"diff:{c.rel_path}", "diff", c.rel_path) for c in changes.items
        )
    if data.files and "Files" not in collapsed:
        entries.extend((f"file:{f.rel_path}", "file", f.rel_path) for f in data.files)
    return entries


def overview_signature(sb: Any) -> tuple[Any, ...]:
    data = sb._data
    changes = data.changes
    return (
        tuple(sorted(sb._state.collapsed_groups)),
        tuple((a.agent_id, a.status, a.name) for a in data.agents),
        tuple(
            (c.rel_path, c.status, c.added, c.removed)
            for c in (changes.items if changes else ())
        ),
        tuple(f.rel_path for f in data.files),
        sb._state.selected_key,
    )


def _mount_group(sb, container, name, count, rows):
    from sake.app.tui.views.sidebar.rows import SidebarRow

    collapsed = name in sb._state.collapsed_groups
    text = group_header_text(name, str(count), collapsed=collapsed)
    container.mount(GroupHeader(name, text, classes="group-header"))
    if collapsed:
        return
    for kind, target, content in rows:
        container.mount(SidebarRow(kind, target, content))


def rebuild_groups(sb: Any, container: Vertical) -> None:
    focused_key = focused_entry_key(sb)
    container.remove_children()
    data = sb._data
    key = sb._state.selected_key
    if data.agents:
        rows = [
            (
                "agent",
                a.agent_id,
                agent_entry_text(a, selected=key == f"agent:{a.agent_id}"),
            )
            for a in data.agents
        ]
        _mount_group(sb, container, "Agents", len(data.agents), rows)
    changes = data.changes
    if changes is not None and changes.items:
        rows = [
            (
                "diff",
                c.rel_path,
                change_entry_text(c, selected=key == f"diff:{c.rel_path}"),
            )
            for c in changes.items
        ]
        _mount_group(sb, container, "Changes", len(changes.items), rows)
    if data.files:
        rows = [
            (
                "file",
                f.rel_path,
                file_entry_text(f, selected=key == f"file:{f.rel_path}"),
            )
            for f in data.files
        ]
        _mount_group(sb, container, "Files", len(data.files), rows)
    if focused_key:
        sb.call_after_refresh(lambda: focus_entry_key(sb, focused_key))


def render_overview(sb: Any) -> None:
    from sake.app.tui.views.sidebar.state import task_summary

    if not sb.is_mounted:
        return
    data = sb._data
    collapsed = sb._state.collapsed_groups
    with contextlib.suppress(NoMatches):
        header = sb.query_one("#group-header-tasks", GroupHeader)
        header.display = bool(sb._tasks)
        summary = task_summary(sb)
        header.update(
            group_header_text(
                summary.heading, summary.label, collapsed="Tasks" in collapsed
            )
        )
        sb.query_one("#sidebar-task-rows", Vertical).display = (
            bool(sb._tasks) and "Tasks" not in collapsed
        )
    signature = overview_signature(sb)
    if signature != sb._data_signature:
        sb._data_signature = signature
        rebuild_groups(sb, sb.query_one("#sidebar-groups", Vertical))
    with contextlib.suppress(NoMatches):
        error_box = sb.query_one("#sidebar-groups-error", Static)
        messages: list[str] = []
        if data.changes is not None and data.changes.error:
            messages.append(f"Changes unavailable: {data.changes.error}")
        messages.extend(data.errors)
        if messages:
            error_box.update("\n".join(messages))
            error_box.display = True
        else:
            error_box.update("")
            error_box.display = False
        show_run = sb.query_one("#run-summary", Static).display
        has_any = bool(
            sb._tasks
            or data.agents
            or data.files
            or data.errors
            or (data.changes and (data.changes.items or data.changes.error))
        )
        sb.query_one("#sidebar-empty", Static).display = not has_any and not show_run


def _inside_overview(widget: Any) -> bool:
    current = widget
    while current is not None:
        if getattr(current, "id", None) == "sidebar-overview":
            return True
        current = getattr(current, "parent", None)
    return False


def focused_entry_key(sb: Any) -> str | None:
    from sake.app.tui.views.sidebar.rows import SidebarRow, TaskRow

    with contextlib.suppress(Exception):
        focused = sb.app.focused
        if isinstance(focused, GroupHeader):
            return f"group:{focused.group_name}"
        if isinstance(focused, SidebarRow) and _inside_overview(focused):
            return focused.key
        if isinstance(focused, TaskRow):
            return f"task:{focused.task_id}"
    return None


def focus_entry_key(sb: Any, key: str) -> None:
    from sake.app.tui.views.sidebar.rows import SidebarRow

    if key.startswith("group:"):
        name = key[6:]
        for header in sb.query(GroupHeader):
            if header.group_name == name and header.display:
                header.focus()
                return
        return
    with contextlib.suppress(NoMatches):
        overview = sb.query_one("#sidebar-overview", Vertical)
        for widget in overview.query(SidebarRow):
            if widget.key == key:
                widget.focus()
                return
    if key.startswith("task:"):
        focus_task(sb, key[5:])


def focus_task(sb: Any, task_id: str) -> None:
    from sake.app.tui.views.sidebar.rows import TaskRow

    for row in sb.query(TaskRow):
        if row.task_id == task_id:
            row.focus()
            return


def focus_detail(sb: Any) -> None:
    with contextlib.suppress(NoMatches):
        sb.query_one("#sidebar-detail", Vertical).focus(scroll_visible=False)


def focus_selected(sb: Any) -> None:
    if sb.page == "detail":
        focus_detail(sb)
        return
    key = sb._state.selected_key
    if key:
        focus_entry_key(sb, key)
        if focused_entry_key(sb) == key:
            return
    if sb._state.selected_task_id is not None:
        focus_task(sb, sb._state.selected_task_id)
        return
    with contextlib.suppress(NoMatches):
        sb.query_one("#sidebar-add", Button).focus()


def note_selected_key(sb: Any, key: str) -> None:
    sb._state.selected_key = key
    if key.startswith("task:"):
        task_id = key[5:]
        sb._state.selected_task_id = task_id
        for index, task in enumerate(ordered_tasks(sb)):
            if task.id == task_id:
                sb._state.selected_index = index
                break


def select_task(sb: Any, task_id: str) -> None:
    for index, task in enumerate(ordered_tasks(sb)):
        if task.id == task_id:
            sb._state.selected_index = index
            sb._state.selected_task_id = task_id
            sb._state.selected_key = f"task:{task_id}"
            render_task_rows(sb)
            return


def move_selection(sb: Any, delta: int) -> None:
    entries = entry_keys(sb)
    if not entries:
        return
    keys = [key for key, _, _ in entries]
    if sb._state.selected_key in keys:
        index = min(
            max(keys.index(sb._state.selected_key) + delta, 0), len(entries) - 1
        )
    elif sb._state.selected_key and sb._state.selected_key.startswith("task:"):
        index = min(max(sb._state.selected_index, 0), len(entries) - 1)
    else:
        index = 0 if delta > 0 else len(entries) - 1
    apply_entry_selection(sb, entries[index])


def apply_entry_selection(sb: Any, entry: tuple[str, str, str]) -> None:
    key, kind, target = entry
    sb._state.selected_key = key
    if kind == "task":
        sb._state.selected_task_id = target
        for index, task in enumerate(ordered_tasks(sb)):
            if task.id == target:
                sb._state.selected_index = index
                break
        render_task_rows(sb)
        focus_task(sb, target)
    else:
        focus_entry_key(sb, key)


def activate_selected(sb: Any) -> None:
    key = sb._state.selected_key
    if key:
        kind, _, target = key.partition(":")
        if kind == "task":
            sb.open_task(target)
            return
        if kind in ("agent", "diff", "file", "shell"):
            sb.open_entry(kind, target)
            return
    if sb._state.selected_task_id is not None:
        sb.open_task(sb._state.selected_task_id)


def set_title(sb: Any, text: str) -> None:
    """Update the sidebar header title."""
    with contextlib.suppress(NoMatches):
        sb.query_one("#sidebar-title", Static).update(text)


def apply_page(sb: Any) -> None:
    """Show the overview or detail page matching the active tab."""
    detail = sb.page == "detail"
    with contextlib.suppress(NoMatches):
        sb.query_one("#sidebar-detail", Vertical).display = detail
        sb.query_one("#sidebar-overview", Vertical).display = not detail
        sb.query_one("#sidebar-tabbar", HorizontalScroll).display = bool(sb.tabs)
    from sake.app.tui.views.sidebar.preview import render_hints

    render_hints(sb)


def render_task_rows(sb: Any) -> int:
    from sake.app.tui.views.sidebar.rows import sync_rows

    if not sb.is_mounted:
        return 0
    with contextlib.suppress(NoMatches):
        container = sb.query_one("#sidebar-task-rows", Vertical)
        width = container.content_size.width or max(8, sb._outer_width() - 1)
        sync_rows(container, sb._tasks, sb._state.selected_task_id, width)
        return width
    return 0


__all__ = [
    "GROUP_ORDER",
    "GroupHeader",
    "activate_selected",
    "agent_entry_text",
    "apply_entry_selection",
    "apply_page",
    "change_entry_text",
    "entry_keys",
    "file_entry_text",
    "focus_detail",
    "focus_entry_key",
    "focus_selected",
    "focus_task",
    "focused_entry_key",
    "group_header_text",
    "move_selection",
    "note_selected_key",
    "ordered_tasks",
    "overview_signature",
    "rebuild_groups",
    "render_overview",
    "render_task_rows",
    "select_task",
    "set_title",
    "sync_selection",
    "task_by_id",
]
