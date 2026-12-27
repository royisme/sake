"""Task row widgets and in-place row rendering for the sidebar."""

from __future__ import annotations

import contextlib
from typing import Any
from weakref import WeakSet

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.widgets import Static

from sake.app.tui.textutil import truncate_plain

_STATUS_SYMBOLS = {"done": "✓", "in_progress": ">", "abandoned": "×"}  # noqa: RUF001
_ROW_PADDING = 2


def flatten_tasks(tasks: list[Any]) -> list[tuple[Any, int]]:
    """Return tasks in tree order with their nesting depth."""
    by_parent: dict[str | None, list[Any]] = {}
    for task in tasks:
        by_parent.setdefault(getattr(task, "parent_id", None), []).append(task)
    ordered: list[tuple[Any, int]] = []

    def emit(parent_id: str | None, depth: int) -> None:
        for task in by_parent.get(parent_id, []):
            ordered.append((task, depth))
            emit(task.id, depth + 1)

    emit(None, 0)
    seen = {id(task) for task, _ in ordered}
    ordered.extend(
        (task, str(task.id).count(".")) for task in tasks if id(task) not in seen
    )
    return ordered


def _take_cells(text: str, budget: int) -> tuple[str, str]:
    """Split ``text`` into a fitting head and the remainder by cell width."""
    if budget <= 0:
        return "", text
    used = 0
    for index, char in enumerate(text):
        width = cell_len(char)
        if used + width > budget:
            return text[:index], text[index:]
        used += width
    return text, ""


def row_text(task: Any, depth: int, *, selected: bool, content_width: int) -> str:
    """Render one task row within ``content_width`` cells plus row padding."""
    symbol = _STATUS_SYMBOLS.get(str(task.status), "-")
    prefix = f"{'  ' * depth}{symbol} {task.id} "
    available = max(0, content_width - _ROW_PADDING)
    summary = str(task.summary)
    if not selected:
        return prefix + truncate_plain(summary, max(0, available - cell_len(prefix)))
    first_budget = max(0, available - cell_len(prefix))
    first, rest = _take_cells(summary, first_budget)
    if not rest:
        return prefix + first
    indent = " " * cell_len(prefix)
    second_budget = max(0, available - cell_len(indent))
    return prefix + first + "\n" + indent + truncate_plain(rest, second_budget)


class TaskRow(Static):
    """One focusable, clickable task row."""

    can_focus = True

    DEFAULT_CSS = """
    TaskRow {
        height: auto;
        padding: 0 1;
        color: $text-muted;
    }
    TaskRow:focus {
        background: $surface;
        color: $foreground;
    }
    TaskRow.-selected {
        text-style: bold;
    }
    """

    def __init__(self, task_id: str, content: str = "", **kwargs: Any) -> None:
        self.task_id = task_id
        super().__init__(content, markup=False, **kwargs)

    def _sidebar(self) -> Any | None:
        with contextlib.suppress(Exception):
            return self.app.query_one("#sidebar")
        return None

    def _blocked(self) -> bool:
        from sake.app.tui.focus_router import has_blocking_overlay, return_focus

        if has_blocking_overlay(self.app):
            return_focus(self.app)
            return True
        return False

    def on_click(self, event: events.Click) -> None:
        event.stop()
        if self._blocked():
            return
        sidebar = self._sidebar()
        if sidebar is not None:
            sidebar.open_task(self.task_id)

    def on_focus(self, _event: events.Focus) -> None:
        sidebar = self._sidebar()
        if sidebar is not None:
            sidebar.note_selected_key(f"task:{self.task_id}")

    def on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            if self._blocked():
                return
            sidebar = self._sidebar()
            if sidebar is not None:
                sidebar.open_task(self.task_id)


def sync_rows(
    container: Any,
    tasks: list[Any],
    selected_id: str | None,
    content_width: int,
) -> None:
    """Reuse existing rows by task id, adding/removing only differing rows."""
    flattened = flatten_tasks(tasks)
    desired = [task.id for task, _ in flattened]
    queried = list(container.query(TaskRow))
    queried_obj_ids = {id(row) for row in queried}
    pending: WeakSet[TaskRow] = (
        getattr(container, "_pending_row_removals", None) or WeakSet()
    )
    pending = WeakSet(row for row in pending if id(row) in queried_obj_ids)
    container._pending_row_removals = pending
    existing = {row.task_id: row for row in queried if row not in pending}
    for task_id, row in list(existing.items()):
        if task_id not in desired:
            container.remove_children([row])
            pending.add(row)
            existing.pop(task_id)
    for position, (task, depth) in enumerate(flattened):
        selected = task.id == selected_id
        text = row_text(task, depth, selected=selected, content_width=content_width)
        row = existing.get(task.id)
        if row is None:
            row = TaskRow(task.id, text)
            before = next(
                (
                    existing[future.id]
                    for future in (t for t, _ in flattened[position + 1 :])
                    if future.id in existing
                ),
                None,
            )
            if before is not None:
                container.mount(row, before=before)
            else:
                container.mount(row)
            existing[task.id] = row
        else:
            row.update(text)
        row.set_class(selected, "-selected")
    desired_active = [task_id for task_id in desired if task_id in existing]
    current = [
        row.task_id
        for row in container.query(TaskRow)
        if row not in pending and row.task_id in existing
    ]
    if current != desired_active:
        ordered = [existing[task_id] for task_id in desired_active]
        for index in range(1, len(ordered)):
            with contextlib.suppress(Exception):
                container.move_child(ordered[index], after=ordered[index - 1])


class SidebarRow(Static):
    """One focusable overview entry for agents, changes, files, and picker."""

    can_focus = True

    DEFAULT_CSS = """
    SidebarRow {
        height: auto;
        padding: 0 1;
        color: $text-muted;
    }
    SidebarRow:focus {
        background: $surface;
        color: $foreground;
    }
    SidebarRow.-selected {
        text-style: bold;
    }
    """

    def __init__(
        self,
        kind: str,
        target: str,
        content: str | Text = "",
        **kwargs: Any,
    ) -> None:
        self.entry_kind = kind
        self.entry_target = target
        self.key = f"{kind}:{target}"
        super().__init__(content, markup=False, **kwargs)

    def _sidebar(self) -> Any | None:
        with contextlib.suppress(Exception):
            return self.app.query_one("#sidebar")
        return None

    def _blocked(self) -> bool:
        from sake.app.tui.focus_router import has_blocking_overlay, return_focus

        if has_blocking_overlay(self.app):
            return_focus(self.app)
            return True
        return False

    def on_click(self, event: events.Click) -> None:
        event.stop()
        if self._blocked():
            return
        sidebar = self._sidebar()
        if sidebar is not None:
            sidebar.open_entry(self.entry_kind, self.entry_target)

    def on_focus(self, _event: events.Focus) -> None:
        sidebar = self._sidebar()
        if sidebar is not None:
            sidebar.note_selected_key(self.key)

    def on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            if self._blocked():
                return
            sidebar = self._sidebar()
            if sidebar is not None:
                sidebar.open_entry(self.entry_kind, self.entry_target)


__all__ = ["SidebarRow", "TaskRow", "flatten_tasks", "row_text", "sync_rows"]
