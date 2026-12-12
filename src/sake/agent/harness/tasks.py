"""Tree-structured task ledger (model-owned, tape-persisted).

A hierarchical task system (``T1``, ``T1.2``, ``T1.2.3``) that the model
manages via a ``task`` tool and the user via a ``/task`` command. State is
persisted as tape ``EVENT`` entries (``type="task"``) and reconstructed on load
by scanning the tape — file-first, no SQLite (see ``memory.md``).

EVENT entries are replay-excluded (not in ``ReplayEntryKind``), so the raw task
event log never reaches the provider directly; instead the ledger is rendered
into the system message via ``refresh_task_ledger`` (budgeted, see
``mimo-context-tasks-subagents.md`` §1/§3). Because the log lives on the tape,
task state survives compaction (compaction is a view change, not deletion).

Design mirrors MiMo-Code's task registry (hierarchical ids, ``next_child_id``
max+1, status icons) but stores events on the append-only tape rather than in a
relational table.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from sake.agent.runtime.tape import TapeEntry, TapeEntryKind

TaskStatus = Literal["open", "in_progress", "done", "abandoned"]

# Display glyph per status (matches MiMo-Code's task-item rendering).
_STATUS_ICON: dict[TaskStatus, str] = {
    "open": "🔵",
    "in_progress": "🔄",
    "done": "✅",
    "abandoned": "❌",
}

# Hierarchical id validator: T1, T1.2, T1.2.3, ...
_TASK_ID_RE = re.compile(r"^T\d+(\.\d+)*$")
# Terminal states — no further transitions out.
_TERMINAL: frozenset[TaskStatus] = frozenset({"done", "abandoned"})


@dataclass
class Task:
    """One node in the task tree."""

    id: str
    summary: str
    status: TaskStatus = "open"
    parent_id: str | None = None


def _depth(task_id: str) -> int:
    """Nesting depth from the dotted id (T1 → 0, T1.2 → 1, T1.2.3 → 2)."""
    return task_id.count(".")


def _is_valid_id(task_id: str) -> bool:
    return bool(_TASK_ID_RE.match(task_id))


@dataclass
class TaskLedger:
    """In-memory task tree, reconstructable from the tape event log.

    ``tasks`` is insertion-ordered (creation order); tree structure is derived
    from ``parent_id`` at render time, same as MiMo-Code groups by parent.
    """

    tasks: list[Task] = field(default_factory=list)

    # ------------------------------------------------------------------ queries

    def get(self, task_id: str) -> Task | None:
        return next((t for t in self.tasks if t.id == task_id), None)

    def is_empty(self) -> bool:
        return not self.tasks

    def open_tasks(self) -> list[Task]:
        """Tasks not in a terminal state (open / in_progress).

        Used by the stop-gate to decide whether to nudge the model before it
        stops with unfinished work.
        """
        return [t for t in self.tasks if t.status not in _TERMINAL]

    def next_child_id(self, parent_id: str | None = None) -> str:
        """Next sibling id under ``parent_id`` (or top-level if None).

        Mirrors MiMo-Code ``nextChildId``: max existing sibling number + 1.
        """
        if parent_id is None:
            prefix = "T"
            siblings = [t.id for t in self.tasks if t.parent_id is None]
            tails = [
                int(t[len(prefix) :]) for t in siblings if t[len(prefix) :].isdigit()
            ]
        else:
            prefix = f"{parent_id}."
            siblings = [t.id for t in self.tasks if t.parent_id == parent_id]
            tails = [
                int(t[len(prefix) :]) for t in siblings if t[len(prefix) :].isdigit()
            ]
        return f"{prefix}{max(tails) + 1 if tails else 1}"

    # -------------------------------------------------------------- mutations

    def create(
        self,
        summary: str,
        parent_id: str | None = None,
        *,
        replay_id: str | None = None,
    ) -> tuple[str | None, str]:
        """Create a task, assign a hierarchical id, and return ``(new_id, status)``.

        Live callers omit ``replay_id`` so the ledger assigns the next sequential
        id.  ``from_tape`` passes ``replay_id`` to adopt the id that was recorded
        at creation time, ensuring replays reproduce the original tree exactly
        rather than renumbering.

        Returns ``(None, error_message)`` without mutating state on:
        - unknown parent (``parent_id`` given but not in the ledger), or
        - duplicate id (idempotent replay guard: a re-replayed create is a no-op).
        """
        if parent_id is not None and self.get(parent_id) is None:
            return None, f"parent {parent_id} not found"
        new_id = replay_id if replay_id is not None else self.next_child_id(parent_id)
        if self.get(new_id) is not None:
            return None, f"{new_id} already exists"
        self.tasks.append(Task(id=new_id, summary=summary, parent_id=parent_id))
        return new_id, f"created {new_id}: {summary}"

    def apply(
        self,
        action: str,
        *,
        id: str | None = None,
        summary: str | None = None,
        parent_id: str | None = None,
    ) -> str:
        """Apply one task mutation; return a short status line for the caller.

        Idempotent on terminal re-transition (re-completing a done task is a
        no-op, mirroring MiMo-Code's ``start`` guards). The caller is expected
        to also persist the event to the tape (see ``record``).

        For ``create``, ``id`` is treated as a ``replay_id`` (the recorded id
        from a prior live create).  Live creates that have not yet been recorded
        should pass ``id=None`` so the ledger assigns the next sequential id;
        replay passes the recorded id so the tree is reproduced exactly.
        """
        if action == "create":
            return self.create(summary or "(untitled task)", parent_id, replay_id=id)[1]
        if action == "rename":
            return self._rename(id, summary or "")
        if action == "start":
            return self._set_status(id, "in_progress")
        if action == "complete":
            return self._set_status(id, "done")
        if action == "abandon":
            return self._set_status(id, "abandoned")
        return f"unknown action: {action}"

    def _rename(self, task_id: str | None, summary: str) -> str:
        if task_id is None:
            return "rename requires an id"
        task = self.get(task_id)
        if task is None:
            return f"{task_id} not found"
        task.summary = summary
        return f"renamed {task_id}"

    def _set_status(self, task_id: str | None, status: TaskStatus) -> str:
        if task_id is None:
            return f"{status} requires an id"
        task = self.get(task_id)
        if task is None:
            return f"{task_id} not found"
        if task.status in _TERMINAL:
            return f"{task_id} already {task.status}"
        task.status = status
        return f"{task_id} → {status}"

    # ----------------------------------------------------------------- render

    def render(self) -> str:
        """Render the ledger as an indented tree for system-message injection.

        Top-level tasks on their own line; children nested under a parent.
        Terminal tasks (done/abandoned) are included so the model sees what's
        finished — but the caller's token cap (§1) bounds total size.
        """
        if not self.tasks:
            return ""
        by_parent: dict[str | None, list[Task]] = {}
        for t in self.tasks:
            by_parent.setdefault(t.parent_id, []).append(t)

        lines = ["Tasks:"]

        def emit(parent_id: str | None, depth: int) -> None:
            children = by_parent.get(parent_id, [])
            for task in children:
                indent = "  " * depth
                icon = _STATUS_ICON[task.status]
                lines.append(f"{indent}{icon} {task.id} {task.summary}")
                emit(task.id, depth + 1)

        emit(None, 1)
        return "\n".join(lines)

    def tree_lines(self) -> tuple[str, list[str]]:
        """Return (header, child_lines) for the TUI ``TaskTree`` widget.

        Same grouping as :meth:`render` but structured for the widget's
        ``update_children(header, children)`` API: the header is ``"Tasks:"``
        and each child line is a formatted task (icon + id + summary, already
        indented by depth). Returns ``("", [])`` when empty so the caller can
        hide the widget.
        """
        if not self.tasks:
            return "", []
        by_parent: dict[str | None, list[Task]] = {}
        for t in self.tasks:
            by_parent.setdefault(t.parent_id, []).append(t)
        lines: list[str] = []

        def emit(parent_id: str | None, depth: int) -> None:
            for task in by_parent.get(parent_id, []):
                indent = "  " * depth
                icon = _STATUS_ICON[task.status]
                lines.append(f"{indent}{icon} {task.id} {task.summary}")
                emit(task.id, depth + 1)

        emit(None, 0)
        return "Tasks:", lines

    # ------------------------------------------------------- tape persistence

    @classmethod
    def from_tape(cls, entries: Iterable[TapeEntry]) -> TaskLedger:
        """Reconstruct a ledger by replaying task EVENT entries.

        EVENT payload shape (set by ``record``):
        ``{"type": "task", "data": {"action": ..., "id": ..., "summary": ...,
        "parent_id": ...}}``.

        Correctness rests on the recorded ``id`` field in create payloads: live
        creates record the ledger-assigned id so that replay adopts it exactly via
        ``replay_id``, reproducing the original tree rather than renumbering.
        Double-replaying the same create entry is a no-op (duplicate guard in
        :meth:`create`).  Old tapes whose create payloads carry ``id=None`` fall
        back to sequential assignment for back-compatibility.
        """
        ledger = cls()
        for entry in entries:
            if entry.kind != TapeEntryKind.EVENT:
                continue
            if entry.payload.get("type") != "task":
                continue
            data: dict[str, Any] = entry.payload.get("data") or {}
            ledger.apply(
                str(data.get("action", "")),
                id=data.get("id"),
                summary=data.get("summary"),
                parent_id=data.get("parent_id"),
            )
        return ledger


def record(
    tape: Any,
    *,
    action: str,
    id: str | None = None,
    summary: str | None = None,
    parent_id: str | None = None,
) -> None:
    """Persist one task mutation as a tape EVENT entry.

    ``tape`` is the ``RuntimeSession.tape`` (InMemoryTape / FileTape); the call
    site keeps the in-memory ``TaskLedger`` and the persisted log in lockstep by
    calling ``apply`` then ``record`` with the same fields.
    """
    tape.append_event(
        "task",
        {"action": action, "id": id, "summary": summary, "parent_id": parent_id},
    )


__all__ = ["Task", "TaskLedger", "TaskStatus", "record"]
