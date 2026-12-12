"""Whole-board task list tool with a stale-board reminder."""

from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel

from sake.agent.runtime.tape import TapeEntryKind
from sake.agent.tools.types import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.tools.utils import coerce_input


class TodoStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class TodoItem(BaseModel):
    id: str
    content: str
    status: TodoStatus = TodoStatus.PENDING
    priority: Literal["low", "medium", "high"] = "medium"


class TodoWriteInput(BaseModel):
    todos: list[TodoItem]


class TodoSnapshot(BaseModel):
    revision: int
    items: list[TodoItem]
    pending_count: int
    in_progress_count: int
    completed_count: int


class TodoBoard:
    """Revisable task board; every ``replace`` swaps the whole list."""

    def __init__(
        self,
        *,
        allow_parallel_in_progress: bool = False,
        reminder_after_steps: int = 0,
        tape: Any | None = None,
    ) -> None:
        self.allow_parallel_in_progress = allow_parallel_in_progress
        self.reminder_after_steps = reminder_after_steps
        self._tape = tape
        self._items: list[TodoItem] = []
        self._revision = 0
        self._steps_since_update = 0

    def bind_tape(self, tape: Any) -> None:
        self._tape = tape

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def items(self) -> list[TodoItem]:
        return [item.model_copy(deep=True) for item in self._items]

    def snapshot(self) -> TodoSnapshot:
        statuses = [item.status for item in self._items]
        return TodoSnapshot(
            revision=self._revision,
            items=list(self._items),
            pending_count=statuses.count(TodoStatus.PENDING),
            in_progress_count=statuses.count(TodoStatus.IN_PROGRESS),
            completed_count=statuses.count(TodoStatus.COMPLETED),
        )

    def replace(self, items: Sequence[TodoItem]) -> TodoSnapshot:
        board_items = [item.model_copy(deep=True) for item in items]
        ids = [item.id for item in board_items]
        duplicates = sorted({item_id for item_id in ids if ids.count(item_id) > 1})
        if duplicates:
            msg = f"duplicate todo ids: {', '.join(duplicates)}"
            raise ValueError(msg)
        in_progress = [
            item for item in board_items if item.status is TodoStatus.IN_PROGRESS
        ]
        if not self.allow_parallel_in_progress and len(in_progress) > 1:
            msg = "at most one todo may be in_progress"
            raise ValueError(msg)
        self._items = board_items
        self._revision += 1
        self._steps_since_update = 0
        if self._tape is not None:
            self._tape.append(
                TapeEntryKind.EVENT,
                {"type": "todo.updated", "data": self.to_dict()},
            )
        return self.snapshot()

    def record_step(self) -> str | None:
        if all(
            item.status in (TodoStatus.COMPLETED, TodoStatus.CANCELLED)
            for item in self._items
        ):
            return None
        self._steps_since_update += 1
        if self.reminder_after_steps <= 0:
            return None
        if self._steps_since_update < self.reminder_after_steps:
            return None
        self._steps_since_update = 0
        snapshot = self.snapshot()
        return (
            "<system-reminder>"
            f"Todo list untouched for {self.reminder_after_steps} steps "
            f"(revision {snapshot.revision}): "
            f"{snapshot.pending_count} pending, {snapshot.in_progress_count} in "
            f"progress, {snapshot.completed_count} completed. Call todo_write to "
            "advance statuses or add newly discovered tasks."
            "</system-reminder>"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self._revision,
            "items": [item.model_dump(mode="json") for item in self._items],
            "steps_since_update": self._steps_since_update,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        allow_parallel_in_progress: bool = False,
        reminder_after_steps: int = 0,
        tape: Any | None = None,
    ) -> "TodoBoard":
        board = cls(
            allow_parallel_in_progress=allow_parallel_in_progress,
            reminder_after_steps=reminder_after_steps,
            tape=tape,
        )
        board._items = [TodoItem.model_validate(item) for item in data["items"]]
        board._revision = int(data["revision"])
        board._steps_since_update = int(data.get("steps_since_update", 0))
        return board


def make_todo_tool(board: TodoBoard, *, tape: Any | None = None) -> ToolDefinition:
    """Return the ``todo_write`` tool; ``tape`` receives ``todo.updated`` events."""
    if tape is not None:
        board.bind_tape(tape)

    async def handler(input_data: BaseModel, context: Any = None) -> ToolOutput:
        data = coerce_input(input_data, TodoWriteInput)
        try:
            snapshot = board.replace(data.todos)
        except ValueError as exc:
            raise ToolExecutionError(str(exc)) from exc
        return ToolOutput(
            content=_summary(snapshot),
            metadata=snapshot.model_dump(mode="json", exclude={"items"}),
        )

    return ToolDefinition(
        name="todo_write",
        description=(
            "Replace the whole task list. Exactly one item may be in_progress; "
            "mark items completed as you go and add newly discovered tasks."
        ),
        input_model=TodoWriteInput,
        handler=handler,
        side_effect=ToolSideEffect.NONE,
        permission=ToolPermission.READ_WORKSPACE,
    )


def _summary(snapshot: TodoSnapshot) -> str:
    return (
        f"Todo list updated (revision {snapshot.revision}): "
        f"{snapshot.pending_count} pending, "
        f"{snapshot.in_progress_count} in progress, "
        f"{snapshot.completed_count} completed."
    )
