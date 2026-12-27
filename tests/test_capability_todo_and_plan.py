"""Tests for the todo board tool and plan mode controller."""

from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.tools.registry import ToolRegistry
from sake.agent.tools.types import ToolDefinition, ToolExecutionError
from sake.capability.plan_mode import (
    PlanDocument,
    PlanModeController,
    PlanModeStatus,
    make_exit_plan_mode_tool,
)
from sake.capability.tools.todo import (
    TodoBoard,
    TodoItem,
    TodoStatus,
    TodoWriteInput,
    make_todo_tool,
)


def _item(item_id: str, status: TodoStatus = TodoStatus.PENDING) -> TodoItem:
    return TodoItem(id=item_id, content=f"do {item_id}", status=status)


async def _call(tool: ToolDefinition, payload: dict[str, Any]) -> Any:
    return await tool.handler(tool.input_model.model_validate(payload))


def test_todo_board_replace_rejects_duplicate_ids() -> None:
    board = TodoBoard()
    with pytest.raises(ValueError, match="duplicate todo ids: a"):
        board.replace([_item("a"), _item("b"), _item("a")])
    assert board.revision == 0


def test_todo_board_enforces_single_in_progress() -> None:
    board = TodoBoard()
    items = [_item("a", TodoStatus.IN_PROGRESS), _item("b", TodoStatus.IN_PROGRESS)]
    with pytest.raises(ValueError, match="at most one todo may be in_progress"):
        board.replace(items)
    parallel = TodoBoard(allow_parallel_in_progress=True)
    assert parallel.replace(items).in_progress_count == 2


def test_todo_board_replace_bumps_revision_and_counts() -> None:
    board = TodoBoard()
    board.replace([_item("a"), _item("b")])
    snapshot = board.replace(
        [
            _item("a", TodoStatus.COMPLETED),
            _item("b", TodoStatus.IN_PROGRESS),
            _item("c", TodoStatus.CANCELLED),
        ]
    )
    assert snapshot.revision == 2
    assert (snapshot.pending_count, snapshot.in_progress_count) == (0, 1)
    assert snapshot.completed_count == 1
    assert board.items == snapshot.items
    board.items[0].content = "mutated"
    assert board.items[0].content == "do a"


def test_todo_board_round_trips_through_dict() -> None:
    board = TodoBoard(reminder_after_steps=3)
    board.replace([_item("a", TodoStatus.COMPLETED), _item("b")])
    board.record_step()
    restored = TodoBoard.from_dict(
        board.to_dict(), reminder_after_steps=board.reminder_after_steps
    )
    assert restored.to_dict() == board.to_dict()
    assert restored.snapshot() == board.snapshot()


def test_todo_board_appends_tape_event() -> None:
    tape = InMemoryTape()
    board = TodoBoard(tape=tape)
    board.replace([_item("a")])
    event = tape.entries[-1]
    assert event.kind is TapeEntryKind.EVENT
    assert event.payload["type"] == "todo.updated"
    assert event.payload["data"] == board.to_dict()


def test_todo_board_reminder_resets_interval_after_firing() -> None:
    board = TodoBoard(reminder_after_steps=2)
    assert board.record_step() is None
    board.replace([_item("a")])
    assert board.record_step() is None
    reminder = board.record_step()
    assert reminder is not None
    assert reminder.startswith("<system-reminder>")
    assert reminder.endswith("</system-reminder>")
    assert "revision 1" in reminder
    assert board.record_step() is None
    assert board.record_step() is not None


def test_todo_board_silent_without_reminder_or_with_finished_board() -> None:
    assert TodoBoard().replace([_item("a")]).revision == 1
    silent = TodoBoard()
    silent.replace([_item("a")])
    assert silent.record_step() is None
    done = TodoBoard(reminder_after_steps=1)
    done.replace([_item("a", TodoStatus.COMPLETED), _item("b", TodoStatus.CANCELLED)])
    assert done.record_step() is None


async def test_todo_tool_replaces_board_and_reports_summary() -> None:
    board = TodoBoard()
    tool = make_todo_tool(board)
    assert tool.name == "todo_write"
    output = await _call(
        tool,
        {"todos": [{"id": "a", "content": "x", "status": "completed"}]},
    )
    assert "revision 1" in output.content
    assert output.metadata["completed_count"] == 1
    assert board.items == [TodoItem(id="a", content="x", status=TodoStatus.COMPLETED)]
    assert "todo_write" in [
        spec["function"]["name"] for spec in ToolRegistry([tool]).model_specs()
    ]


async def test_todo_tool_tape_binding_wins_over_board_tape() -> None:
    board_tape, tool_tape = InMemoryTape(), InMemoryTape()
    board = TodoBoard(tape=board_tape)
    tool = make_todo_tool(board, tape=tool_tape)
    await _call(tool, {"todos": [{"id": "a", "content": "x"}]})
    assert not board_tape.entries
    assert len(tool_tape.entries) == 1


async def test_todo_tool_surfaces_validation_errors() -> None:
    tool = make_todo_tool(TodoBoard())
    with pytest.raises(ToolExecutionError, match="duplicate todo ids"):
        await tool.handler(
            TodoWriteInput(todos=[_item("a"), _item("a")]),  # type: ignore[arg-type]
        )


async def test_todo_tool_accepts_plain_model_input() -> None:
    class Loose(BaseModel):
        todos: list[dict[str, Any]]

    tool = make_todo_tool(TodoBoard())
    output = await tool.handler(Loose(todos=[{"id": "a", "content": "x"}]))
    assert output.metadata["pending_count"] == 1


def test_plan_mode_hint_only_while_planning() -> None:
    controller = PlanModeController()
    assert controller.status is PlanModeStatus.INACTIVE
    assert controller.render_planning_hint() is None
    state = controller.enter()
    assert state.status is PlanModeStatus.PLANNING
    assert state.revision == 1
    assert "exit_plan_mode" in controller.render_planning_hint()
    assert controller.enter().revision == 1
    left = controller.leave()
    assert left.status is PlanModeStatus.INACTIVE
    assert left.revision == 2
    assert controller.leave().revision == 2


def test_plan_mode_events_reach_tape() -> None:
    tape = InMemoryTape()
    controller = PlanModeController(tape=tape)
    controller.enter()
    controller.leave()
    assert [entry.payload["data"]["status"] for entry in tape.entries] == [
        "planning",
        "inactive",
    ]


async def test_request_exit_rejection_keeps_planning_with_note() -> None:
    seen: list[PlanDocument] = []

    async def reviewer(plan: PlanDocument) -> tuple[bool, str | None]:
        seen.append(plan)
        return False, "add a rollback step"

    controller = PlanModeController()
    controller.enter()
    plan = PlanDocument(title="t", summary="s", steps=["a"], risks=["r"])
    state = await controller.request_exit(plan, reviewer=reviewer)
    assert seen == [plan]
    assert state.status is PlanModeStatus.PLANNING
    assert state.reviewer_note == "add a rollback step"
    assert state.current_plan == plan


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("reenter", [True, False])
async def test_request_exit_discards_a_review_of_an_earlier_plan_session(
    approved: bool, reenter: bool
) -> None:
    fired: list[bool] = []
    controller = PlanModeController(on_approved=lambda: fired.append(True))

    async def reviewer(_plan: PlanDocument) -> tuple[bool, str | None]:
        controller.leave()
        if reenter:
            controller.enter()
        return approved, None

    controller.enter()
    plan = PlanDocument(title="t", summary="s", steps=["a"])
    state = await controller.request_exit(plan, reviewer=reviewer)

    expected = PlanModeStatus.PLANNING if reenter else PlanModeStatus.INACTIVE
    assert state.status is expected
    assert fired == []


async def test_request_exit_approval_records_event() -> None:
    tape = InMemoryTape()

    async def approve(plan: PlanDocument) -> tuple[bool, str | None]:
        return True, None

    controller = PlanModeController(tape=tape)
    controller.enter()
    plan = PlanDocument(title="t", summary="s", steps=["a"], verification=["pytest"])
    state = await controller.request_exit(plan, reviewer=approve)
    assert state.status is PlanModeStatus.APPROVED
    assert state.reviewer_note is None
    assert state.revision == 2
    event = tape.entries[-1].payload
    assert event["type"] == "plan.mode"
    assert event["data"]["approved"] is True
    assert event["data"]["plan"]["verification"] == ["pytest"]


async def test_request_exit_outside_plan_mode_raises() -> None:
    async def approve(plan: PlanDocument) -> tuple[bool, str | None]:
        return True, None

    controller = PlanModeController()
    with pytest.raises(RuntimeError, match="status is inactive"):
        await controller.request_exit(
            PlanDocument(title="t", summary="s", steps=[]), reviewer=approve
        )


async def test_exit_tool_guides_when_not_planning() -> None:
    calls = 0

    async def reviewer(plan: PlanDocument) -> tuple[bool, str | None]:
        nonlocal calls
        calls += 1
        return True, None

    controller = PlanModeController()
    tool = make_exit_plan_mode_tool(controller, reviewer=reviewer)
    assert tool.name == "exit_plan_mode"
    output = await _call(tool, {"title": "t", "summary": "s", "steps": []})
    assert output.metadata == {"status": "inactive", "acted": False}
    assert "status: inactive" in output.content
    controller.enter()
    await controller.request_exit(
        PlanDocument(title="t", summary="s", steps=[]), reviewer=reviewer
    )
    output = await _call(tool, {"title": "t", "summary": "s", "steps": []})
    assert "approved" in output.content
    assert calls == 1


async def test_exit_tool_relays_rejection_note() -> None:
    async def reviewer(plan: PlanDocument) -> tuple[bool, str | None]:
        return False, "narrow the scope"

    controller = PlanModeController()
    controller.enter()
    tool = make_exit_plan_mode_tool(controller, reviewer=reviewer)
    output = await _call(tool, {"title": "t", "summary": "s", "steps": ["a"]})
    assert "keep planning" in output.content
    assert "narrow the scope" in output.content
    assert output.metadata["status"] == "planning"
    assert controller.state.current_plan == PlanDocument(
        title="t", summary="s", steps=["a"]
    )
