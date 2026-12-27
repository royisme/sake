"""Tests for P0-2 edit/write diff formatting, ActivityGroupView, and tape replay."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sake.agent.tools import ToolResult
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.diff_format import (
    DEFAULT_DIFF_PREVIEW_LINES,
    FULL_DIFF_LINES,
    format_diff_lines,
    format_diff_stats,
)
from sake.app.tui.step_format import format_step_row
from sake.app.tui.turn_state import StepRecord, StepState
from sake.app.tui.turn_view import ActivityGroupView
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    Role,
)
from sake.session import FileTapeStore


def _sample_diff(
    line_count: int = 3,
    *,
    is_new_file: bool = False,
    truncated: bool = False,
    omitted_lines: int = 0,
    long_line: bool = False,
) -> dict[str, Any]:
    lines: list[list[str]] = []
    if is_new_file:
        for idx in range(line_count):
            text = ("x" * 450) if (long_line and idx == 0) else f"line_{idx} = {idx}"
            lines.append(["+", text])
        return {
            "path": "src/new_file.py",
            "is_new_file": True,
            "added": line_count + omitted_lines,
            "removed": 0,
            "truncated": truncated,
            "omitted_lines": omitted_lines,
            "hunks": [
                {
                    "old_start": 1,
                    "old_count": 0,
                    "new_start": 1,
                    "new_count": line_count,
                    "lines": lines,
                }
            ],
        }
    lines.append([" ", "def foo():"])
    lines.append(["-", "    return 1"])
    for idx in range(max(1, line_count - 2)):
        text = ("y" * 450) if (long_line and idx == 0) else f"    return {idx + 2}"
        lines.append(["+", text])
    return {
        "path": "src/foo.py",
        "is_new_file": False,
        "added": max(1, line_count - 2) + omitted_lines,
        "removed": 1,
        "truncated": truncated,
        "omitted_lines": omitted_lines,
        "hunks": [
            {
                "old_start": 40,
                "old_count": 2,
                "new_start": 40,
                "new_count": max(2, line_count - 1),
                "lines": lines,
            }
        ],
    }


def test_format_diff_stats_and_wide_line_numbers() -> None:
    diff = _sample_diff(line_count=5)
    assert format_diff_stats(diff) == "+3 -1"

    rows = format_diff_lines(diff, width=100)
    plain = "\n".join(r.plain for r in rows)
    assert "  40 │   def foo():" in plain
    assert "  41 │ -     return 1" in plain
    assert "  41 │ +     return 2" in plain
    assert any(span.style == "red" for r in rows for span in r.spans)
    assert any(span.style == "green" for r in rows for span in r.spans)

    no_color_rows = format_diff_lines(
        diff, width=100, theme=SimpleNamespace(no_color=True)
    )
    assert all(span.style == "" for r in no_color_rows for span in r.spans)
    assert any("-     return 1" in r.plain for r in no_color_rows)


def test_format_diff_narrow_40_cols_soft_wraps_without_line_numbers() -> None:
    diff = _sample_diff(line_count=3, long_line=True)
    rows = format_diff_lines(diff, width=40)
    assert not any("40 │" in r.plain for r in rows)
    assert rows[0].plain.startswith("  │   def foo():")
    assert rows[1].plain.startswith("  │ - ")
    plus_rows = [r for r in rows if "│ + " in r.plain or r.plain.startswith("  │   y")]
    assert len(plus_rows) > 2
    assert plus_rows[1].plain.startswith("  │   ")
    assert any(r.plain.endswith("…") for r in rows)
    assert max(len(r.plain) for r in rows) <= 38


def test_new_file_diff_shows_plus_only() -> None:
    diff = _sample_diff(line_count=4, is_new_file=True)
    assert format_diff_stats(diff) == "+4"
    rows = format_diff_lines(diff, width=90)
    assert all("│ + " in r.plain for r in rows)


def test_activity_group_view_folds_12_lines_and_ctrl_o_expands_120_colored() -> None:
    diff = _sample_diff(line_count=130, truncated=True, omitted_lines=15)
    step = StepRecord(
        call_id="c1",
        tool_name="edit",
        args_summary="src/foo.py",
        state=StepState.DONE,
        duration_s=0.045,
        diff=diff,
    )

    folded_row = format_step_row(step, 100)
    assert "+143 -1" in folded_row.plain
    assert "45ms" in folded_row.plain

    narrow_row = format_step_row(step, 40)
    assert "+143 -1" in narrow_row.plain
    assert "45ms" not in narrow_row.plain

    preview = ActivityGroupView.build_text(
        [step],
        expanded=True,
        full_output=False,
        width=100,
        theme=None,  # type: ignore[arg-type]
    )
    expected_preview_hint = (
        f"… +{130 - DEFAULT_DIFF_PREVIEW_LINES + 15} more lines (Ctrl+O expand)"
    )
    assert expected_preview_hint in preview.plain
    assert "return 11" in preview.plain
    assert "return 50" not in preview.plain

    full = ActivityGroupView.build_text(
        [step],
        expanded=True,
        full_output=True,
        width=100,
        theme=None,  # type: ignore[arg-type]
    )
    assert f"… +{130 - FULL_DIFF_LINES + 15} more lines (truncated)" in full.plain
    assert "return 50" in full.plain
    assert any(span.style == "green" for span in full.spans)


@pytest.mark.asyncio
async def test_tape_replay_restores_step_diff_and_renders_activity_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, title="diff-replay")
    diff = _sample_diff(line_count=18)

    record.tape.append_user("update foo")
    record.tape.append_assistant_response(
        CompletionResponse(
            id="r1",
            model="test-model",
            choices=[
                Choice(
                    index=0,
                    message=Message(
                        role=Role.ASSISTANT,
                        content=None,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call-edit-1",
                                type="function",
                                function=Function(
                                    name="edit",
                                    arguments='{"path": "src/foo.py"}',
                                ),
                            )
                        ],
                    ),
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
        )
    )
    record.tape.append_tool_result(
        ToolResult(
            tool_call_id="call-edit-1",
            tool_name="edit",
            content="edited src/foo.py",
            status="ok",
            metadata={"path": "src/foo.py", "diff": diff},
        )
    )
    record.tape.append_assistant_response(
        CompletionResponse(
            id="r2",
            model="test-model",
            choices=[
                Choice(
                    index=0,
                    message=Message(role=Role.ASSISTANT, content="Done."),
                    finish_reason=FinishReason.STOP,
                )
            ],
        )
    )

    runtime = build_app_runtime(
        tmp_path, store=store, session_id=record.meta.id, trusted=True
    )
    app = SakeApp(runtime=runtime, workspace=tmp_path, trusted=True)
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        groups = list(app.query(ActivityGroupView))
        assert len(groups) == 1
        group = groups[0]
        assert len(group.steps) == 1
        assert group.steps[0].diff == diff

        group.toggle_expand()
        await pilot.pause()
        preview_plain = str(group.render())
        assert "40 │   def foo():" in preview_plain
        assert "Ctrl+O expand" in preview_plain

        await pilot.press("ctrl+o")
        await pilot.pause()
        full_plain = str(group.render())
        assert "return 17" in full_plain
