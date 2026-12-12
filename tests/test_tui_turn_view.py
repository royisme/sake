"""Tests for turn-centric transcript widgets and role labels."""

from __future__ import annotations

from typing import Any

import pytest
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widget import Widget

from sake.app.tui import render as render_module
from sake.app.tui.step_format import format_step_duration
from sake.app.tui.theme import get_theme
from sake.app.tui.turn_state import (
    StepRecord,
    StepState,
    TurnRecord,
    TurnState,
)
from sake.app.tui.turn_view import (
    ActivityGroupView,
    ThinkingBlock,
    TurnDivider,
    TurnHeader,
)

THEME = get_theme()


class _WidgetApp(App[None]):
    def __init__(self, widget: Widget) -> None:
        super().__init__()
        self._test_widget = widget

    def compose(self) -> ComposeResult:
        yield self._test_widget


def _plain(widget: Widget) -> str:
    renderable = getattr(widget, "_renderable", None)
    if isinstance(renderable, Text):
        return renderable.plain
    visual = widget.render()
    plain = getattr(visual, "plain", None)
    return plain if isinstance(plain, str) else str(visual)


def _turn(state: TurnState, **overrides: Any) -> TurnRecord:
    fields: dict[str, Any] = dict(
        turn_number=1,
        user_prompt="你没有内置 fetch 工具吗？",  # noqa: RUF001
        started_wall="19:18",
        started_at=100.0,
        state=state,
    )
    fields.update(overrides)
    return TurnRecord(**fields)


def _step(
    call_id: str = "c1",
    *,
    state: StepState = StepState.RUNNING,
    tool_name: str = "bash",
    args_summary: str = "rtk ls",
    **overrides: Any,
) -> StepRecord:
    return StepRecord(
        call_id=call_id,
        tool_name=tool_name,
        args_summary=args_summary,
        state=state,
        started_at=100.0,
        **overrides,
    )


def test_role_tag_user_and_assistant() -> None:
    user = render_module.role_tag("user")
    assert _plain(user) == "› you"  # noqa: RUF001
    assistant = render_module.role_tag("assistant")
    assert _plain(assistant) == "✦ sake"
    system = render_module.role_tag("system")
    assert _plain(system).startswith("•")


def test_turn_divider_builds_line() -> None:
    divider = TurnDivider("19:18")
    text = divider._build(THEME, 40)
    assert text.plain.startswith("─")
    assert text.plain.endswith("19:18")
    assert "Turn" not in text.plain
    assert len(text.plain) >= 20


def test_turn_header_thinking() -> None:
    text = TurnHeader.build_text(_turn(TurnState.THINKING), 100, THEME, elapsed_s=2.1)
    assert text.plain == "✦ sake  ◐ Thinking  2.1s"


def test_turn_header_running_wide_and_narrow() -> None:
    steps = [
        _step("c1", state=StepState.DONE),
        _step("c2"),
        _step("c3", state=StepState.QUEUED),
    ]
    turn = _turn(TurnState.RUNNING, steps=steps)
    wide = TurnHeader.build_text(turn, 100, THEME)
    assert wide.plain == "✦ sake  ● Running  Step 2/3"
    narrow = TurnHeader.build_text(turn, 60, THEME)
    assert narrow.plain == "✦ sake  ● 2/3"
    explicit = TurnHeader.build_text(turn, 100, THEME, step_index=3)
    assert "Step 3/3" in explicit.plain


def test_turn_header_awaiting() -> None:
    text = TurnHeader.build_text(_turn(TurnState.AWAITING), 100, THEME)
    assert text.plain == "✦ sake  ◆ Awaiting approval"


def test_turn_header_done_tokens_and_duration() -> None:
    turn = _turn(TurnState.DONE, duration_s=7.9, token_in=44900, token_out=1700)
    text = TurnHeader.build_text(turn, 100, THEME)
    assert text.plain == "✦ sake  ✓ Done  · 7.9s · ↑44.9k ↓1.7k"
    bare = TurnHeader.build_text(_turn(TurnState.DONE), 100, THEME)
    assert bare.plain == "✦ sake  ✓ Done"


def test_turn_header_failed_and_interrupted() -> None:
    failed = TurnHeader.build_text(_turn(TurnState.FAILED), 100, THEME)
    assert failed.plain == "✦ sake  ✗ Step failed  Paused — waiting for your action"
    steps = [_step(state=StepState.DONE), _step("c2")]
    turn = _turn(TurnState.INTERRUPTED, steps=steps)
    interrupted = TurnHeader.build_text(turn, 100, THEME)
    assert "⊘ Interrupted" in interrupted.plain
    assert "Kept 1/2 steps · may have changes (bash)" in interrupted.plain
    ro_steps = [
        _step("c1", state=StepState.DONE, tool_name="read", args_summary="a.py"),
        _step("c2", tool_name="grep", args_summary="pattern=x"),
    ]
    ro_turn = _turn(TurnState.INTERRUPTED, steps=ro_steps)
    ro_text = TurnHeader.build_text(ro_turn, 100, THEME)
    assert "Kept 1/2 steps · no files written" in ro_text.plain


def test_thinking_block_live_summary_and_finish() -> None:
    block = ThinkingBlock()
    block.append_delta("first line\n")
    block.append_delta("last line here")
    assert block.text == "first line\nlast line here"
    assert not block.finished
    live = block._build(THEME, 80)
    assert live.plain == "┆ last line here"
    long_block = ThinkingBlock()
    long_block.append_delta("x" * 200)
    long_live = long_block._build(THEME, 80)
    assert long_live.plain.endswith("…")
    assert not long_live.plain.endswith("……")
    assert long_live.plain.count("…") == 1
    block.finish(duration_s=2.0)
    assert block.finished
    done = block._build(THEME, 80)
    assert done.plain == "✓ Thought 2.0s   Ctrl+O show reasoning"
    block.toggle_expand()
    assert block.expanded
    expanded = block._build(THEME, 80)
    assert "Ctrl+O hide reasoning" in expanded.plain
    assert "first line" in expanded.plain
    block.set_expanded(False)
    assert not block.expanded


def test_thinking_block_expanded_while_streaming() -> None:
    block = ThinkingBlock()
    block.append_delta("alpha\nbeta")
    block.set_expanded(True)
    text = block._build(THEME, 80)
    assert text.plain.splitlines() == ["┆ alpha", "┆ beta"]


def test_activity_group_auto_collapse_and_manual_toggle() -> None:
    view = ActivityGroupView()
    assert view.expanded
    view.upsert_step(_step())
    assert view.expanded
    view.upsert_step(_step(state=StepState.DONE, exit_code=0, duration_s=0.1))
    assert not view.expanded
    view.toggle_expand()
    assert view.expanded
    view.upsert_step(_step(state=StepState.DONE, exit_code=0, duration_s=0.1))
    assert view.expanded


def test_activity_group_stays_expanded_on_failure() -> None:
    view = ActivityGroupView()
    view.upsert_step(
        _step(state=StepState.FAILED, error_reason="boom", output_lines=["err out"])
    )
    assert view.expanded
    text = ActivityGroupView.build_text(
        view.steps, expanded=True, full_output=False, width=100, theme=THEME
    )
    assert "boom" in text.plain
    assert "Activity · 1 step" in text.plain
    assert "Enter" not in text.plain


def test_activity_group_running_tail() -> None:
    step = _step(output_lines=["one", "two"], full_output="one\ntwo\nthree\nfour")
    view = ActivityGroupView()
    view.upsert_step(step)
    text = ActivityGroupView.build_text(
        view.steps, expanded=True, full_output=False, width=100, theme=THEME
    )
    assert "│ two" in text.plain
    assert "│ three" not in text.plain
    on_click_view = ActivityGroupView()
    on_click_view.on_click()
    assert not on_click_view.expanded


def test_activity_group_full_output_toggle() -> None:
    step = _step(
        state=StepState.DONE,
        exit_code=0,
        duration_s=0.1,
        full_output="\n".join(f"line {i}" for i in range(50)),
    )
    view = ActivityGroupView()
    view.upsert_step(step)
    assert not view.expanded
    view.toggle_full_output()
    assert view.full_output
    assert view.expanded
    text = ActivityGroupView.build_text(
        view.steps, expanded=True, full_output=True, width=100, theme=THEME
    )
    assert "line 39" in text.plain
    assert "line 49" not in text.plain
    view.set_full_output(False)
    assert not view.full_output


def test_activity_group_no_color_safe() -> None:
    theme = get_theme(no_color=True)
    assert theme.no_color
    step = _step(state=StepState.DONE, exit_code=0, duration_s=0.1, line_count=2)
    text = ActivityGroupView.build_text(
        [step], expanded=True, full_output=False, width=100, theme=theme
    )
    assert "bash" in text.plain
    assert "exit 0" in text.plain
    assert all(
        not span.style for span in text.spans if span.style not in ("bold", "italic")
    )


@pytest.mark.asyncio
async def test_pilot_thinking_and_activity_render() -> None:
    thinking = ThinkingBlock()
    activity = ActivityGroupView()

    class _TwoApp(App[None]):
        def compose(self) -> ComposeResult:
            yield thinking
            yield activity

    app2 = _TwoApp()
    async with app2.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        thinking.append_delta("reasoning step")
        await pilot.pause()
        assert "reasoning step" in _plain(thinking)
        activity.upsert_step(_step(output_lines=["tail line"]))
        await pilot.pause()
        assert "tail line" in _plain(activity)
        assert activity.expanded
        activity.upsert_step(
            _step(state=StepState.DONE, exit_code=0, duration_s=0.1, line_count=1)
        )
        await pilot.pause()
        assert not activity.expanded
        assert "Activity · 1 step" in _plain(activity)
        assert "Enter" not in _plain(activity)
        await pilot.click(ActivityGroupView)
        await pilot.pause()
        assert activity.expanded


def test_duration_helper_reused() -> None:
    assert format_step_duration(2.0) == "2.0s"
