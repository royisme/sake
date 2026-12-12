"""Tests for the turn/step state machine and fixed-column step formatting."""

from types import SimpleNamespace

import pytest
from rich.cells import cell_len

from sake.app.tui.step_format import (
    format_activity_header,
    format_step_duration,
    format_step_row,
    format_step_tail,
    format_turn_divider,
    pad_left,
    pad_right,
    truncate_cols,
)
from sake.app.tui.turn_state import (
    StepRecord,
    StepState,
    TurnState,
    TurnStateMachine,
    extract_wrote_file,
    first_line_summary,
    interrupted_summary,
    step_counts_summary,
    summarize_tool_args,
)

_COLORS = {
    "code_identifier": "cyan",
    "fg": "white",
    "muted": "grey50",
    "red": "red",
    "orange": "dark_orange",
    "yellow": "yellow",
    "green": "green",
    "blue": "blue",
    "magenta": "magenta",
}

_STATES = {
    "idle": ("○", "muted", "Ready"),
    "queued": ("○", "muted", "Queued"),
    "thinking": ("◐", "magenta", "Thinking"),
    "running": ("●", "blue", "Running"),
    "awaiting": ("◆", "yellow", "Awaiting"),
    "done": ("✓", "green", "Done"),
    "failed": ("✗", "red", "Failed"),
    "interrupted": ("⊘", "orange", "Interrupted"),
    "denied": ("⊘", "yellow", "Denied"),
}


class FakeTheme:
    no_color: bool = False

    def get(self, role_or_token: str) -> str:
        return _COLORS.get(role_or_token, role_or_token)

    def style(
        self,
        fg: str | None = None,
        *,
        bg: str | None = None,
        bold: bool = False,
        italic: bool = False,
    ) -> str:
        parts = [part for part in (fg, bg and f"on {bg}") if part]
        if bold:
            parts.append("bold")
        if italic:
            parts.append("italic")
        return " ".join(parts)

    def state(self, name: str) -> SimpleNamespace:
        glyph, token, label = _STATES[name]
        return SimpleNamespace(glyph=glyph, color_token=token, label=label)

    def state_color(self, name: str) -> str:
        return self.get(_STATES[name][1])


THEME = FakeTheme()


def _machine_with_step() -> tuple[TurnStateMachine, StepRecord]:
    machine = TurnStateMachine()
    machine.start_turn("你好", now=100.0, wall_time="19:18")
    step = machine.start_step("c1", "bash", "ls", now=101.0)
    return machine, step


def test_enum_values_match_spec() -> None:
    assert TurnState.IDLE.value == "idle"
    assert TurnState.INTERRUPTED.value == "interrupted"
    assert StepState.DENIED.value == "denied"
    assert StepState.QUEUED.value == "queued"


def test_start_turn_archives_previous_and_counts() -> None:
    machine = TurnStateMachine()
    first = machine.start_turn("one", now=1.0, wall_time="10:00")
    second = machine.start_turn("two", now=2.0, wall_time="10:01")
    assert machine.history == [first]
    assert machine.current_turn is second
    assert machine.turn_count == 2
    assert second.turn_number == 2
    assert second.started_wall == "10:01"
    assert machine.state is TurnState.THINKING


def test_thinking_lifecycle_and_start_step_finishes_it() -> None:
    machine = TurnStateMachine()
    turn = machine.start_turn("q", now=0.0)
    machine.on_thinking("Let ", now=1.0)
    machine.on_thinking("me think", now=2.0)
    assert turn.thinking_text == "Let me think"
    assert turn.thinking_started_at == 1.0
    step = machine.start_step("c1", "bash", "ls", now=3.5)
    assert turn.thinking_duration_s == 2.5
    assert step.state is StepState.RUNNING
    assert machine.state is TurnState.RUNNING


def test_update_step_output_keeps_last_three_nonempty_lines() -> None:
    machine, step = _machine_with_step()
    machine.update_step_output("c1", "a\n\nb\nc\nd\n")
    assert step.output_lines == ["b", "c", "d"]
    assert step.line_count == 5
    machine.update_step_output("c1", "e")
    assert step.full_output.endswith("e")
    assert step.output_lines[-1] == "e"
    assert machine.update_step_output("missing", "x") is None


def test_awaiting_roundtrip_allowed_and_denied() -> None:
    machine, step = _machine_with_step()
    machine.enter_awaiting("c1")
    assert machine.state is TurnState.AWAITING
    assert step.state is StepState.AWAITING
    machine.leave_awaiting()
    assert step.state is StepState.RUNNING
    assert machine.state is TurnState.RUNNING
    machine.enter_awaiting()
    machine.leave_awaiting(denied=True)
    assert step.state is StepState.DENIED
    assert machine.state is TurnState.THINKING


def test_leave_awaiting_after_idle_approval_restores_idle() -> None:
    machine = TurnStateMachine()
    assert machine.state is TurnState.IDLE
    machine.enter_awaiting()
    assert machine.state is TurnState.AWAITING
    machine.leave_awaiting()
    assert machine.state is TurnState.IDLE


def test_start_step_syncs_machine_and_current_turn_state() -> None:
    machine = TurnStateMachine()
    turn = machine.start_turn("q", now=0.0)
    machine.start_step("c1", "bash", "ls", now=1.0)
    assert machine.state is TurnState.RUNNING
    assert turn.state is TurnState.RUNNING
    assert machine.current_turn is turn
    assert machine.current_turn.state is TurnState.RUNNING  # type: ignore[union-attr]


def test_finish_step_records_outcome_and_files_written_deduped() -> None:
    machine, step = _machine_with_step()
    machine.start_step("c2", "write", "a.py", now=102.0)
    second = machine.current_turn.steps[-1]  # type: ignore[union-attr]
    machine.finish_step("c1", ok=True, exit_code=0, line_count=3, now=103.0)
    machine.finish_step(
        "c2", ok=False, exit_code=1, error_reason="boom", wrote_file="a.py", now=104.0
    )
    machine.finish_step("c2", ok=True, wrote_file="a.py")
    assert step.state is StepState.DONE
    assert step.duration_s == 2.0
    assert second.state is StepState.DONE
    assert machine.current_turn.files_written == ["a.py"]  # type: ignore[union-attr]
    assert machine.finish_step("nope", ok=True) is None


def test_complete_fail_and_interrupt_turn() -> None:
    machine, _step = _machine_with_step()
    machine.start_step("c2", "bash", "ls", now=102.0)
    turn = machine.interrupt_turn(now=110.0)
    assert turn is machine.current_turn
    assert machine.state is TurnState.INTERRUPTED
    assert all(s.state is StepState.INTERRUPTED for s in turn.steps)  # type: ignore[union-attr]
    assert interrupted_summary(turn) == "Kept 0/2 steps · may have changes (bash)"  # type: ignore[arg-type]

    machine_ro = TurnStateMachine()
    machine_ro.start_turn("q", now=0.0)
    machine_ro.start_step("c1", "read", "a.py", now=1.0)
    machine_ro.finish_step("c1", ok=True, exit_code=0)
    machine_ro.start_step("c2", "grep", "pattern=x", now=2.0)
    ro_turn = machine_ro.interrupt_turn(now=3.0)
    assert interrupted_summary(ro_turn) == "Kept 1/2 steps · no files written"  # type: ignore[arg-type]

    machine2 = TurnStateMachine()
    machine2.start_turn("q", now=0.0)
    machine2.start_step("c1", "write", "a.py", now=1.0)
    machine2.finish_step("c1", ok=True, wrote_file="a.py")
    turn2 = machine2.interrupt_turn()
    assert interrupted_summary(turn2) == "Kept 1/1 steps · wrote 1 file"  # type: ignore[arg-type]

    machine3 = TurnStateMachine()
    machine3.start_turn("q", now=0.0)
    done = machine3.complete_turn(token_in=10, token_out=5, answer_text="ok", now=4.0)
    assert done.state is TurnState.DONE
    assert (done.token_in, done.token_out, done.answer_text) == (10, 5, "ok")
    assert done.duration_s == 4.0

    machine4 = TurnStateMachine()
    machine4.start_turn("q", now=0.0)
    failed = machine4.fail_turn("boom", stderr="trace", now=2.0)
    assert failed.state is TurnState.FAILED
    assert failed.failed_error == "boom"
    assert failed.failed_stderr == "trace"
    assert machine4.state is TurnState.FAILED


def test_context_warn_threshold_and_reset() -> None:
    machine = TurnStateMachine()
    assert not machine.context_warn
    machine.set_context_usage(79.9)
    assert not machine.context_warn
    machine.set_context_usage(80.0)
    assert machine.context_warn
    machine.reset()
    assert machine.state is TurnState.IDLE
    assert machine.current_turn is None
    assert machine.history == []
    assert machine.turn_count == 0
    assert machine.ctx_pct is None


def test_summary_helpers() -> None:
    steps = [
        StepRecord("1", "skill", ""),
        StepRecord("2", "bash", ""),
        StepRecord("3", "skill", ""),
        StepRecord("4", "bash", "", state=StepState.DONE),
        StepRecord("5", "bash", "", state=StepState.DONE),
    ]
    assert step_counts_summary(steps) == "skill ×2 · bash ×3"  # noqa: RUF001
    assert step_counts_summary([]) == ""

    long_cjk = "中" * 40
    summary = first_line_summary(f"{long_cjk}\nsecond", max_cols=44)
    assert cell_len(summary) <= 44
    assert summary.endswith("…")
    assert first_line_summary("你好世界\n后续", 44) == "你好世界"
    assert first_line_summary("  \n  ", 44) == ""


def test_extract_wrote_file_and_summarize_tool_args() -> None:
    assert extract_wrote_file("write", {"path": "a.py"}) == "a.py"
    assert extract_wrote_file("edit", {"file_path": "b.py"}) == "b.py"
    assert extract_wrote_file("read", {"path": "a.py"}) is None
    assert summarize_tool_args("bash", {"cmd": "rtk ls\nmore"}) == "rtk ls more"
    assert summarize_tool_args("bash", {"command": "pwd"}) == "pwd"
    assert (
        summarize_tool_args("read", {"path": "a.py", "start_line": 3, "end_line": 9})
        == "a.py:3-9"
    )
    assert summarize_tool_args("edit", {"path": "a.py", "offset": 5}) == "a.py:5"
    assert summarize_tool_args("skill", {"action": "list", "name": "ego"}) == "list ego"
    assert (
        summarize_tool_args("grep", {"pattern": "foo", "path": "src"})
        == "pattern=foo path=src"
    )
    assert summarize_tool_args("bash", {}) == ""


def test_pad_and_truncate_cols_are_cjk_aware() -> None:
    assert pad_right("中a", 6) == "中a   "
    assert pad_left("中a", 6) == "   中a"
    truncated = truncate_cols("中文中文中文", 5)
    assert cell_len(truncated) == 5
    assert truncated.endswith("…")
    assert truncate_cols("abc", 5) == "abc"
    assert truncate_cols("abc", 0) == ""
    assert truncate_cols("abc", 1) == "…"


def test_format_step_duration() -> None:
    assert format_step_duration(None) == ""
    assert format_step_duration(0.004) == "4ms"
    assert format_step_duration(0.124) == "124ms"
    assert format_step_duration(1.3) == "1.3s"
    assert format_step_duration(62.0) == "1m02s"
    assert format_step_duration(75.0) == "1m15s"


def _done_step() -> StepRecord:
    return StepRecord(
        call_id="c1",
        tool_name="bash",
        args_summary="rtk ego-browser skill",
        state=StepState.DONE,
        duration_s=0.124,
        exit_code=0,
        line_count=292,
    )


def test_format_step_row_wide_columns() -> None:
    row = format_step_row(_done_step(), 100, THEME)
    plain = row.plain
    assert cell_len(plain) == 100
    assert plain.startswith("✓ ")
    assert plain[2:10].rstrip() == "bash"
    assert "rtk ego-browser skill" in plain
    assert plain.endswith("124ms")
    assert "exit 0" in plain
    assert "292 lines" in plain
    assert format_step_row(_done_step(), 0, THEME).plain.endswith("124ms")


def test_format_step_row_narrow_degradation() -> None:
    step = _done_step()
    at_90 = format_step_row(step, 90, THEME).plain
    assert cell_len(at_90) == 90
    assert "exit 0" in at_90
    assert "292 lines" not in at_90
    at_80 = format_step_row(step, 80, THEME).plain
    assert cell_len(at_80) == 80
    assert at_80.startswith("✓")
    assert "exit 0" not in at_80
    assert "292 lines" not in at_80
    assert "124ms" in at_80


def test_format_step_row_status_and_colors() -> None:
    failed = StepRecord(
        "c1", "bash", "false", state=StepState.FAILED, exit_code=2, duration_s=0.1
    )
    row = format_step_row(failed, 100, THEME)
    assert "exit 2" in row.plain
    assert any("red" in str(span.style) for span in row.spans)

    interrupted = StepRecord("c1", "bash", "sleep", state=StepState.INTERRUPTED)
    assert "stopped" in format_step_row(interrupted, 100, THEME).plain

    denied = StepRecord("c1", "bash", "rm", state=StepState.DENIED)
    assert "denied" in format_step_row(denied, 100, THEME).plain

    no_color = FakeTheme()
    no_color.no_color = True
    assert format_step_row(_done_step(), 100, no_color).plain.startswith("✓")


def test_format_step_tail_running_and_failed() -> None:
    running = StepRecord(
        "c1", "bash", "ls", state=StepState.RUNNING, output_lines=["a", "b"]
    )
    tail = format_step_tail(running, THEME)
    assert [line.plain for line in tail] == ["          │ a", "          │ b"]

    failed = StepRecord(
        "c1",
        "bash",
        "x",
        state=StepState.FAILED,
        error_reason="boom",
        output_lines=["out"],
    )
    failed_tail = format_step_tail(failed, THEME)
    assert failed_tail[0].plain.endswith("boom")
    assert any("red" in str(span.style) for span in failed_tail[0].spans)
    assert format_step_tail(_done_step(), THEME) == []


def test_format_activity_header_wide_and_narrow() -> None:
    steps = [_done_step(), _done_step(), _done_step()]
    steps[0].tool_name = "skill"
    steps[1].tool_name = "skill"
    wide = format_activity_header(steps, expanded=True, width=100, theme=THEME)
    assert "Activity · 3 steps" in wide.plain
    assert "skill ×2 · bash ×1" in wide.plain  # noqa: RUF001
    assert wide.plain.endswith("▾")
    assert "Enter" not in wide.plain
    assert "collapse" not in wide.plain
    narrow = format_activity_header(steps, expanded=False, width=60, theme=THEME)
    assert "Activity · 3 steps" in narrow.plain
    assert "▸" in narrow.plain
    assert "Enter" not in narrow.plain
    assert "expand" not in narrow.plain


def test_format_turn_divider_exact_width() -> None:
    divider = format_turn_divider("19:18", 40, THEME)
    assert cell_len(divider.plain) == 40
    assert divider.plain.startswith("─")
    assert divider.plain.endswith("19:18")
    assert "Turn" not in divider.plain
    bare = format_turn_divider("", 24, THEME)
    assert bare.plain == "─" * 24


@pytest.mark.parametrize("width", [30, 84, 99, 100, 120])
def test_step_row_never_exceeds_width(width: int) -> None:
    assert cell_len(format_step_row(_done_step(), width, THEME).plain) <= width
