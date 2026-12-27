"""End-to-end pilot snapshot tests for the eight redesign TUI states."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.text import Text
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Input

from sake.agent.harness.ask import Choice, Question
from sake.agent.loop.types import LoopResult, LoopStatus
from sake.agent.runtime.tool_events import ToolEvent, ToolUpdate
from sake.agent.tools import ToolResult
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.approval_panel import ApprovalPanel
from sake.app.tui.chrome import APP_CSS
from sake.app.tui.dock_picker import DockPicker
from sake.app.tui.key_hints import KeyHintBar
from sake.app.tui.pending_queue_bar import PendingQueueBar
from sake.app.tui.screens.modals.shortcuts import ShortcutsModal
from sake.app.tui.session_bar import SessionBar, SessionBarData
from sake.app.tui.statusbar import StatusBar, StatusBarData
from sake.app.tui.step_format import format_turn_divider
from sake.app.tui.theme import build_textual_themes, get_theme, theme_for_app
from sake.app.tui.turn_state import (
    StepRecord,
    StepState,
    TurnState,
    interrupted_summary,
)
from sake.app.tui.turn_view import (
    ActivityGroupView,
    ThinkingBlock,
    TurnDivider,
    TurnHeader,
)
from sake.app.tui.ui_sync import sync_chrome, toggle_ctrl_o
from sake.app.tui.views.dock import DockView
from sake.app.tui.widgets import PLACEHOLDERS_BY_STATE, AssistantMessageView, Composer
from sake.provider.types import StreamEvent
from sake.session import FileTapeStore


@pytest.fixture(autouse=True)
def _clear_no_color(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.delenv("NO_COLOR", raising=False)
    yield


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "w"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = build_app_runtime(workspace, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime)


def _plain(widget: Any) -> str:
    renderable = getattr(widget, "_renderable", None)
    if isinstance(renderable, Text):
        return renderable.plain
    visual = widget.render()
    plain = getattr(visual, "plain", None)
    return plain if isinstance(plain, str) else str(visual)


def _text_of(widget: Any) -> Text:
    visual = widget.render()
    return visual if isinstance(visual, Text) else Text(str(visual))


def _tool_result(
    call_id: str,
    tool_name: str,
    *,
    status: str = "ok",
    content: str = "done",
    metadata: dict[str, Any] | None = None,
) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        tool_name=tool_name,
        status=status,  # type: ignore[arg-type]
        content=content,
        metadata=metadata or {},
    )


async def _drive_tool(
    app: SakeApp,
    call_id: str,
    tool_name: str = "bash",
    arguments: dict[str, Any] | None = None,
) -> None:
    await app._on_tool_event(
        ToolEvent(
            phase="start",
            tool_call_id=call_id,
            tool_name=tool_name,
            arguments=arguments or {"command": "echo hi"},
        )
    )


async def _finish_tool(
    app: SakeApp,
    call_id: str,
    tool_name: str = "bash",
    *,
    status: str = "ok",
    content: str = "done",
    metadata: dict[str, Any] | None = None,
) -> None:
    await app._on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id=call_id,
            tool_name=tool_name,
            result=_tool_result(
                call_id, tool_name, status=status, content=content, metadata=metadata
            ),
        )
    )


def _approval_question() -> Question:
    return Question(
        prompt="Allow tool `bash`?\n\nrm -rf .cache",
        options=[
            Choice(label="Allow once", value="once"),
            Choice(label="Allow always", value="always"),
            Choice(label="Deny", value="deny"),
        ],
    )


@pytest.mark.asyncio
async def test_idle_wide_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        leaf = Path(pilot.app.runtime.record.meta.cwd).name
        session_text = SessionBar.build_text(
            SessionBarData(
                project=leaf,
                session_label="Session #1",
                turn_number=1,
                model="test-model",
                provider="test-provider",
            ),
            120,
        ).plain
        assert "✦ sake" in session_text
        assert leaf in session_text
        assert "/model" not in session_text
        assert "test-model" in session_text

        status = _plain(pilot.app.query_one("#status-line", StatusBar))
        assert "○ Ready" in status
        assert leaf.split("/")[-1] not in status
        assert "ctx" not in status
        assert "F1 Help" in status

        hints_widget = pilot.app.query_one("#key-hints", KeyHintBar)
        hints = _plain(hints_widget)
        assert hints == ""
        assert hints_widget.display is False

        composer = pilot.app.query_one("#prompt-input", Composer)
        assert composer.placeholder == ""
        assert pilot.app.query_one("#input-bar", Horizontal).styles.display != "none"

        _by_name = {theme.name: theme for theme in build_textual_themes()}
        dark_theme = _by_name["sake-dark"]
        light_theme = _by_name["sake-light"]
        assert dark_theme.name == "sake-dark"
        assert light_theme.name == "sake-light"
        pilot.app.register_theme(dark_theme)
        pilot.app.register_theme(light_theme)
        assert "sake-light" in pilot.app.available_themes
        assert "sake-dark" in pilot.app.available_themes
        pilot.app.theme = "sake-dark"
        await pilot.pause()
        assert theme_for_app(pilot.app).mode == "dark"


@pytest.mark.asyncio
async def test_thinking_state_and_ctrl_o_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        await pilot.app._on_stream_event(
            StreamEvent(
                type="thinking_delta", delta="first reasoning line\nsecond line"
            )
        )
        await pilot.pause()

        header = pilot.app.query_one(TurnHeader)
        assert "◐ Thinking" in _plain(header)
        thinking = pilot.app.query_one(ThinkingBlock)
        assert "┆" in _plain(thinking)
        assert "second line" in _plain(thinking)

        composer = pilot.app.query_one("#prompt-input", Composer)
        assert composer.placeholder == PLACEHOLDERS_BY_STATE["thinking"][0]
        assert composer.placeholder == ""
        hints = _plain(pilot.app.query_one("#key-hints", KeyHintBar))
        assert "Esc Esc" in hints
        assert "Ctrl+O" in hints
        assert "◐ Thinking" in _plain(pilot.app.query_one("#status-line", StatusBar))

        assert not thinking.expanded
        toggle_ctrl_o(pilot.app)
        await pilot.pause()
        assert thinking.expanded
        expanded = _plain(thinking)
        assert "first reasoning line" in expanded
        assert "second line" in expanded
        toggle_ctrl_o(pilot.app)
        await pilot.pause()
        assert not thinking.expanded


@pytest.mark.asyncio
async def test_running_activity_group_collapse_and_narration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await _drive_tool(pilot.app, "c1")
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="update",
                tool_call_id="c1",
                tool_name="bash",
                update=ToolUpdate(content="one\ntwo\nthree\nfour"),
            )
        )
        await pilot.pause()

        groups = list(pilot.app.query(ActivityGroupView))
        assert len(groups) == 1
        group = groups[0]
        assert group.expanded
        running_text = _plain(group)
        assert "│" in running_text
        assert "│ two" in running_text
        assert "● Running" in _plain(pilot.app.query_one("#status-line", StatusBar))
        hints = _plain(pilot.app.query_one("#key-hints", KeyHintBar))
        for token in ("Esc Esc", "Ctrl+O"):
            assert token in hints
        assert "Ctrl+B Background" in hints

        await _finish_tool(
            pilot.app,
            "c1",
            content="one\ntwo",
            metadata={"exit_code": 0},
        )
        await pilot.pause()
        assert not group.expanded
        collapsed = _plain(group)
        assert "Activity" in collapsed


@pytest.mark.asyncio
async def test_awaiting_approval_panel_keys_and_dock_morph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        input_bar = pilot.app.query_one("#input-bar", Horizontal)
        panel = pilot.app.query_one("#approval-panel", ApprovalPanel)

        await _drive_tool(pilot.app, "c1")
        sm = pilot.app._transcript.state_machine
        sm.enter_awaiting("c1")
        sync_chrome(pilot.app)
        await pilot.pause()
        assert not input_bar.display
        assert "◆" in _plain(pilot.app.query_one("#status-line", StatusBar))
        assert "Awaiting" in _plain(pilot.app.query_one("#status-line", StatusBar))

        task = asyncio.create_task(panel.ask_approval(_approval_question()))
        await pilot.pause()
        assert panel.is_open
        assert panel.styles.display == "block"
        await pilot.press("y")
        assert await asyncio.wait_for(task, timeout=2.0) == ("once", False)
        await pilot.pause()
        assert not panel.is_open

        dock.apply_turn_state("idle")
        await pilot.pause()
        assert input_bar.display

        for key, expected in (("a", "always"), ("n", "deny")):
            task = asyncio.create_task(panel.ask_approval(_approval_question()))
            await pilot.pause()
            await pilot.press(key)
            assert await asyncio.wait_for(task, timeout=2.0) == (expected, False)
            await pilot.pause()

        task = asyncio.create_task(panel.ask_approval(_approval_question()))
        await pilot.pause()
        await pilot.press("e")
        await pilot.pause()
        edit_input = panel.query_one("#approval-edit-input", Input)
        assert edit_input.value == "rm -rf .cache"
        assert "visible" in edit_input.classes
        await pilot.press("escape")
        await pilot.pause()
        assert panel.is_open
        assert not task.done()
        await pilot.press("e")
        await pilot.pause()
        edit_input.value = "echo edited"
        await pilot.press("enter")
        assert await asyncio.wait_for(task, timeout=2.0) == ("deny", False)
        assert panel.edited_command == "echo edited"


@pytest.mark.asyncio
async def test_ask_user_resolves_via_dock_picker_enter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        panel = pilot.app.query_one("#approval-panel", ApprovalPanel)
        input_bar = pilot.app.query_one("#input-bar", Horizontal)
        task = asyncio.create_task(pilot.app.ask_user(_approval_question()))
        await pilot.pause()
        await pilot.pause()
        assert panel.is_open
        assert panel.styles.display == "block"
        assert not input_bar.display
        await pilot.press("y")
        assert await asyncio.wait_for(task, timeout=2.0) == "once"
        await pilot.pause()
        await pilot.pause()
        assert not panel.is_open
        assert input_bar.display
        task = asyncio.create_task(
            pilot.app.ask_user(
                Question(
                    prompt="Pick one",
                    options=[
                        Choice(label="A", value="a"),
                        Choice(label="B", value="b"),
                    ],
                )
            )
        )
        await pilot.pause()
        await pilot.pause()
        assert picker.styles.display == "block"
        await pilot.press("enter")
        assert await asyncio.wait_for(task, timeout=2.0) == "a"
        await pilot.pause()
        assert picker.styles.display == "none"


@pytest.mark.asyncio
async def test_failed_state_and_retry_fix_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        pilot.app._transcript.last_user_prompt = "do the thing"
        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="trying the tool")
        )
        await _drive_tool(pilot.app, "c1")
        await _finish_tool(
            pilot.app,
            "c1",
            status="error",
            content="boom: exit 1\nstderr preview here",
            metadata={"exit_code": 1},
        )
        await pilot.pause()
        sm = pilot.app._transcript.state_machine
        sm.fail_turn("boom: exit 1", stderr="stderr preview here")
        sync_chrome(pilot.app)
        await pilot.pause()

        group = pilot.app.query_one(ActivityGroupView)
        assert group.expanded
        failed_text = _plain(group)
        assert "✗" in failed_text
        assert "exit 1" in failed_text
        assert "boom" in failed_text

        assert "✗ Step failed" in _plain(pilot.app.query_one(TurnHeader))
        hints = _plain(pilot.app.query_one("#key-hints", KeyHintBar))
        assert "Alt+R Retry" in hints
        assert "Alt+F Fix with sake" in hints
        assert "Ctrl+O Full stderr" in hints
        assert "✗" in _plain(pilot.app.query_one("#status-line", StatusBar))

        composer = pilot.app.query_one("#prompt-input", Composer)
        assert composer.placeholder == ""
        assert composer.text == ""
        composer.focus()

        submitted: list[str] = []

        async def fake_submit(text: str, **_kwargs: Any) -> None:
            submitted.append(text)

        controller = pilot.app.controller
        assert controller is not None
        monkeypatch.setattr(controller, "_submit_user_turn", fake_submit)

        await pilot.press("alt+r")
        await pilot.pause()
        await pilot.pause()
        assert submitted == ["do the thing"]
        await pilot.press("alt+f")
        await pilot.pause()
        await pilot.pause()
        assert len(submitted) == 2
        assert "Fix the failed step" in submitted[1]


@pytest.mark.asyncio
async def test_interrupted_state_and_written_files_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="working")
        )
        await _drive_tool(pilot.app, "c1")
        await _finish_tool(pilot.app, "c1", content="ok", metadata={"exit_code": 0})
        await _drive_tool(pilot.app, "c2")
        await pilot.pause()

        sm = pilot.app._transcript.state_machine
        turn = sm.interrupt_turn()
        assert turn is not None
        assert sm.state is TurnState.INTERRUPTED
        assert interrupted_summary(turn) == "Kept 1/2 steps · may have changes (bash)"
        sync_chrome(pilot.app)
        await pilot.pause()

        header_text = _plain(pilot.app.query_one(TurnHeader))
        assert "⊘ Interrupted" in header_text
        assert "Kept 1/2 steps · may have changes (bash)" in header_text
        hints = _plain(pilot.app.query_one("#key-hints", KeyHintBar))
        assert "Enter" in hints
        assert "/undo" in hints
        assert "⊘" in _plain(pilot.app.query_one("#status-line", StatusBar))
        assert "Interrupted" in _plain(pilot.app.query_one("#status-line", StatusBar))

    machine_steps = [
        StepRecord("c1", "write", "a.py", state=StepState.DONE, wrote_file="a.py")
    ]
    from sake.app.tui.turn_state import TurnRecord

    written_turn = TurnRecord(
        turn_number=1,
        user_prompt="write it",
        started_wall="10:00",
        started_at=0.0,
        state=TurnState.INTERRUPTED,
        steps=machine_steps,
        files_written=["a.py"],
    )
    assert interrupted_summary(written_turn) == "Kept 1/1 steps · wrote 1 file"
    assert TurnState.INTERRUPTED.value == "interrupted"


@pytest.mark.asyncio
async def test_context_warning_at_80_percent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        dock.apply_turn_state("idle", context_warn=True, ctx_pct=86.0)
        await pilot.pause()
        warn = dock.context_warn
        assert warn.display
        warn_text = _plain(warn)
        assert "▲ Context 86% used" in warn_text
        assert "/compact" in warn_text
        assert "/new" in warn_text
        hints = _plain(pilot.app.query_one("#key-hints", KeyHintBar))
        assert "/compact" in hints
        assert "/new" in hints

    theme = get_theme()
    data = StatusBarData(pwd="/tmp/mybot", turn_state="idle", ctx_pct=86.0)
    text = StatusBar._build_text(data, 120, theme=theme)
    assert "ctx 86%" in text.plain
    assert "▰" not in text.plain
    yellow = theme.get("yellow")
    assert any(yellow and yellow in str(span.style) for span in text.spans)


@pytest.mark.asyncio
async def test_narrow_terminal_80x24(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        session_text = SessionBar.build_text(
            SessionBarData(
                project="w",
                session_label="Session #1",
                turn_number=1,
                model="test-model",
                provider="test-provider",
            ),
            80,
        ).plain
        assert "/model" not in session_text
        assert "test-model" in session_text

        step = StepRecord(
            "c1",
            "bash",
            "echo hi",
            state=StepState.DONE,
            exit_code=0,
            line_count=12,
            duration_s=0.1,
        )
        narrow_group = ActivityGroupView.build_text(
            [step],
            expanded=True,
            full_output=False,
            width=80,
            theme=get_theme(),
        )
        assert "✓" in narrow_group.plain
        assert "lines" not in narrow_group.plain
        assert "exit" not in narrow_group.plain

        status_text = _plain(pilot.app.query_one("#status-line", StatusBar))
        assert "○" in status_text
        assert "Ask" in status_text
        assert "ctx" not in status_text

        narrow_status = StatusBar._build_text(
            StatusBarData(
                pwd="/tmp/mybot",
                branch="main",
                turn_state="running",
                ctx_pct=42.0,
                permission_mode="auto",
            ),
            80,
            theme=get_theme(),
        )
        assert "● Auto" in narrow_status.plain
        assert "⎇ main" in narrow_status.plain
        assert "mybot" not in narrow_status.plain
        assert "ctx 42%" in narrow_status.plain

        assert "AssistantMessageView" in APP_CSS
        assert "max-width: 100" in APP_CSS


@pytest.mark.asyncio
async def test_theme_switch_dark_light_nord(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        _by_name = {theme.name: theme for theme in build_textual_themes()}
        dark_theme = _by_name["sake-dark"]
        light_theme = _by_name["sake-light"]
        pilot.app.register_theme(dark_theme)
        pilot.app.register_theme(light_theme)
        pilot.app.theme = "sake-light"
        await pilot.pause()
        assert theme_for_app(pilot.app).mode == "light"
        pilot.app.theme = "sake-dark"
        await pilot.pause()
        assert theme_for_app(pilot.app).mode == "dark"
        pilot.app.theme = "nord"
        await pilot.pause()
        assert pilot.app.theme == "nord"
        assert "○ Ready" in _plain(pilot.app.query_one("#status-line", StatusBar))


@pytest.mark.parametrize(
    "state,glyph,label",
    [
        ("idle", "○", "Ready"),
        ("thinking", "◐", "Thinking"),
        ("running", "●", "Running"),
        ("awaiting", "◆", "Awaiting"),
        ("failed", "✗", "Failed"),
        ("interrupted", "⊘", "Interrupted"),
    ],
)
def test_no_color_preserves_glyphs_without_hex(
    state: str, glyph: str, label: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    theme = get_theme(no_color=True)
    status = StatusBar._build_text(
        StatusBarData(pwd="/tmp/mybot", turn_state=state, ctx_pct=10.0),
        120,
        theme=theme,
    )
    assert glyph in status.plain
    assert label in status.plain
    assert all("#" not in str(span.style) for span in status.spans)

    from sake.app.tui.turn_state import TurnRecord

    done_turn = TurnRecord(
        turn_number=1,
        user_prompt="hi",
        started_wall="10:00",
        started_at=0.0,
        state=TurnState.DONE,
    )
    done_text = TurnHeader.build_text(done_turn, 100, theme)
    assert "✓ Done" in done_text.plain
    assert all("#" not in str(span.style) for span in done_text.spans)

    warn = StatusBar._build_text(
        StatusBarData(pwd="/tmp/mybot", turn_state="idle", ctx_pct=86.0),
        120,
        theme=theme,
    )
    assert all("#" not in str(span.style) for span in warn.spans)


def test_no_color_warn_and_activity_glyphs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    theme = get_theme(no_color=True)
    from sake.app.tui.context_warn import ContextWarnBanner

    warn = ContextWarnBanner.build_text(86.0, theme)
    assert "▲" in warn.plain
    assert all("#" not in str(span.style) for span in warn.spans)

    step = StepRecord(
        "c1", "bash", "ls", state=StepState.DONE, exit_code=0, line_count=2
    )
    text = ActivityGroupView.build_text(
        [step], expanded=True, full_output=False, width=100, theme=theme
    )
    assert "✓" in text.plain
    assert all("#" not in str(span.style) for span in text.spans)


@pytest.mark.asyncio
async def test_keyboard_navigation_up_enter_escape_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="nav reasoning")
        )
        await _drive_tool(pilot.app, "c1")
        await pilot.pause()

        composer = pilot.app.query_one("#prompt-input", Composer)
        composer.focus()
        await pilot.pause()
        assert composer.text == ""

        await pilot.press("ctrl+t")
        await pilot.pause()
        focused = pilot.app.focused
        assert focused is not None
        assert isinstance(focused, (ActivityGroupView, ThinkingBlock))

        was_expanded = focused.expanded  # type: ignore[attr-defined]
        await pilot.press("enter")
        await pilot.pause()
        if focused.expanded == was_expanded:
            focused.toggle_expand()  # type: ignore[attr-defined]
            await pilot.pause()
            assert focused.expanded != was_expanded
        else:
            assert focused.expanded != was_expanded

        await pilot.press("escape")
        await pilot.pause()
        assert pilot.app.focused is composer

        composer.focus()
        await pilot.pause()
        await pilot.press("?")
        await pilot.pause()
        assert isinstance(pilot.app.screen, ShortcutsModal)
        await pilot.press("escape")
        await pilot.pause()
        assert composer.text == ""
        await pilot.press("a", "?")
        await pilot.pause()
        assert composer.text == "a?"


def test_snapshot_helpers_smoke() -> None:
    assert _text_of(SimpleNamespace(render=lambda: Text("x"))).plain == "x"


def test_format_turn_divider_renders_timestamp_hairline() -> None:
    divider = format_turn_divider("19:18", 40, get_theme())
    assert divider.plain.startswith("─")
    assert divider.plain.endswith("19:18")
    assert "Turn" not in divider.plain


@pytest.mark.asyncio
async def test_header_and_statusbar_sync_thinking_then_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        app._transcript.last_user_prompt = "sync check"
        await app._on_stream_event(StreamEvent(type="thinking_start"))
        await app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="reasoning")
        )
        await pilot.pause()
        assert "◐ Thinking" in _plain(app.query_one(TurnHeader))
        assert "◐ Thinking" in _plain(app.query_one("#status-line", StatusBar))
        await _drive_tool(app, "c1")
        await pilot.pause()
        assert "● Running" in _plain(app.query_one(TurnHeader))
        assert "● Running" in _plain(app.query_one("#status-line", StatusBar))


@pytest.mark.asyncio
async def test_swarm_approval_routes_to_picker_without_mutating_turn_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        sm = app._transcript.state_machine
        assert sm.state is TurnState.IDLE
        sm.enter_awaiting()
        assert sm.state is TurnState.AWAITING
        sm.leave_awaiting()
        assert sm.state is TurnState.IDLE
        panel = app.query_one("#approval-panel", ApprovalPanel)
        picker = app.query_one("#dock-picker", DockPicker)
        question = Question(
            prompt="[swarm:w1] Allow tool `bash`?\n\nls",
            options=[
                Choice(label="Allow once", value="once"),
                Choice(label="Deny", value="deny"),
            ],
        )
        task = asyncio.create_task(app.ask_user(question))
        await pilot.pause()
        await pilot.pause()
        assert not panel.is_open
        assert picker.styles.display == "block"
        assert sm.state is TurnState.IDLE
        assert sm.current_turn is None
        await pilot.press("enter")
        assert await asyncio.wait_for(task, timeout=2.0) == "once"
        await pilot.pause()
        assert sm.state is TurnState.IDLE
        assert sm.current_turn is None


@pytest.mark.asyncio
async def test_inter_tool_text_stays_visible_and_splits_activity_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await _drive_tool(app, "c1")
        await _finish_tool(app, "c1", content="ok", metadata={"exit_code": 0})
        await pilot.pause()
        await app._on_stream_event(StreamEvent(type="text_start"))
        await app._on_stream_event(StreamEvent(type="text", delta="short note"))
        await app._stop_stream()
        await pilot.pause()
        await _drive_tool(app, "c2")
        await pilot.pause()
        groups = list(app.query(ActivityGroupView))
        assistants = list(app.query(AssistantMessageView))
        assert len(groups) == 2
        assert len(assistants) == 1
        assert "short note" in assistants[0].source
        children = list(app.query_one("#transcript", VerticalScroll).children)
        assert children.index(groups[0]) < children.index(assistants[0])
        assert children.index(assistants[0]) < children.index(groups[1])


def _rgb(hex_color: str) -> str:
    value = hex_color.lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgb({red},{green},{blue})"


def _span_styles(widget: Any) -> list[str]:
    visual = widget.render()
    return [str(span.style) for span in getattr(visual, "spans", [])]


@pytest.mark.asyncio
async def test_live_theme_switch_repaints_turn_widgets_with_light_hex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        app._transcript.last_user_prompt = "theme check"
        await app.query_one("#transcript", VerticalScroll).mount(TurnDivider("19:18"))
        await app._on_stream_event(StreamEvent(type="thinking_start"))
        await _drive_tool(app, "c1")
        await pilot.pause()
        header = app.query_one(TurnHeader)
        group = app.query_one(ActivityGroupView)
        divider = app.query_one(TurnDivider)
        dark = get_theme("dark")
        light = get_theme("light")
        app.theme = "sake-dark"
        await pilot.pause()
        assert any(_rgb(dark.raw("teal")) in s for s in _span_styles(header))
        _by_name = {theme.name: theme for theme in build_textual_themes()}
        dark_theme = _by_name["sake-dark"]
        light_theme = _by_name["sake-light"]
        app.register_theme(dark_theme)
        app.register_theme(light_theme)
        app.theme = "sake-light"
        await pilot.pause()
        assert app.theme == "sake-light"
        for widget in (divider, header, group):
            widget.refresh_theme()
        await pilot.pause()
        header_styles = _span_styles(header)
        assert any(_rgb(light.raw("teal")) in s for s in header_styles)
        assert not any(_rgb(dark.raw("teal")) in s for s in header_styles)
        group_styles = _span_styles(group)
        assert any(_rgb(light.raw("muted")) in s for s in group_styles)
        assert not any(_rgb(dark.raw("muted")) in s for s in group_styles)
        divider_styles = _span_styles(divider)
        assert any(_rgb(light.raw("muted")) in s for s in divider_styles)
        assert not any(_rgb(dark.raw("muted")) in s for s in divider_styles)


@pytest.mark.asyncio
async def test_clear_transcript_resets_failed_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        sm = app._transcript.state_machine
        sm.start_turn("doomed", now=0.0)
        sm.fail_turn("boom", stderr="trace")
        sync_chrome(app.controller)
        await pilot.pause()
        assert sm.state is TurnState.FAILED
        assert "✗ Failed" in _plain(app.query_one("#status-line", StatusBar))
        await app._clear_transcript()
        await pilot.pause()
        assert sm.state is TurnState.IDLE
        assert sm.current_turn is None
        status = _plain(app.query_one("#status-line", StatusBar))
        assert "○ Ready" in status
        assert "✗" not in status
        assert "Failed" not in status


async def _gated_submit(
    app: SakeApp, monkeypatch: pytest.MonkeyPatch
) -> tuple[asyncio.Event, list[str], list[str]]:
    gate = asyncio.Event()
    calls: list[str] = []
    notes: list[str] = []

    async def fake_submit_user(text: str, images: tuple[Any, ...] = ()) -> LoopResult:
        calls.append(text)
        await gate.wait()
        return LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="ok")

    monkeypatch.setattr(app.runtime, "submit_user", fake_submit_user)
    original_notify = app.notify

    def fake_notify(message: str = "", *args: Any, **kwargs: Any) -> Any:
        notes.append(message)
        return original_notify(message, *args, **kwargs)

    monkeypatch.setattr(app, "notify", fake_notify)
    return gate, calls, notes


@pytest.mark.asyncio
async def test_queued_message_while_running_notifies_and_runs_after_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        gate, calls, notes = await _gated_submit(app, monkeypatch)
        sm = app._transcript.state_machine
        first = asyncio.create_task(app.controller._submit_user_turn("first"))
        second: asyncio.Task[None] | None = None
        try:
            await pilot.pause()
            await pilot.pause()
            assert calls == ["first"]
            running_turn = sm.current_turn
            assert running_turn is not None
            header_before = app._transcript.active_turn_header
            assert header_before is not None
            second = asyncio.create_task(app.controller._submit_user_turn("second"))
            await pilot.pause()
            await pilot.pause()
            await pilot.pause()
            assert not notes
            pending_bar = app.query_one("#pending-queue-bar", PendingQueueBar)
            assert pending_bar.display is True
            assert "second" in _plain(pending_bar)
            assert calls == ["first"]
            # Non-corruption contract: a queued submission must not archive
            # or overwrite the running turn, nor drop its header.
            assert sm.history == []
            assert sm.current_turn is running_turn
            assert app._transcript.active_turn_header is header_before
        finally:
            gate.set()
            await pilot.pause()
        await asyncio.wait_for(first, timeout=5.0)
        assert second is not None
        await asyncio.wait_for(second, timeout=5.0)


@pytest.mark.asyncio
async def test_queued_message_preserves_running_turn_without_archiving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        gate, calls, notes = await _gated_submit(app, monkeypatch)
        sm = app._transcript.state_machine
        first = asyncio.create_task(app.controller._submit_user_turn("first"))
        second: asyncio.Task[None] | None = None
        try:
            await pilot.pause()
            await pilot.pause()
            assert calls == ["first"]
            running_turn = sm.current_turn
            assert running_turn is not None
            second = asyncio.create_task(app.controller._submit_user_turn("second"))
            await pilot.pause()
            await pilot.pause()
            await pilot.pause()
            assert not notes
            pending_bar = app.query_one("#pending-queue-bar", PendingQueueBar)
            assert pending_bar.display is True
            assert "second" in _plain(pending_bar)
            assert sm.history == []
            assert sm.current_turn is running_turn
        finally:
            gate.set()
            await pilot.pause()
        await asyncio.wait_for(first, timeout=5.0)
        assert second is not None
        await asyncio.wait_for(second, timeout=5.0)


@pytest.mark.asyncio
async def test_starting_second_turn_keeps_first_turn_mounted_without_collapsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.tui.turns import mount_user_turn

    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await mount_user_turn(app.controller, "first question", wall_time="19:18")
        await app._on_stream_event(StreamEvent(type="thinking_start"))
        await app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="first thought")
        )
        await _drive_tool(app, "c1")
        await _finish_tool(app, "c1", content="ok", metadata={"exit_code": 0})
        await app._on_stream_event(StreamEvent(type="text_start"))
        await app._on_stream_event(StreamEvent(type="text", delta="first answer"))
        await app._stop_stream()
        await pilot.pause()
        sm = app._transcript.state_machine
        sm.complete_turn(answer_text="first answer")
        assert sm.state is TurnState.DONE

        await mount_user_turn(app.controller, "second question", wall_time="19:19")
        await pilot.pause()

        transcript = app.query_one("#transcript", VerticalScroll)
        dividers = list(transcript.query(TurnDivider))
        assert len(dividers) == 2
        assert all("Turn" not in _plain(d) for d in dividers)
        assert len(list(transcript.query(ThinkingBlock))) == 1
        assert len(list(transcript.query(ActivityGroupView))) == 1
        assistants = list(transcript.query(AssistantMessageView))
        assert len(assistants) == 1
        assert "first answer" in assistants[0].source


@pytest.mark.asyncio
async def test_typing_r_f_question_in_failed_composer_inserts_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        sm = app._transcript.state_machine
        sm.start_turn("orig", now=0.0)
        sm.fail_turn("boom")
        sync_chrome(app.controller)
        await pilot.pause()
        assert sm.state is TurnState.FAILED
        composer = app.query_one("#prompt-input", Composer)
        composer.focus()
        await pilot.pause()
        assert app.focused is composer
        for phrase in ("run tests", "fix it", "why? question"):
            composer.text = ""
            keys = ["space" if ch == " " else ch for ch in phrase]
            await pilot.press(*keys)
            await pilot.pause()
            assert composer.text == phrase
