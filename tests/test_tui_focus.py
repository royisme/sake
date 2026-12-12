"""Pilot regression tests for Contract 2: unified TUI focus ownership."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import OptionList

from sake.agent.harness.ask import Choice, Question
from sake.agent.runtime.tool_events import ToolEvent
from sake.app.build import build_app_runtime
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.tui import SakeApp, ui_sync
from sake.app.tui.approval_panel import ApprovalPanel
from sake.app.tui.chrome import APP_CSS
from sake.app.tui.dock_picker import DockPicker
from sake.app.tui.slash_complete import SlashAutocomplete
from sake.app.tui.tool_views import ToolCallView
from sake.app.tui.turn_view import ActivityGroupView, ThinkingBlock
from sake.app.tui.views.dock import DockView
from sake.app.tui.widgets import (
    PLACEHOLDERS_BY_STATE,
    AssistantMessageView,
    Composer,
    MessageView,
)
from sake.config import Auth, Profile, save_auth
from sake.provider.types import StreamEvent
from sake.session import FileTapeStore


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime, trusted=True)


async def _emit_tool(app: SakeApp, call_id: str, name: str = "bash") -> None:
    await app.runtime.session.emit_tool_event(
        ToolEvent(
            phase="start",
            tool_call_id=call_id,
            tool_name=name,
            arguments={"command": "echo hi"},
        )
    )


@pytest.mark.asyncio
async def test_click_transcript_blank_and_messages_keeps_composer_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        transcript = pilot.app.query_one("#transcript", VerticalScroll)
        assert transcript.can_focus is False

        await pilot.app._append_message("user", "hello from user")
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="text", delta="hello from assistant")
        )
        await pilot.app._on_stream_event(StreamEvent(type="text_end"))
        await pilot.pause()

        composer = pilot.app.query_one("#prompt-input", Composer)
        assert pilot.app.focused is composer

        await pilot.click(pilot.app.query_one(MessageView))
        await pilot.pause()
        assert pilot.app.focused is composer

        await pilot.click(pilot.app.query_one(AssistantMessageView))
        await pilot.pause()
        assert pilot.app.focused is composer

        await pilot.click(transcript, offset=(2, 8))
        await pilot.pause()
        assert pilot.app.focused is composer

        await pilot.press(*"abc")
        await pilot.pause()
        assert composer.text == "abc"


@pytest.mark.asyncio
async def test_page_up_down_scrolls_transcript_without_focus_and_yields_to_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 20)) as pilot:
        await pilot.pause()
        transcript = pilot.app.query_one("#transcript", VerticalScroll)
        for i in range(40):
            await pilot.app._append_message("user", f"line {i}")
        await pilot.pause()

        transcript.scroll_end(animate=False)
        await pilot.pause()
        y_bottom = transcript.scroll_y
        assert y_bottom > 0

        composer = pilot.app.query_one("#prompt-input", Composer)
        assert pilot.app.focused is composer

        await pilot.press("pageup")
        await pilot.pause()
        y_up = transcript.scroll_y
        assert y_up < y_bottom
        assert pilot.app.focused is composer

        await pilot.press("pagedown")
        await pilot.pause()
        assert transcript.scroll_y > y_up
        assert pilot.app.focused is composer

        # Picker open: PageDown navigates OptionList instead of scrolling transcript.
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        task = asyncio.create_task(
            picker.ask_nullable(
                PickerRequest(
                    prompt="Pick one",
                    options=[
                        PickerOption(label=f"opt {i}", value=str(i)) for i in range(25)
                    ],
                )
            )
        )
        await pilot.pause()
        await pilot.pause()
        y_with_picker = transcript.scroll_y
        ol = picker.query_one("#picker-options", OptionList)
        initial_hl = ol.highlighted
        await pilot.press("pagedown")
        await pilot.pause()
        assert ol.highlighted != initial_hl
        assert transcript.scroll_y == y_with_picker

        await pilot.press("escape")
        await pilot.pause()
        assert await task is None
        assert pilot.app.focused is composer


@pytest.mark.asyncio
async def test_click_collapsible_blocks_toggles_without_stealing_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        pilot.app._clear_welcome()
        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="deep thoughts")
        )
        await pilot.app._on_stream_event(StreamEvent(type="thinking_end"))
        await _emit_tool(pilot.app, "c1")

        tool_card = ToolCallView("bash")
        await pilot.app.query_one("#transcript", VerticalScroll).mount(tool_card)
        await pilot.pause()

        thinking = pilot.app.query_one(ThinkingBlock)
        group = pilot.app.query_one(ActivityGroupView)
        composer = pilot.app.query_one("#prompt-input", Composer)

        for block in (thinking, group, tool_card):
            assert block.can_focus is True
            assert block.FOCUS_ON_CLICK is False

        thinking.scroll_visible(animate=False)
        await pilot.pause()
        t_before = thinking.expanded
        await pilot.click(thinking)
        await pilot.pause()
        assert thinking.expanded is not t_before
        assert pilot.app.focused is composer

        group.scroll_visible(animate=False)
        await pilot.pause()
        g_before = group.expanded
        await pilot.click(group)
        await pilot.pause()
        assert group.expanded is not g_before
        assert pilot.app.focused is composer

        tool_card.scroll_visible(animate=False)
        await pilot.pause()
        c_before = tool_card.expanded
        await pilot.click(tool_card)
        await pilot.pause()
        assert tool_card.expanded is not c_before
        assert pilot.app.focused is composer

        await pilot.press(*"ok")
        await pilot.pause()
        assert composer.text == "ok"


@pytest.mark.asyncio
async def test_slash_autocomplete_click_no_arg_help_refocuses_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        composer = pilot.app.query_one("#prompt-input", Composer)
        ac = pilot.app.query_one("#slash-complete", SlashAutocomplete)

        await pilot.press(*"/he")
        await pilot.pause()
        assert ac.display is True
        assert ac.selected_command == "help"

        await pilot.click(ac, offset=(4, 1))
        await pilot.pause()
        await pilot.pause()

        assert ac.display is False
        assert pilot.app.focused is composer
        assert composer.text == ""
        messages = [m.text for m in pilot.app.query(MessageView)]
        assert any("/model" in msg for msg in messages)

        await pilot.press(*"hi")
        await pilot.pause()
        assert composer.text == "hi"


@pytest.mark.asyncio
async def test_slash_autocomplete_click_switch_opens_picker_then_refocuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    save_auth(
        Auth(
            profiles={
                "p1": Profile(provider="openai", api_key="sk-1", models=["gpt-4o"]),
                "p2": Profile(
                    provider="anthropic", api_key="sk-2", models=["claude-sonnet"]
                ),
            }
        )
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        composer = pilot.app.query_one("#prompt-input", Composer)
        ac = pilot.app.query_one("#slash-complete", SlashAutocomplete)
        picker = pilot.app.query_one("#dock-picker", DockPicker)

        await pilot.press(*"/sw")
        await pilot.pause()
        assert ac.display is True
        assert ac.selected_command == "switch"

        await pilot.click(ac, offset=(4, 1))
        for _ in range(5):
            await pilot.pause()
            if picker.is_open:
                break

        assert ac.display is False
        assert picker.is_open is True
        assert pilot.app.focused is not None
        assert picker in pilot.app.focused.ancestors_with_self

        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()
        assert picker.is_open is False
        assert pilot.app.focused is composer

        await pilot.press(*"next")
        await pilot.pause()
        assert composer.text == "next"


@pytest.mark.asyncio
async def test_approval_panel_close_refocuses_composer_without_stealing_block_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        composer = pilot.app.query_one("#prompt-input", Composer)
        input_bar = pilot.app.query_one("#input-bar", Horizontal)
        panel = pilot.app.query_one("#approval-panel", ApprovalPanel)

        question = Question(
            prompt="Allow tool `bash`?\n\nls -la",
            options=[
                Choice(label="Once", value="once"),
                Choice(label="Deny", value="deny"),
            ],
        )
        task = asyncio.create_task(pilot.app.ask_user(question))
        await pilot.pause()
        await pilot.pause()

        assert panel.is_open is True
        assert input_bar.display is False
        assert pilot.app.focused is panel

        await pilot.press("y")
        assert await asyncio.wait_for(task, timeout=2.0) == "once"
        await pilot.pause()
        await pilot.pause()

        assert panel.is_open is False
        assert input_bar.display is True
        assert pilot.app.focused is composer

        await pilot.press(*"after")
        await pilot.pause()
        assert composer.text == "after"

        # Repeated sync_chrome calls must not steal focus from block mode.
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()
        await pilot.press("ctrl+t")
        await pilot.pause()
        block = pilot.app.focused
        assert isinstance(block, ActivityGroupView)
        assert pilot.app._transcript_mode is True

        ui_sync.sync_chrome(pilot.app.controller)
        await pilot.pause()
        assert pilot.app.focused is block
        assert pilot.app._transcript_mode is True


@pytest.mark.asyncio
async def test_tab_in_composer_never_moves_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        composer = pilot.app.query_one("#prompt-input", Composer)
        assert pilot.app.focused is composer

        await pilot.press("tab")
        await pilot.pause()
        assert pilot.app.focused is composer
        assert composer.text == ""

        # Even with empty-state slash dropdown open, Tab must not leave Composer.
        await pilot.press(*"/zzzz")
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete", SlashAutocomplete)
        assert ac.display is True
        assert ac.selected_command is None

        await pilot.press("tab")
        await pilot.pause()
        assert pilot.app.focused is composer
        assert composer.text == "/zzzz"


@pytest.mark.asyncio
async def test_empty_up_keeps_composer_focus_while_ctrl_t_toggles_block_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        composer = pilot.app.query_one("#prompt-input", Composer)
        assert composer.text == ""
        assert pilot.app.focused is composer

        await pilot.press("up")
        await pilot.pause()
        assert pilot.app.focused is composer
        assert pilot.app._transcript_mode is False

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert pilot.app._transcript_mode is True
        assert isinstance(pilot.app.focused, ActivityGroupView)

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert pilot.app._transcript_mode is False
        assert pilot.app.focused is composer

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert pilot.app._transcript_mode is True
        await pilot.press("escape")
        await pilot.pause()
        assert pilot.app._transcript_mode is False
        assert pilot.app.focused is composer


@pytest.mark.asyncio
async def test_screen_focused_none_auto_refocuses_composer_unless_overlay_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        composer = pilot.app.query_one("#prompt-input", Composer)
        assert pilot.app.focused is composer

        pilot.app.screen.set_focus(None)
        await pilot.pause()
        await pilot.pause()
        assert pilot.app.focused is composer

        picker = pilot.app.query_one("#dock-picker", DockPicker)
        task = asyncio.create_task(
            picker.ask_nullable(
                PickerRequest(
                    prompt="Pick",
                    options=[PickerOption(label="one", value="1")],
                )
            )
        )
        await pilot.pause()
        assert picker.is_open is True

        pilot.app.screen.set_focus(None)
        await pilot.pause()
        await pilot.pause()
        assert pilot.app.focused is None

        picker._focus_active_input()
        await pilot.press("escape")
        await pilot.pause()
        assert await task is None
        assert pilot.app.focused is composer


@pytest.mark.asyncio
async def test_composer_focus_and_busy_css_and_empty_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "#input-bar:focus-within" in APP_CSS
    assert "#input-bar.-busy:focus-within" in APP_CSS
    assert "#prompt-input:focus" in APP_CSS
    assert "border: round $primary;" in APP_CSS
    assert "border: round $secondary;" in APP_CSS

    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        dock = pilot.app.query_one("#dock", DockView)
        composer = dock.composer
        for state in PLACEHOLDERS_BY_STATE:
            dock.apply_turn_state(state)
            assert composer.placeholder == ""
