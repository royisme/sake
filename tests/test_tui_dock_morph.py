"""ContextWarnBanner, DockView morphing, and Composer state keys."""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.containers import Horizontal

from sake.app.tui.context_warn import ContextWarnBanner
from sake.app.tui.theme import get_theme
from sake.app.tui.views.dock import DockView
from sake.app.tui.widgets import PLACEHOLDERS_BY_STATE

_STATES = ("idle", "thinking", "running", "awaiting", "done", "failed", "interrupted")


class _FakeController:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.enter_result = True
        self.enter_calls = 0

    def enter_block_selection(self) -> bool:
        self.enter_calls += 1
        return self.enter_result

    async def action_continue_interrupted(self) -> None:
        self.calls.append("continue")

    async def action_retry_failed(self) -> None:
        self.calls.append("retry")

    async def action_fix_failed(self) -> None:
        self.calls.append("fix")

    async def action_show_shortcuts(self) -> None:
        self.calls.append("shortcuts")

    async def action_escape(self) -> None:
        self.calls.append("escape")

    async def action_ctrl_d(self) -> None:
        self.calls.append("ctrl_d")


class _DockApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.controller = _FakeController()

    def compose(self) -> ComposeResult:
        yield DockView()


class _WarnApp(App[None]):
    def compose(self) -> ComposeResult:
        yield ContextWarnBanner(id="context-warn")


def _static_plain(widget: object) -> str:
    content = getattr(widget, "_Static__content", "")
    return content.plain if hasattr(content, "plain") else str(content)


def test_context_warn_build_text_plain() -> None:
    text = ContextWarnBanner.build_text(86.4)
    assert (
        text.plain
        == "▲ Context 86% used  /compact summarize history · /new fresh session"
    )


def test_context_warn_build_text_no_color_has_no_styles() -> None:
    text = ContextWarnBanner.build_text(86.0, get_theme(no_color=True))
    assert "Context 86% used" in text.plain
    assert all(not span.style for span in text.spans)


@pytest.mark.asyncio
async def test_context_warn_hidden_below_threshold() -> None:
    async with _WarnApp().run_test() as pilot:
        banner = pilot.app.query_one("#context-warn", ContextWarnBanner)
        assert not banner.display
        banner.update_usage(79.9)
        await pilot.pause()
        assert not banner.display
        banner.update_usage(None)
        await pilot.pause()
        assert not banner.display


@pytest.mark.asyncio
async def test_context_warn_visible_at_threshold_and_above(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("NO_COLOR", "1")
    async with _WarnApp().run_test() as pilot:
        banner = pilot.app.query_one("#context-warn", ContextWarnBanner)
        banner.update_usage(80.0)
        await pilot.pause()
        assert banner.display
        assert "Context 80% used" in _static_plain(banner)
        banner.update_usage(86.0)
        await pilot.pause()
        assert banner.display
        assert "Context 86% used" in _static_plain(banner)


@pytest.mark.asyncio
async def test_dock_apply_turn_state_all_states() -> None:
    async with _DockApp().run_test() as pilot:
        dock = pilot.app.query_one(DockView)
        input_bar = pilot.app.query_one("#input-bar", Horizontal)
        composer = dock.composer
        composer.focus()
        for state in _STATES:
            dock.apply_turn_state(state, ctx_pct=86.0)
            await pilot.pause()
            assert dock.key_hints._state == state
            assert dock.context_warn.display
            if state == "awaiting":
                assert not input_bar.display
            else:
                assert input_bar.display
                assert composer.placeholder == PLACEHOLDERS_BY_STATE[state][0]
            assert input_bar.has_class("-busy") == (state in ("thinking", "running"))
        dock.apply_turn_state("idle", ctx_pct=10.0)
        await pilot.pause()
        assert not dock.context_warn.display
        assert input_bar.display


@pytest.mark.asyncio
async def test_dock_apply_turn_state_narrow_placeholder() -> None:
    async with _DockApp().run_test() as pilot:
        dock = pilot.app.query_one(DockView)
        dock.apply_turn_state("running", narrow=True)
        await pilot.pause()
        assert dock.composer.placeholder == PLACEHOLDERS_BY_STATE["running"][1]


@pytest.mark.asyncio
async def test_composer_failed_r_and_f_insert_text_normally() -> None:
    app = _DockApp()
    async with app.run_test() as pilot:
        dock = pilot.app.query_one(DockView)
        composer = dock.composer
        composer.focus()
        dock.apply_turn_state("failed")
        await pilot.press("r", "u", "n", "space", "t", "e", "s", "t", "s")
        await pilot.pause()
        assert composer.text == "run tests"
        assert app.controller.calls == []
        composer.text = ""
        await pilot.press("f", "i", "x", "space", "i", "t")
        await pilot.pause()
        assert composer.text == "fix it"
        assert app.controller.calls == []


@pytest.mark.asyncio
async def test_composer_r_ignored_outside_failed() -> None:
    app = _DockApp()
    async with app.run_test() as pilot:
        dock = pilot.app.query_one(DockView)
        composer = dock.composer
        composer.focus()
        dock.apply_turn_state("idle")
        await pilot.press("r")
        await pilot.pause()
        assert app.controller.calls == []
        assert composer.text == "r"


@pytest.mark.asyncio
async def test_composer_question_mark_inserts_text_normally() -> None:
    app = _DockApp()
    async with app.run_test() as pilot:
        dock = pilot.app.query_one(DockView)
        composer = dock.composer
        composer.focus()
        dock.apply_turn_state("failed")
        await pilot.press(
            "w", "h", "y", "?", "space", "q", "u", "e", "s", "t", "i", "o", "n"
        )
        await pilot.pause()
        assert composer.text == "why? question"
        assert app.controller.calls == []
        composer.text = ""
        await pilot.press("?")
        await pilot.pause()
        assert composer.text == ""
        assert app.controller.calls == ["shortcuts"]


@pytest.mark.asyncio
async def test_composer_up_does_not_enter_block_selection_when_empty() -> None:
    app = _DockApp()
    async with app.run_test() as pilot:
        dock = pilot.app.query_one(DockView)
        composer = dock.composer
        composer.focus()
        await pilot.press("up")
        await pilot.pause()
        assert app.controller.enter_calls == 0
        assert pilot.app.focused is composer


@pytest.mark.asyncio
async def test_composer_enter_continues_interrupted_when_empty() -> None:
    app = _DockApp()
    async with app.run_test() as pilot:
        dock = pilot.app.query_one(DockView)
        composer = dock.composer
        composer.focus()
        dock.apply_turn_state("interrupted")
        await pilot.press("enter")
        await pilot.pause()
        assert app.controller.calls == ["continue"]


@pytest.mark.asyncio
async def test_composer_apply_width_mode_uses_current_state() -> None:
    async with _DockApp().run_test() as pilot:
        dock = pilot.app.query_one(DockView)
        composer = dock.composer
        dock.apply_turn_state("thinking")
        composer.apply_width_mode(narrow=True)
        assert composer.placeholder == PLACEHOLDERS_BY_STATE["thinking"][1]
        composer.apply_width_mode(narrow=False)
        assert composer.placeholder == PLACEHOLDERS_BY_STATE["thinking"][0]
