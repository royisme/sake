"""Copy on select: what copies, where it goes, and what the user is told."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from textual.geometry import Offset
from textual.widget import Widget

from sake import config
from sake.app.build import build_app_runtime
from sake.app.tui import MessageView, SakeApp
from sake.app.tui import clipboard as tui_clipboard
from sake.app.tui import selection_copy as copier
from sake.app.tui.tool_views.view import ToolCallView, ToolCallViewData
from sake.app.tui.widgets import AssistantMessageView, Composer
from sake.session import FileTapeStore


@pytest.fixture
def copied(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    async def deliver(text: str, _write: Any) -> str:
        seen.append(text)
        return "native"

    monkeypatch.setattr(copier, "deliver_text", deliver)
    return seen


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime, trusted=True)


async def _show(pilot: Any, widget: Widget) -> Widget:
    await pilot.app.query_one("#transcript").mount(widget)
    await pilot.pause()
    return widget


async def _drag(pilot: Any, widget: Widget, start: int, end: int) -> None:
    await pilot.mouse_down(widget, offset=Offset(start, 0))
    await pilot.hover(widget, offset=Offset(end, 0))
    await pilot.mouse_up(widget, offset=Offset(end, 0))
    await pilot.pause()
    await pilot.app.workers.wait_for_complete(
        [w for w in pilot.app.workers if w.group == "clipboard"]
    )
    await pilot.pause()


def _footer(app: SakeApp) -> str:
    return app._dock().key_hints.render().plain


async def test_drag_copies_once_and_says_so(app: SakeApp, copied: list[str]) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        view = await _show(pilot, MessageView("复制 this text"))
        await _drag(pilot, view, 0, 8)
        assert copied == ["复制 this"]
        assert _footer(app) == "Copied 7 characters to clipboard"
        # A release that leaves the selection alone must not copy again.
        app.screen.post_message(copier.events.TextSelected())
        await pilot.pause()
        assert len(copied) == 1
        await pilot.click(view)
        await pilot.pause()
        assert len(copied) == 1


async def test_double_click_copies_the_block(app: SakeApp, copied: list[str]) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        view = await _show(pilot, MessageView("one whole message"))
        await pilot.click(view, times=2)
        await pilot.pause()
        assert copied == ["one whole message"]


async def test_composer_drag_copies(app: SakeApp, copied: list[str]) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#prompt-input", Composer)
        composer.text = "draft words"
        await pilot.pause()
        await _drag(pilot, composer, 0, 5)
        assert copied == [composer.selected_text]
        assert copied[0]


async def test_setting_off_leaves_ctrl_c(app: SakeApp, copied: list[str]) -> None:
    config.save_prefs(config.Prefs(copy_on_select=False))
    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#prompt-input", Composer)
        composer.text = "keep me"
        view = await _show(pilot, MessageView("some text"))
        await _drag(pilot, view, 0, 3)
        assert copied == []
        app._last_ctrl_c = 1.0
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert copied == ["some"]
        assert composer.text == "keep me"
        assert app._last_ctrl_c is None
        await pilot.press("ctrl+c")
        assert composer.text == ""


async def test_typing_gives_ctrl_c_back(app: SakeApp, copied: list[str]) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#prompt-input", Composer)
        composer.focus()
        view = await _show(pilot, MessageView("some text"))
        await _drag(pilot, view, 0, 3)
        await pilot.press("x")
        await pilot.pause()
        assert not app.screen.selections
        await pilot.press("ctrl+c")
        assert composer.text == ""
        assert copied == ["some"]


async def test_drag_does_not_fold_tool_output(app: SakeApp, copied: list[str]) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        data = ToolCallViewData("bash", {"command": "ls"}, "finish", "success")
        view = ToolCallView("bash")
        await _show(pilot, view)
        view.update(data)
        await pilot.pause()
        before = view._expanded
        await _drag(pilot, view, 0, 5)
        assert copied
        assert view._expanded is before
        await pilot.click(view)
        assert view._expanded is not before


async def test_markdown_drag_across_blocks(app: SakeApp, copied: list[str]) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        view = AssistantMessageView()
        await _show(pilot, view)
        await view.update("第一段 **bold** text\n\nsecond paragraph")
        await pilot.pause()
        first, second = view.children
        await pilot.mouse_down(first, offset=Offset(0, 0))
        await pilot.hover(second, offset=Offset(6, 0))
        await pilot.mouse_up(second, offset=Offset(6, 0))
        await pilot.pause()
        assert len(copied) == 1
        assert copied[0].startswith("第一段 bold text\n")
        assert copied[0].endswith("second")


@pytest.mark.parametrize(
    ("env", "works", "route", "ran", "osc"),
    [
        ({}, {"native"}, "native", ["native"], False),
        ({}, set(), "terminal", ["native"], True),
        ({"SSH_CONNECTION": "x"}, {"native"}, "terminal", [], True),
        ({"SSH_TTY": "x", "TMUX": "y"}, {"tmux"}, "tmux", ["tmux"], True),
        ({"TMUX": "y"}, {"tmux", "native"}, "native", ["tmux", "native"], False),
    ],
)
async def test_route(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    works: set[str],
    route: str,
    ran: list[str],
    osc: bool,
) -> None:
    for name in ("SSH_CONNECTION", "SSH_TTY", "TMUX"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    calls: list[str] = []
    written: list[str] = []

    async def native(_text: str) -> bool:
        calls.append("native")
        return "native" in works

    async def pipe(cmd: list[str], _text: str) -> bool:
        calls.append(cmd[0])
        return cmd[0] in works

    monkeypatch.setattr(tui_clipboard, "copy_to_clipboard", native)
    monkeypatch.setattr(tui_clipboard, "_pipe_text", pipe)
    assert await tui_clipboard.deliver_text("hi", written.append) == route
    assert calls == ran
    assert written == (["hi"] if osc else [])
