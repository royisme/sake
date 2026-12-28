"""Composer behavior: newlines, pastes, drafts, history search, shell, dictation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from textual import events

from sake.app.tui import SakeApp
from sake.app.tui.dock_picker import DockPicker
from sake.app.tui.paste_store import PasteStore
from sake.app.tui.shell_mode import clean_output, shell_running, tail_preview
from sake.app.tui.views import DockView
from sake.session import FileTapeStore, derive_session_title

LONG_PASTE = "\n".join(f"line {i}" for i in range(30))


def _app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    from sake.app import build_app_runtime

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    store = FileTapeStore(tmp_path / "sessions")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    runtime = build_app_runtime(workspace, store=store, trusted=True)
    return SakeApp(runtime=runtime, workspace=workspace, store=store, trusted=True)


def _capture_turns(app: SakeApp) -> list[str]:
    sent: list[str] = []
    assert app.controller is not None
    app.controller._start_turn = (  # type: ignore[method-assign]
        lambda text, **_kw: sent.append(text)
    )
    return sent


def _hints(app: SakeApp) -> str:
    return str(app.query_one("#key-hints").render())


async def _paste(app: SakeApp, pilot: Any, text: str) -> None:
    app.post_message(events.Paste(text))
    await pilot.pause()


async def _shell_done(app: SakeApp, pilot: Any) -> None:
    assert app.controller is not None and app.controller._shell_task is not None
    await asyncio.wait_for(app.controller._shell_task, timeout=10)
    await pilot.pause()


@pytest.mark.parametrize(
    "key", ["shift+enter", "alt+enter", "ctrl+j", "shift+\r", "\r"]
)
async def test_newline_keys_do_not_submit(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        sent = _capture_turns(app)
        await pilot.press("a", key, "b")
        composer = app.query_one("#dock", DockView).composer
        assert composer.text == "a\nb"
        assert composer.size.height == 2
        assert sent == []


async def test_backslash_enter_breaks_the_line_then_enter_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        sent = _capture_turns(app)
        await pilot.press("a", "backslash", "enter", "b")
        assert app.query_one("#dock", DockView).composer.text == "a\nb"
        await pilot.press("enter")
        await pilot.pause()
        assert sent == ["a\nb"]


async def test_long_paste_collapses_and_is_sent_in_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        sent = _capture_turns(app)
        composer = app.query_one("#dock", DockView).composer
        await pilot.press("x", "space")
        await _paste(app, pilot, LONG_PASTE.replace("\n", "\r\n"))
        assert composer.text == "x [Pasted text #1 +29 lines]"

        await pilot.press("backspace")
        assert composer.text == "x "
        await _paste(app, pilot, LONG_PASTE)
        await pilot.press("enter")
        await pilot.pause()
        assert sent == [f"x {LONG_PASTE}"]


async def test_pasting_the_same_text_again_expands_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await _paste(app, pilot, LONG_PASTE)
        await _paste(app, pilot, LONG_PASTE)
        assert app.query_one("#dock", DockView).composer.text == LONG_PASTE


def test_paste_store_leaves_short_text_and_unknown_tokens_alone() -> None:
    store = PasteStore()
    assert not store.should_collapse("one\ntwo")
    assert store.add("x" * 1000) == "[Pasted text #1]"
    assert store.expand("[Pasted text #1] [Pasted text #7]") == (
        "x" * 1000 + " [Pasted text #7]"
    )


@pytest.mark.parametrize("keys", [("ctrl+c",), ("escape", "escape")])
async def test_cleared_draft_comes_back_with_up(
    keys: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = app.query_one("#dock", DockView).composer
        await pilot.press(*"draft")
        for key in keys:
            await pilot.press(key)
            await pilot.pause()
        assert composer.text == ""
        await pilot.press("up")
        assert composer.text == "draft"


async def test_first_escape_only_explains_itself_in_the_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.press("a", "escape")
        await pilot.pause()
        assert app.query_one("#dock", DockView).composer.text == "a"
        assert _hints(app) == "Press Esc again to clear the draft"
        assert not app._notifications


async def test_cleared_draft_keeps_its_place_between_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        runtime = app.runtime
        composer = app.query_one("#dock", DockView).composer
        runtime.record.tape.append_user("first")
        await pilot.press("d", "ctrl+c")
        runtime.record.tape.append_user("second")
        assert composer.recallable_prompts(runtime) == ["first", "d", "second"]


async def test_ctrl_r_searches_earlier_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    assert app.store is not None
    older = app.store.create(cwd=tmp_path / "ws")
    older.tape.append_user("fix the flaky login test")
    older.tape.append_user("write release notes")
    async with app.run_test() as pilot:
        picker = app.query_one("#dock-picker", DockPicker)
        await pilot.press("ctrl+r")
        for _ in range(50):
            await pilot.pause(0.02)
            if picker.is_open:
                break
        assert picker.is_open
        await pilot.press(*"flaky", "enter")
        await pilot.pause()
        composer = app.query_one("#dock", DockView).composer
        assert composer.text == "fix the flaky login test"
        assert app.focused is composer


@pytest.mark.parametrize("prefix", ["!", "！"])  # noqa: RUF001
async def test_shell_command_runs_without_a_model_call(
    prefix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        sent = _capture_turns(app)
        dock = app.query_one("#dock", DockView)
        await _paste(app, pilot, f"{prefix}echo out; echo err >&2; exit 3")
        await pilot.pause()
        assert dock.composer.shell_mode
        assert dock.composer.text == "echo out; echo err >&2; exit 3"
        await pilot.press("enter")
        await pilot.pause()
        await _shell_done(app, pilot)

        assert sent == []
        assert not dock.composer.shell_mode
        entry = app.runtime.record.tape.entries[-1]
        assert entry.kind_value == "user"
        assert entry.payload["shell"]["command"] == "echo out; echo err >&2; exit 3"
        for part in ("out", "err", "3"):
            assert part in entry.payload["content"]
        assert derive_session_title(app.runtime.record.tape.entries) is None

        await pilot.press("up")
        await pilot.pause()
        assert dock.composer.shell_mode
        assert dock.composer.text == "echo out; echo err >&2; exit 3"
        await pilot.press("down")
        await pilot.pause()
        assert (dock.composer.shell_mode, dock.composer.text) == (False, "")


async def test_escape_stops_a_shell_command_and_keeps_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        sent = _capture_turns(app)
        await _paste(app, pilot, "!echo started; sleep 30")
        await pilot.press("enter")
        for _ in range(100):
            await pilot.pause(0.02)
            if any(str(w.render()) == "started" for w in app.query(".shell-output")):
                break
        assert shell_running(app.controller)
        assert _hints(app) == "Esc Stop command"

        await pilot.press("h", "i", "enter")
        await pilot.pause()
        assert sent == []
        assert app.query_one("#dock", DockView).composer.text == "hi"

        await pilot.press("escape")
        await _shell_done(app, pilot)
        shell = app.runtime.record.tape.entries[-1].payload["shell"]
        assert shell["output"] == "started\n(stopped by the user)"


async def test_empty_shell_prompt_is_left_with_backspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        dock = app.query_one("#dock", DockView)
        await pilot.press("exclamation_mark")
        await pilot.pause()
        assert dock.query_one("#input-bar").has_class("-shell")
        await pilot.press("backspace")
        await pilot.pause()
        assert not dock.query_one("#input-bar").has_class("-shell")


async def test_recorded_shell_command_replays_without_starting_a_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    app.runtime.record.tape.append(
        "user", {"content": "! ls", "shell": {"command": "ls", "output": "[a] b"}}
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        outputs = [str(w.render()) for w in app.query(".shell-output")]
        assert outputs == ["[a] b"]
        assert app.controller is not None
        state = app.controller._transcript.state_machine.state
        assert state.value == "idle"


def test_shell_output_cleanup_and_preview() -> None:
    assert clean_output("\x1b[31mred\x1b[0m\r\n10%\r100%\n") == "red\n100%"
    assert tail_preview("1\n2\n3", limit=2) == "… 1 earlier lines\n2\n3"


async def test_dictation_is_undoable_and_respects_user_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = app.query_one("#dock", DockView).composer
        await pilot.press(*"fix")
        start, end = composer.insert_dictation("uh the test")
        assert composer.text == "fix uh the test"
        assert (start, end) == ((0, 4), (0, 15))

        assert composer.replace_dictation(start, end, "uh the test", "the test")
        assert composer.text == "fix the test"
        composer.undo()
        assert composer.text == "fix uh the test"
        composer.undo()
        assert composer.text == "fix"

        start, end = composer.insert_dictation("、修复\n登录")
        assert composer.text == "fix、修复\n登录"
        assert (start, end) == ((0, 3), (1, 2))
        assert not composer.replace_dictation(start, end, "other", "x")
        assert composer.text == "fix、修复\n登录"


async def test_voice_state_shows_in_footer_while_typing_stays_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 30)) as pilot:
        dock = app.query_one("#dock", DockView)
        dock.set_voice_state("recording", level=1.0, elapsed=63.4, message="Esc Cancel")
        await pilot.press("a")
        assert dock.composer.text == "a"
        hints = _hints(app)
        assert "● Recording 1:03" in hints and "█" in hints and "Esc Cancel" in hints
        assert dock.query_one("#input-bar").has_class("-recording")
        dock.set_voice_state("idle", message="Revised. Ctrl+Z restores it.")
        await pilot.pause()
        assert _hints(app) == "Revised. Ctrl+Z restores it."
        dock.set_voice_state("transcribing")
        assert "Transcribing" in _hints(app)
        dock.set_voice_state("idle")
        assert not dock.query_one("#input-bar").has_class("-recording")


async def test_escape_offers_voice_the_first_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    app.cancel_voice = lambda: True  # type: ignore[attr-defined]
    async with app.run_test() as pilot:
        await pilot.press("a", "escape")
        await pilot.pause()
        assert "Press Esc again" not in _hints(app)


@pytest.mark.parametrize("theme", ["sake-ink", "sake-paper", "nord", "textual-light"])
async def test_input_rules_render_in_every_theme(
    theme: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(60, 24)) as pilot:
        app.theme = theme
        await pilot.pause()
        bar = app.query_one("#input-bar")
        assert (bar.region.x, bar.region.width) == (0, 60)
        assert app.query_one("#footer").region.y == 23


async def test_toasts_stay_clear_of_the_input_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24), notifications=True) as pilot:
        app.notify("hello there")
        await pilot.pause(0.1)
        toast = app.screen.query_one("Toast")
        assert toast.region.bottom <= app.query_one("#dock").region.y


async def test_brackets_in_a_prompt_are_shown_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    text = "look [/b] at [bold]this[/bold]"
    app.runtime.record.tape.append_user(text)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert str(app.query_one("MessageView.user").render()) == text
