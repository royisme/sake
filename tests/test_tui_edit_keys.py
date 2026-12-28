"""Editing keys that match Claude Code: words, deleted text, stash, history."""

from __future__ import annotations

from pathlib import Path

import pytest
from textual import events
from textual._xterm_parser import XTermParser

from sake.app import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.key_hints import KeyHintBar
from sake.app.tui.kill_ring import blank_start, word_end, word_start
from sake.app.tui.terminal_keys import install_key_sequences
from sake.app.tui.widgets import Composer
from sake.session import FileTapeStore


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    store = FileTapeStore(tmp_path / "sessions")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    runtime = build_app_runtime(workspace, store=store, trusted=True)
    return SakeApp(runtime=runtime, workspace=workspace, store=store, trusted=True)


def _composer(app: SakeApp) -> Composer:
    return app.query_one("#prompt-input", Composer)


def _set(app: SakeApp, text: str) -> Composer:
    composer = _composer(app)
    composer.text = text
    composer.move_cursor(composer.document.end)
    return composer


@pytest.mark.parametrize(
    ("sequence", "key"),
    [
        ("\x1b\r", "alt+enter"),
        ("\x1b\n", "alt+enter"),
        ("\x1b[13;2u", "shift+enter"),
        ("\x1b[27;2;13~", "shift+\r"),
        ("\x1b[27;3;13~", "\r"),
        ("\r", "enter"),
        ("\x1b\x7f", "alt+backspace"),
        ("\x17", "ctrl+w"),
    ],
)
def test_terminal_sequences_reach_the_right_key(sequence: str, key: str) -> None:
    install_key_sequences()
    keys = [e.key for e in XTermParser().feed(sequence) if isinstance(e, events.Key)]
    assert keys == [key]


def test_word_boundaries() -> None:
    path = "src/utils/foo.ts"
    starts = []
    index = len(path)
    while index:
        index = word_start(path, index)
        starts.append(path[index:])
    assert starts == ["ts", "foo.ts", "utils/foo.ts", path]
    assert blank_start(f"cat {path}", len(path) + 4) == 4
    assert word_end("a_b", 0) == 1
    assert word_start("修复登录 bug", 4) == 3


@pytest.mark.parametrize(
    ("key", "left"),
    [
        ("ctrl+w", "run "),
        ("alt+backspace", "run a/"),
        ("ctrl+backspace", "run a/"),
        ("ctrl+u", ""),
    ],
)
async def test_deleted_text_comes_back_with_ctrl_y(
    app: SakeApp, key: str, left: str
) -> None:
    async with app.run_test() as pilot:
        composer = _set(app, "run a/b")
        await pilot.press(key)
        assert composer.text == left
        await pilot.press("ctrl+y")
        assert composer.text == "run a/b"
        composer.undo()
        assert composer.text == left


async def test_repeated_deletes_join_and_alt_y_reaches_older_text(
    app: SakeApp,
) -> None:
    async with app.run_test() as pilot:
        composer = _set(app, "one\ntwo")
        await pilot.press("ctrl+u", "ctrl+u", "ctrl+u")
        assert composer.text == ""
        await pilot.press("ctrl+y")
        assert composer.text == "one\ntwo"

        composer = _set(app, "last")
        await pilot.press("ctrl+a", "ctrl+k", "ctrl+y")
        assert composer.text == "last"
        await pilot.press("alt+y")
        assert composer.text == "one\ntwo"
        await pilot.press("x", "alt+y")
        assert composer.text == "one\ntwox"


async def test_word_moves_and_forward_deletes(app: SakeApp) -> None:
    async with app.run_test() as pilot:
        composer = _set(app, "one two")
        await pilot.press("alt+b")
        assert composer.cursor_location == (0, 4)
        await pilot.press("alt+left", "alt+f")
        assert composer.cursor_location == (0, 3)
        await pilot.press("alt+d")
        assert composer.text == "one"
        await pilot.press("ctrl+a", "ctrl+d")
        assert composer.text == "ne"
        await pilot.press("ctrl+underscore")
        assert composer.text == "one"


async def test_word_delete_removes_a_paste_token_whole(app: SakeApp) -> None:
    async with app.run_test() as pilot:
        composer = _composer(app)
        body = "\n".join("abcd")
        app.post_message(events.Paste(body))
        await pilot.pause()
        assert composer.text == "[Pasted text #1 +3 lines]"
        await pilot.press("ctrl+w")
        assert composer.text == ""
        await pilot.press("ctrl+y")
        assert composer.pastes.expand(composer.text) == body


async def test_ctrl_s_stashes_and_restores_the_draft(app: SakeApp) -> None:
    async with app.run_test() as pilot:
        composer = _composer(app)
        await pilot.press("exclamation_mark", "l", "s", "left", "ctrl+s")
        await pilot.pause()
        assert (composer.text, composer.shell_mode) == ("", False)
        await pilot.press("ctrl+s")
        assert (composer.text, composer.shell_mode) == ("ls", True)
        assert composer.cursor_location == (0, 1)


async def test_up_reaches_prompts_from_earlier_sessions(
    app: SakeApp, tmp_path: Path
) -> None:
    assert app.store is not None
    older = app.store.create(cwd=tmp_path / "ws")
    older.tape.append_user("from before")
    app.runtime.record.tape.append_user("from now")
    async with app.run_test() as pilot:
        composer = _composer(app)
        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "from now"
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert composer.text == "from before"
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert composer.text == "from now"


async def test_double_escape_on_an_empty_prompt_opens_rewind(app: SakeApp) -> None:
    app.runtime.record.tape.append_user("first")
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.pause()
        hints = str(app.query_one(KeyHintBar).render())
        assert hints == "Press Esc again to rewind"
        await pilot.press("escape")
        await pilot.pause()
        assert app.query_one("#dock-picker").is_open  # type: ignore[attr-defined]
