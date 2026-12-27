"""Integration and unit tests for the ? shortcuts modal and widgets split."""

from __future__ import annotations

import asyncio
import struct
import zlib
from pathlib import Path

import pytest
from textual.widgets import Static

from sake.agent.harness.ask import Choice, Question
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp, transcript_widgets, widgets
from sake.app.tui.key_hints import KeyHintBar
from sake.app.tui.screens.modals.shortcuts import ShortcutsModal, render_shortcuts_text
from sake.app.tui.views import DockView
from sake.provider.media import store_image_bytes
from sake.session import FileTapeStore


def _make_png(width: int = 2, height: int = 2) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    return b"\x89PNG\r\n\x1a\n" + ihdr + iend


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SAKE_ATTACHMENTS_DIR", str(tmp_path / "attachments"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
    )
    return SakeApp(runtime=runtime, trusted=True)


def test_widgets_reexport_transcript_widgets() -> None:
    for name in (
        "ActionSpinner",
        "AssistantMessageView",
        "InlineRadioSelect",
        "MessageView",
    ):
        assert getattr(widgets, name) is getattr(transcript_widgets, name)


def test_render_shortcuts_text_narrow_compact_layout() -> None:
    text = render_shortcuts_text(40)
    plain = text.plain
    assert "Input & Send" in plain
    assert "Mode & Model" in plain
    assert "Shift+Tab" in plain
    assert "? / F1" in plain
    assert max(len(line) for line in plain.splitlines()) <= 38


@pytest.mark.asyncio
@pytest.mark.parametrize("close_key", ["escape", "question_mark", "q"])
async def test_question_mark_opens_shortcuts_and_close_refocuses_composer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    close_key: str,
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        assert pilot.app.focused is dock.composer

        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(pilot.app.screen, ShortcutsModal)
        assert dock.composer.text == ""

        await pilot.press(close_key)
        await pilot.pause()
        assert not isinstance(pilot.app.screen, ShortcutsModal)
        assert pilot.app.focused is dock.composer


@pytest.mark.asyncio
async def test_question_mark_with_text_inserts_literal_char(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        dock.composer.text = "why"
        dock.composer.move_cursor(dock.composer.document.end)

        await pilot.press("question_mark")
        await pilot.pause()
        assert not isinstance(pilot.app.screen, ShortcutsModal)
        assert dock.composer.text == "why?"


@pytest.mark.asyncio
async def test_question_mark_with_attachment_does_not_open_modal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        attachment = store_image_bytes(
            _make_png(), media_type="image/png", name="a.png"
        )
        dock.attachment_bar.add(attachment)
        await pilot.pause()

        await pilot.press("question_mark")
        await pilot.pause()
        assert not isinstance(pilot.app.screen, ShortcutsModal)
        assert dock.composer.text == "?"


@pytest.mark.asyncio
async def test_f1_fallback_opens_modal_even_with_text_and_ignores_repeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        dock.composer.text = "draft"

        await pilot.press("f1")
        await pilot.pause()
        assert isinstance(pilot.app.screen, ShortcutsModal)
        depth = len(pilot.app.screen_stack)

        await pilot.press("f1")
        await pilot.pause()
        assert len(pilot.app.screen_stack) == depth


@pytest.mark.asyncio
async def test_narrow_40_cols_mounts_modal_and_keeps_idle_hints_short(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    async with app.run_test(size=(40, 24)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        hints = dock.query_one("#key-hints", KeyHintBar)
        assert "? Help" in str(hints.render())

        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(pilot.app.screen, ShortcutsModal)
        body = pilot.app.screen.query_one("#shortcuts-body", Static)
        assert "Shift+Tab" in str(body.render())


@pytest.mark.asyncio
async def test_question_mark_does_not_open_modal_when_dock_picker_is_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        question = Question(
            prompt="Pick",
            options=[
                Choice(label="One", value="one"),
                Choice(label="Two", value="two"),
            ],
        )
        task = asyncio.create_task(dock.dock_picker.ask_nullable(question))
        await pilot.pause()
        assert dock.dock_picker.is_open

        await pilot.press("question_mark")
        await pilot.pause()
        assert not isinstance(pilot.app.screen, ShortcutsModal)

        await pilot.press("escape")
        await task
