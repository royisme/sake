"""The pill shown while the transcript is scrolled away from its newest output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from rich.cells import cell_len
from textual.containers import VerticalScroll
from textual.events import MouseScrollUp

from sake.app.build import build_app_runtime
from sake.app.tui import MessageView, SakeApp
from sake.app.tui.jump_latest import (
    KEY_HINT,
    JumpToLatest,
    pill_label,
    preview_of,
)
from sake.app.tui.screens.modals.shortcuts import ShortcutsModal
from sake.app.tui.turn_view import ThinkingBlock
from sake.app.tui.widgets import AssistantMessageView, Composer
from sake.provider.types import StreamEvent
from sake.session import FileTapeStore
from tests.test_tui import FakeProvider, _response


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("done")]),
    )
    return SakeApp(runtime=runtime, trusted=True)


def _pill(app: SakeApp) -> JumpToLatest:
    return app.query_one(JumpToLatest)


def _text(app: SakeApp) -> str:
    return _pill(app).render_line(0).text.strip()


async def _settle(pilot: Any) -> None:
    for _ in range(3):
        await pilot.pause()


async def _fill(pilot: Any, count: int = 40) -> VerticalScroll:
    transcript = pilot.app.query_one("#transcript", VerticalScroll)
    await transcript.mount(*[MessageView(f"old {i}") for i in range(count)])
    await _settle(pilot)
    assert transcript.is_vertical_scroll_end
    return transcript


async def _add(pilot: Any, *lines: str) -> None:
    transcript = pilot.app.query_one("#transcript", VerticalScroll)
    await transcript.mount(*[MessageView(line) for line in lines])
    await _settle(pilot)


async def test_counts_new_lines_and_click_follows_again(app: SakeApp) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        transcript = await _fill(pilot)
        composer = app.query_one("#prompt-input", Composer)
        composer.focus()
        assert not _pill(app).display

        await pilot.press("pageup")
        await _settle(pilot)
        assert _text(app) == f"↓ Jump to latest · {KEY_HINT}"
        held = transcript.scroll_y

        await _add(pilot, "first", "second 最新一行")
        assert transcript.scroll_y == held
        assert _text(app) == f"↓ 4 new lines · {KEY_HINT} · second 最新一行"

        await pilot.click(JumpToLatest)
        await _settle(pilot)
        assert transcript.is_vertical_scroll_end
        assert not _pill(app).display
        assert app.focused is composer

        await _add(pilot, "followed")
        assert transcript.is_vertical_scroll_end
        assert not _pill(app).display


async def test_ctrl_end_follows_a_streaming_reply(app: SakeApp) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        transcript = await _fill(pilot)
        await app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.press("pageup")

        async def stream(start: int) -> None:
            for i in range(start, start + 5):
                delta = f"- item **{i}**\n"
                await app._on_stream_event(StreamEvent(type="text", delta=delta))
            await app._transcript.segment.flush()
            await _settle(pilot)

        await stream(0)
        assert "new lines" in _text(app)
        assert _text(app).endswith("· item 4")
        await pilot.press("ctrl+end")
        await stream(5)
        assert transcript.is_vertical_scroll_end
        assert not _pill(app).display


async def test_count_drops_as_new_lines_are_read(app: SakeApp) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        transcript = await _fill(pilot)
        transcript.scroll_relative(y=-3, animate=False)
        await _settle(pilot)
        await _add(pilot, *[f"new {i}" for i in range(5)])
        assert _text(app).startswith("↓ 10 new lines")
        transcript.scroll_relative(y=7, animate=False)
        await _settle(pilot)
        assert _text(app).startswith("↓ 6 new lines")
        # Lines that were already read stay read after scrolling up again.
        transcript.scroll_relative(y=-9, animate=False)
        await _settle(pilot)
        assert _text(app).startswith("↓ 6 new lines")


async def test_unfolding_above_is_not_new_output(app: SakeApp) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        block = ThinkingBlock("a\nb\nc\nd", finished=True)
        await app.query_one("#transcript").mount(block)
        await _fill(pilot)
        await pilot.press("pageup")
        block.set_expanded(True)
        await _settle(pilot)
        assert _text(app) == f"↓ Jump to latest · {KEY_HINT}"


@pytest.mark.parametrize("key", ["pageup", "pagedown"])
async def test_paging_with_nowhere_to_go_keeps_following(
    app: SakeApp, key: str
) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _add(pilot, "short")
        await pilot.press(key)
        transcript = await _fill(pilot)
        await pilot.press("pagedown")
        await _add(pilot, "more")
        assert transcript.is_vertical_scroll_end


async def test_sending_a_prompt_goes_to_the_end(app: SakeApp) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        transcript = await _fill(pilot)
        await pilot.press("pageup")
        app.query_one("#prompt-input", Composer).text = "hello"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await _settle(pilot)
        assert transcript.is_vertical_scroll_end
        assert not _pill(app).display


async def test_clearing_the_transcript_hides_the_pill(app: SakeApp) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        transcript = await _fill(pilot)
        await pilot.press("pageup")
        await _settle(pilot)
        assert _pill(app).display
        await transcript.remove_children()
        await _settle(pilot)
        assert not _pill(app).display
        await _fill(pilot)
        assert not _pill(app).display


async def test_wheel_works_over_the_pill_and_modals_keep_the_key(
    app: SakeApp,
) -> None:
    async with app.run_test(size=(100, 30)) as pilot:
        transcript = await _fill(pilot)
        await pilot.press("pageup")
        await _settle(pilot)
        held = transcript.scroll_y
        await pilot._post_mouse_events([MouseScrollUp], JumpToLatest)
        await _settle(pilot)
        assert transcript.scroll_y < held
        held = transcript.scroll_y
        app.push_screen(ShortcutsModal())
        await _settle(pilot)
        await pilot.press("ctrl+end")
        await _settle(pilot)
        assert transcript.scroll_y == held


@pytest.mark.parametrize("width", [8, 20, 30, 46, 60, 120])
def test_label_fits_the_width(width: int) -> None:
    main, detail = pill_label(1234, "指的是发生了" * 10, width)
    assert cell_len(main + detail) <= width
    assert main.startswith("↓ 1,234"[: width - 1])
    assert pill_label(1, "", 60)[0] == "↓ 1 new line"


def test_preview_skips_markup_only_lines() -> None:
    view = AssistantMessageView()
    view._markdown = "## **Title** `x`\n\n```\n---\n"
    assert preview_of(view) == "Title x"
