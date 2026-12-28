"""Tests for the TUI motion system: deterministic copy, frames, widget lifecycle.

See ``docs/design/tui-motion-system.md`` §Testing.
"""

from __future__ import annotations

import asyncio
from typing import Any, get_args

import pytest
from rich.cells import cell_len
from rich.text import Text
from textual.app import App, ComposeResult

from sake.app.tui.motion import (
    AnimatedStatic,
    FrameSequence,
    SakeMotionCopy,
    WaitLine,
    WaitLineData,
    pour_frames,
)
from sake.app.tui.motion.copy import _PHRASE, _PRIMARY
from sake.app.tui.motion.types import MotionKind

_BANNED = (
    "drunk",
    "tipsy",
    "hangover",
    "intoxicat",
    "sake bomb",
    "party",
    "shot",
    "chug",
    "poured",
    "polishing",
    "pouring",
    "heating the kettle",
    "cup set down",
    "spilled",
    "serving tools",
    "reading the label",
    "awaiting a sip",
)


def _static_text(widget: Any) -> str:
    return str(widget._Static__content)


# --------------------------------------------------------------------------- #
# Pure copy tests
# --------------------------------------------------------------------------- #


def test_phrase_is_deterministic_and_free_of_jargon() -> None:
    copy = SakeMotionCopy()
    assert copy.phrase("model_wait", 0) == ""
    assert copy.phrase("bash", 99) == ""
    assert copy.phrase("success", 0) == "Done"
    assert copy.phrase("error", 3) == "Failed"
    assert copy.phrase("cancelled", 7) == "Interrupted"


def test_every_motion_kind_maps_to_phrase_or_explicit_none() -> None:
    for kind in get_args(MotionKind):
        assert kind in _PRIMARY, f"{kind} missing a primary line"
        assert kind in _PHRASE, f"{kind} missing a phrase entry (use None)"
    assert SakeMotionCopy().phrase("idle") == ""


def test_primary_fills_count_for_plural_kinds() -> None:
    copy = SakeMotionCopy()
    assert copy.primary("bash", count=2) == "Running 2 shell commands…"
    assert copy.primary("bash") == "Running shell command…"
    assert copy.primary("model_wait") == "Thinking…"
    assert copy.primary("read") == "Reading files…"
    assert copy.primary("write") == "Writing files…"
    assert copy.primary("edit") == "Editing files…"
    assert copy.primary("approval") == "Waiting for approval…"


def test_no_banned_vocabulary_anywhere() -> None:
    phrases = [p for opts in _PHRASE.values() if opts for p in opts]
    corpus = " ".join([*_PRIMARY.values(), *phrases]).lower()
    for word in _BANNED:
        assert word not in corpus, f"banned vocabulary leaked: {word}"


def test_pour_frames_are_non_empty_and_match_source_count() -> None:
    from sake.app.tui.motion.pixel_sake import POUR_FRAMES

    frames = pour_frames()
    assert len(frames) == POUR_FRAMES
    assert all(isinstance(f, Text) and f.plain.strip() for f in frames)


def test_pour_frames_are_same_height_and_width() -> None:
    frames = pour_frames()
    heights = {len(frame.plain.splitlines()) for frame in frames}
    widths = {
        tuple(cell_len(line) for line in frame.plain.splitlines()) for frame in frames
    }
    assert len(heights) == 1
    assert len(widths) == 1


def test_open_and_pour_pixel_sequences_have_distinct_captions_and_uniform_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.app.tui.motion.pixel_sake import OPEN_FRAMES, POUR_FRAMES
    from sake.app.tui.motion.welcome import open_sequence, pour_sequence
    from sake.app.welcome import format_version_tag

    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    ver_tag = format_version_tag()
    opening = open_sequence()
    pouring = pour_sequence()

    assert opening.loop is False and pouring.loop is False
    assert len(opening.frames) == OPEN_FRAMES
    assert len(pouring.frames) == POUR_FRAMES
    assert opening.final_frame is not None and pouring.final_frame is not None
    assert "開酒 · open" in opening.final_frame.plain
    assert "乾杯 · cheers" in pouring.final_frame.plain
    assert "s a k e" in opening.final_frame.plain
    assert "s a k e" in pouring.final_frame.plain
    assert ver_tag in opening.final_frame.plain
    assert ver_tag in pouring.final_frame.plain
    assert opening.final_frame.spans and pouring.final_frame.spans

    for seq in (opening, pouring):
        heights = {len(f.plain.splitlines()) for f in seq.frames}
        widths = {
            tuple(cell_len(ln) for ln in f.plain.splitlines()) for f in seq.frames
        }
        assert len(heights) == 1
        assert len(widths) == 1


def test_welcome_sequence_degrades_for_no_motion_and_tiny_viewports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.app.tui.motion.welcome import open_sequence, pour_sequence

    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    tiny = pour_sequence(width=30, height=16)
    assert len(tiny.frames) == 1
    assert "s a k e" in tiny.frames[0].plain
    assert "乾杯 · cheers" in tiny.frames[0].plain
    assert "▀" not in tiny.frames[0].plain

    monkeypatch.setenv("SAKE_NO_MOTION", "1")
    static_open = open_sequence()
    assert len(static_open.frames) == 1
    assert "開酒 · open" in static_open.frames[0].plain

    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    dumb_pour = pour_sequence()
    assert len(dumb_pour.frames) == 1
    assert "乾杯 · cheers" in dumb_pour.frames[0].plain


@pytest.mark.parametrize("mode", ["open", "pour"])
def test_pixel_sequences_settle_without_loose_droplets(mode: Any) -> None:
    from sake.app.tui.motion.pixel_sake import OPEN_FRAMES, POUR_FRAMES, render_grid

    total = OPEN_FRAMES if mode == "open" else POUR_FRAMES
    final = render_grid(mode, total - 1, total)
    bottle_cols, cup_cols = range(12, 22), range(34, 46)
    for row in final:
        for x, color in enumerate(row):
            assert not color or x in bottle_cols or x in cup_cols
    assert all(render_grid(mode, i, total) != final for i in range(total // 2))


def test_pour_fills_the_cup_monotonically() -> None:
    from sake.app.tui.motion.pixel_sake import POUR_FRAMES, render_grid

    empty = [
        sum(row[34:46].count(7) for row in render_grid("pour", i, POUR_FRAMES)[23:30])
        for i in range(POUR_FRAMES)
    ]
    # The stream crosses the cup mid-pour, so compare resting points only.
    assert empty[0] > empty[POUR_FRAMES // 2] > empty[-1] == 0


def test_light_palette_changes_ink_but_not_shape() -> None:
    from sake.app.tui.motion.welcome import settled_welcome

    dark, light = settled_welcome("pour"), settled_welcome("pour", dark=False)
    assert dark.plain == light.plain
    assert dark.spans != light.spans


# --------------------------------------------------------------------------- #
# WaitLine rendering (mounted — needs theme variables / app console)
# --------------------------------------------------------------------------- #


class _WaitApp(App[None]):
    def __init__(self, data: WaitLineData) -> None:
        super().__init__()
        self._data = data

    def compose(self) -> ComposeResult:
        yield WaitLine(self._data, id="wait")


@pytest.mark.asyncio
async def test_wait_line_includes_elapsed_interrupt_hint_and_omits_missing_tokens() -> (
    None
):
    data = WaitLineData(primary="Running shell command…", kind="bash")
    app = _WaitApp(data)
    async with app.run_test() as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.15)
        text = _static_text(wait)
        assert "\n" not in text
        assert "Running shell command…" in text
        assert "Esc×2 to interrupt" not in text  # noqa: RUF001
        assert "s)" in text
        assert "Heating the kettle" not in text
        assert "tokens" not in text


@pytest.mark.asyncio
async def test_wait_line_shows_token_metrics_when_present() -> None:
    data = WaitLineData(primary="Writing…", kind="model_stream", token_out=300)
    app = _WaitApp(data)
    async with app.run_test() as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.15)
        assert "↓ 300 tokens" in _static_text(wait)


@pytest.mark.asyncio
async def test_wait_line_settled_states_use_plain_honest_copy() -> None:
    app = _WaitApp(WaitLineData(primary="Thinking…", kind="model_wait"))
    async with app.run_test() as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.05)
        wait.stop()
        text = _static_text(wait)
        assert text.startswith("✓  Thought for ") and text.endswith("s")
        assert "Poured" not in text
        assert wait._timer is None

    app_tool = _WaitApp(WaitLineData(primary="Running shell command…", kind="bash"))
    async with app_tool.run_test() as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.05)
        wait.stop()
        text = _static_text(wait)
        assert text.startswith("✓  Done (") and text.endswith("s)")
        assert "Poured" not in text

    app_cancel = _WaitApp(WaitLineData(primary="Thinking…", kind="model_wait"))
    async with app_cancel.run_test() as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.05)
        wait.interrupt()
        text = _static_text(wait)
        assert text.startswith("⊘  Interrupted (") and text.endswith("s)")
        assert "Cup set down" not in text

    app_fail = _WaitApp(WaitLineData(primary="Thinking…", kind="model_wait"))
    async with app_fail.run_test() as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.05)
        wait.fail()
        await pilot.pause(0.85)
        text = _static_text(wait)
        assert text.startswith("✗") and "Failed" in text and text.endswith("s)")
        assert "Spilled" not in text


# --------------------------------------------------------------------------- #
# AnimatedStatic lifecycle
# --------------------------------------------------------------------------- #


class _AnimApp(App[None]):
    def compose(self) -> ComposeResult:
        yield AnimatedStatic(id="anim")


@pytest.mark.asyncio
async def test_animated_static_advances_then_settles_on_final() -> None:
    app = _AnimApp()
    async with app.run_test() as pilot:
        anim = pilot.app.query_one("#anim", AnimatedStatic)
        seq = FrameSequence(
            frames=(Text("one"), Text("two")),
            interval=0.05,
            loop=False,
            final_frame=Text("settled"),
        )
        anim.start(seq)
        # Checked before yielding: a busy machine may advance during a pause.
        assert "one" in _static_text(anim)
        # Finite sequence runs to its final frame and stops the timer.
        # A busy machine delivers the ticks late, so wait for the end, not a time.
        async with asyncio.timeout(10):
            while anim._timer is not None:
                await pilot.pause(0.05)
        assert "settled" in _static_text(anim)
        assert anim._timer is None


@pytest.mark.asyncio
async def test_animated_static_stop_cancels_timer() -> None:
    app = _AnimApp()
    async with app.run_test() as pilot:
        anim = pilot.app.query_one("#anim", AnimatedStatic)
        anim.start(FrameSequence(frames=(Text("a"), Text("b")), interval=0.05))
        await pilot.pause(0.1)
        anim.stop(Text("done"))
        assert anim._timer is None
        assert "done" in _static_text(anim)


@pytest.mark.asyncio
async def test_animated_static_unmount_cancels_timer() -> None:
    app = _AnimApp()
    async with app.run_test() as pilot:
        anim = pilot.app.query_one("#anim", AnimatedStatic)
        anim.start(FrameSequence(frames=(Text("a"), Text("b")), interval=0.05))
        await pilot.pause(0.1)
        await anim.remove()
        await pilot.pause()
        assert anim._timer is None


def test_reveal_combining_marks_capped_and_linear() -> None:
    import time

    from sake.app.motion.reveal import RevealBuffer

    buffer = RevealBuffer()
    buffer.start(0.0)
    text = "a" + "\u0301" * 20_000
    started = time.process_time()
    for pos in range(0, len(text), 8):
        buffer.feed(text[pos : pos + 8])
    elapsed = time.process_time() - started
    assert elapsed < 2.0
    out = ""
    now = 0.0
    for _ in range(2000):
        now += 0.05
        out += buffer.tick(now)
        if buffer.backlog_chars == 0:
            break
    assert out + buffer.flush() == text


@pytest.mark.asyncio
async def test_welcome_art_repaints_when_theme_switches(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.tui import SakeApp
    from sake.app.tui.blocks import WelcomeBox

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SAKE_NO_MOTION", "1")
    app = SakeApp(workspace=tmp_path, trusted=True)
    async with app.run_test(size=(100, 34)) as pilot:
        await pilot.pause()
        app.theme = "sake-ink"
        await pilot.pause()
        box = app.query_one("#welcome", WelcomeBox)
        dark: Any = box._Static__content
        app.theme = "sake-paper"
        await pilot.pause()
        light: Any = box._Static__content
        assert "▀" in light.plain
        assert dark.spans != light.spans
