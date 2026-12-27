"""Tests for widgets.py: Composer height auto-grow, R3 ActionSpinner, R6 InlineRadioSelect."""  # noqa: E501

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Markdown, OptionList

from sake.app.tui.widgets import (
    COMPOSER_PLACEHOLDER,
    ActionSpinner,
    AssistantMessageView,
    Composer,
    InlineRadioSelect,
)


def _static_text(widget: Any) -> str:
    """Return the string last passed to widget.update().

    Textual 8.x stores the content as a private name-mangled attribute on
    Static; this helper insulates tests from that internal detail.
    """
    return str(widget._Static__content)


# ---------------------------------------------------------------------------
# Composer — height auto-grow only (token-count preview removed)
# ---------------------------------------------------------------------------


class _ComposerApp(App[None]):
    """Minimal harness: Composer only."""

    def compose(self) -> ComposeResult:
        yield Composer(id="prompt-input")


@pytest.mark.asyncio
async def test_composer_grows_height_on_text_change() -> None:
    """Composer height increases as lines are added (up to _MAX_LINES)."""
    app = _ComposerApp()
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input", Composer)
        composer.focus()
        # Start at height 1
        await pilot.pause()
        assert composer.styles.height.value == 1

        # Insert a newline to get a second line
        await pilot.press("ctrl+j")
        await pilot.pause()
        assert composer.styles.height.value == 2


@pytest.mark.asyncio
async def test_composer_grows_height_on_soft_wrap() -> None:
    """A long single line that soft-wraps grows the composer, not just newlines."""
    app = _ComposerApp()
    async with app.run_test(size=(40, 20)) as pilot:
        composer = pilot.app.query_one("#prompt-input", Composer)
        composer.focus()
        composer.insert("word " * 20)
        await pilot.pause()
        assert "\n" not in composer.text
        assert composer.styles.height.value == composer.wrapped_document.height > 1

        await pilot.resize_terminal(80, 20)
        await pilot.pause()
        assert composer.styles.height.value == composer.wrapped_document.height


@pytest.mark.asyncio
async def test_composer_sets_self_explanatory_placeholder() -> None:
    """Composer stays clean with no persistent placeholder text clutter."""
    app = _ComposerApp()
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input", Composer)
        assert COMPOSER_PLACEHOLDER == ""
        assert composer.placeholder == COMPOSER_PLACEHOLDER
        assert composer.placeholder == ""
        assert composer.text == ""


# ---------------------------------------------------------------------------
# R3 — ActionSpinner lifecycle
# ---------------------------------------------------------------------------


class _SpinnerApp(App[None]):
    """Harness that mounts an ActionSpinner by ID."""

    def compose(self) -> ComposeResult:
        yield ActionSpinner(label="Testing", id="spinner")


@pytest.mark.asyncio
async def test_spinner_animates_over_time() -> None:
    """R3: rendered text changes between ticks."""
    app = _SpinnerApp()
    async with app.run_test() as pilot:
        spinner = pilot.app.query_one("#spinner", ActionSpinner)

        # Wait for a tick (0.1 s interval), capture before and after
        await pilot.pause(0.15)
        first = _static_text(spinner)

        await pilot.pause(0.25)
        second = _static_text(spinner)

        # Text must have changed (frame cycled or elapsed counter advanced)
        assert first != second


@pytest.mark.asyncio
async def test_spinner_stop_finalises_and_cancels_timer() -> None:
    """R3: stop() finalises the text and the timer stops ticking."""
    app = _SpinnerApp()
    async with app.run_test() as pilot:
        spinner = pilot.app.query_one("#spinner", ActionSpinner)

        await pilot.pause(0.15)
        spinner.stop("Done!")
        await pilot.pause()

        # Timer handle must be cleared
        assert spinner._timer is None
        # Text must show the success message
        assert "Done!" in _static_text(spinner)

        # No further changes after stop
        text_after_stop = _static_text(spinner)
        await pilot.pause(0.25)
        assert _static_text(spinner) == text_after_stop


@pytest.mark.asyncio
async def test_spinner_interrupt_finalises_and_cancels_timer() -> None:
    """R3: interrupt() finalises the text and the timer stops ticking."""
    app = _SpinnerApp()
    async with app.run_test() as pilot:
        spinner = pilot.app.query_one("#spinner", ActionSpinner)

        await pilot.pause(0.15)
        spinner.interrupt()
        await pilot.pause()

        assert spinner._timer is None
        settled = _static_text(spinner)
        assert "⊘  Interrupted (" in settled
        assert "Cup set down" not in settled


@pytest.mark.asyncio
async def test_spinner_timer_stopped_on_unmount() -> None:
    """R3: on_unmount stops the timer (no ticks against removed widget)."""
    app = _SpinnerApp()
    async with app.run_test() as pilot:
        spinner = pilot.app.query_one("#spinner", ActionSpinner)
        await pilot.pause(0.15)

        # Remove the widget; on_unmount must cancel the timer
        await spinner.remove()
        await pilot.pause()

        assert spinner._timer is None


# ---------------------------------------------------------------------------
# R6 — InlineRadioSelect keyboard selection resolves asyncio.Future
# ---------------------------------------------------------------------------


class _RadioApp(App[None]):
    """Harness that mounts an InlineRadioSelect."""

    def __init__(self, question: str, options: list[str]) -> None:
        super().__init__()
        self._question = question
        self._options = options

    def compose(self) -> ComposeResult:
        yield InlineRadioSelect(self._question, self._options, id="radio")


@pytest.mark.asyncio
async def test_inline_radio_selects_first_option_with_enter() -> None:
    """R6: pressing Enter on the first option resolves the future with that option."""
    app = _RadioApp("Choose:", ["Alpha", "Beta", "Gamma"])
    async with app.run_test() as pilot:
        radio = pilot.app.query_one("#radio", InlineRadioSelect)
        option_list = radio.query_one(OptionList)

        # OptionList is focused on mount
        assert option_list == pilot.app.focused

        # Enter selects the highlighted (first) option
        await pilot.press("enter")
        await pilot.pause()

        result = await asyncio.wait_for(radio.result, timeout=1.0)
        assert result == "Alpha"


@pytest.mark.asyncio
async def test_inline_radio_selects_second_option_with_down_enter() -> None:
    """R6: Down then Enter selects the 2nd option."""
    app = _RadioApp("Pick one:", ["Yes", "No"])
    async with app.run_test() as pilot:
        radio = pilot.app.query_one("#radio", InlineRadioSelect)

        await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()

        result = await asyncio.wait_for(radio.result, timeout=1.0)
        assert result == "No"


@pytest.mark.asyncio
async def test_inline_radio_removes_itself_after_selection() -> None:
    """R6: widget removes itself from DOM after selection."""
    app = _RadioApp("Confirm:", ["OK", "Cancel"])
    async with app.run_test() as pilot:
        await pilot.press("enter")
        await pilot.pause()

        # Widget should no longer be in the DOM
        assert len(pilot.app.query(InlineRadioSelect)) == 0


@pytest.mark.asyncio
async def test_inline_radio_ask_coroutine() -> None:
    """R6: ask() coroutine suspends until selection and returns the chosen string."""
    app = _RadioApp("Trust?", ["Yes", "No"])

    async with app.run_test() as pilot:
        radio = pilot.app.query_one("#radio", InlineRadioSelect)

        # Start ask() as a background task
        ask_task = asyncio.ensure_future(radio.ask())

        # Navigate down (select "No") then confirm
        await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()

        answer = await asyncio.wait_for(ask_task, timeout=1.0)
        assert answer == "No"


# ---------------------------------------------------------------------------
# Regression: InlineRadioSelect must be constructible outside a running loop.
# Earlier versions called asyncio.get_event_loop() in __init__, which raises
# RuntimeError on Python 3.14 when no loop is current. The future is now
# created lazily on mount.
# ---------------------------------------------------------------------------


def test_inline_radio_constructible_outside_running_loop() -> None:
    """Constructing InlineRadioSelect with no event loop must not raise.

    The future is created on mount (inside the app loop), not in __init__.
    """
    # No running loop here — this is a plain (non-async) test.
    radio = InlineRadioSelect("Trust?", ["Yes", "No"])
    assert radio.result is None


@pytest.mark.asyncio
async def test_inline_radio_future_created_on_mount() -> None:
    """On mount the future exists and is tied to the running loop."""
    app = _RadioApp("Pick:", ["A", "B"])
    async with app.run_test() as pilot:
        radio = pilot.app.query_one("#radio", InlineRadioSelect)
        # Future now exists and is not yet resolved.
        assert radio.result is not None
        assert not radio.result.done()


# ---------------------------------------------------------------------------
# AssistantMessageView — Markdown-rendered streaming assistant bubble.
# Verifies it parses markdown (not Rich markup), survives literal brackets,
# and exposes the ``.text`` compat shim that mirrors ``Markdown.source``.
# ---------------------------------------------------------------------------


class _MarkdownApp(App[None]):
    """Harness that mounts an AssistantMessageView by ID."""

    def compose(self) -> ComposeResult:
        yield AssistantMessageView(id="md")


@pytest.mark.asyncio
async def test_assistant_message_view_renders_markdown_source() -> None:
    """update() parses the markdown and source holds the raw text."""
    app = _MarkdownApp()
    async with app.run_test() as pilot:
        md = pilot.app.query_one("#md", AssistantMessageView)
        await md.update("# Hello\n\nworld")
        await pilot.pause()

        # .source (and the .text shim) hold the raw markdown we set.
        assert "# Hello" in md.source
        assert "world" in md.source


@pytest.mark.asyncio
async def test_assistant_message_view_literal_brackets_survive() -> None:
    """Literal '[' in content renders verbatim — no MarkupError, no drop.

    Under the old Static(markup=True) path an unknown tag like '[urgent]'
    would be silently dropped; Markdown parses markdown-it so it is literal.
    """
    app = _MarkdownApp()
    async with app.run_test() as pilot:
        md = pilot.app.query_one("#md", AssistantMessageView)
        await md.update("see [notes] and [PR-42] for details")
        await pilot.pause()

        # Both bracket pairs survive in the source (no exception raised).
        assert "[notes]" in md.source
        assert "[PR-42]" in md.source


@pytest.mark.asyncio
async def test_assistant_message_view_text_shim_mirrors_source() -> None:
    """The .text compat property returns the same string as .source."""
    app = _MarkdownApp()
    async with app.run_test() as pilot:
        md = pilot.app.query_one("#md", AssistantMessageView)
        await md.update("some markdown")
        await pilot.pause()

        assert md.text == md.source


@pytest.mark.asyncio
async def test_assistant_message_view_streaming_via_markdown_stream() -> None:
    """MarkdownStream.write appends deltas into the widget source."""
    app = _MarkdownApp()
    async with app.run_test() as pilot:
        md = pilot.app.query_one("#md", AssistantMessageView)
        stream = Markdown.get_stream(md)
        try:
            await stream.write("## Title\n\n")
            await stream.write("body with `[x]` code\n")
            await pilot.pause()
        finally:
            await stream.stop()
        await pilot.pause()

        assert "## Title" in md.source
        assert "body with" in md.source
        # Literal [x] inside the inline-code survives intact.
        assert "[x]" in md.source
