"""Transcript scrolling keys, and the pill shown while auto-follow is paused."""

from __future__ import annotations

import contextlib
import re
import sys
from typing import ClassVar

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.app import App
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.css.query import NoMatches
from textual.widget import Widget
from textual.widgets import Static

from sake.app.tui.textutil import truncate_plain
from sake.app.tui.theme import theme_for_app
from sake.app.tui.transcript_widgets import AssistantMessageView, MessageView
from sake.app.tui.turn_view import ActivityGroupView, ThinkingBlock

# macOS keyboards cannot send Ctrl+End to a terminal app, so suggest clicking.
KEY_HINT = "click" if sys.platform == "darwin" else "Ctrl+End"

_PREVIEW_COLS = 40
_MIN_PREVIEW_COLS = 8
_PREVIEW_TAIL_CHARS = 2000
_BLOCK_MARK_RE = re.compile(r"^(?:#{1,6}|>|[-*+]|\d+[.)])\s+")
_INLINE_MARK_RE = re.compile(r"\*+|`")


def _last_line(text: str, *, markdown: bool) -> str:
    for raw in reversed(text[-_PREVIEW_TAIL_CHARS:].splitlines()):
        line = raw.strip()
        if markdown:
            if line.startswith(("```", "~~~")):
                continue
            line = _INLINE_MARK_RE.sub("", _BLOCK_MARK_RE.sub("", line))
        if any(char.isalnum() for char in line):
            return " ".join(line.split())
    return ""


def preview_of(block: Widget) -> str:
    """Return the newest line of a transcript block, or ``""`` if it has none."""
    if isinstance(block, AssistantMessageView):
        return _last_line(block.text, markdown=True)
    if isinstance(block, (MessageView, ThinkingBlock)):
        return _last_line(block.text, markdown=False)
    if isinstance(block, ActivityGroupView) and block.steps:
        step = block.steps[-1]
        return _last_line(f"{step.tool_name} {step.args_summary}", markdown=False)
    return ""


def pill_label(new_lines: int, preview: str, width: int) -> tuple[str, str]:
    """Return the pill's main and dimmed text, dropping detail to fit ``width``."""
    if new_lines <= 0:
        main, preview = "↓ Jump to latest", ""
    else:
        main = f"↓ {new_lines:,} new line{'' if new_lines == 1 else 's'}"
    hint = f" · {KEY_HINT}"
    if cell_len(main + hint) > width:
        return truncate_plain(main, width), ""
    room = min(_PREVIEW_COLS, width - cell_len(main + hint) - 3)
    if preview and room >= _MIN_PREVIEW_COLS:
        # A constant width keeps the pill still while the preview streams.
        shown = truncate_plain(preview, room)
        return main, f"{hint} · {shown}{' ' * (room - cell_len(shown))}"
    return main, hint


def _rows(block: Widget) -> int:
    return block.virtual_region.height + block.styles.margin.bottom


class JumpToLatest(Static):
    """Counts the lines that arrived below the view; a click goes to the end.

    The furthest line the user has seen is remembered as a block plus a row in
    it, so folding or rewrapping the blocks above does not look like new output.
    """

    ALLOW_SELECT: ClassVar[bool] = False
    FOCUS_ON_CLICK = False

    DEFAULT_CSS = """
    JumpToLatest {
        layer: overlay;
        display: none;
        width: auto;
        height: 1;
        padding: 0 2;
        text-wrap: nowrap;
        background: $border;
        color: $foreground;
    }
    JumpToLatest:hover { background: $panel-lighten-2; }
    """

    def __init__(self, transcript: VerticalScroll, *, id: str) -> None:
        super().__init__("", markup=False, id=id)
        self._transcript = transcript
        self._seen: tuple[Widget, int] | None = None
        self._label: tuple[str, str] | None = None
        self._sync_queued = False

    def on_mount(self) -> None:
        for name in ("scroll_y", "virtual_size", "size"):
            self.watch(self._transcript, name, self._queue_sync, init=False)
        self.watch(self.app, "theme", self._restyle, init=False)

    def _queue_sync(self) -> None:
        # After the refresh, a transcript that follows its tail is at the end again.
        if not self._sync_queued:
            self._sync_queued = True
            self.call_after_refresh(self._sync)

    def _sync(self) -> None:
        self._sync_queued = False
        transcript = self._transcript
        below = round(transcript.max_scroll_y - transcript.scroll_y)
        blocks = [block for block in transcript.children if block.display]
        if below <= 0 or not blocks or not transcript.is_anchored:
            self._seen = (blocks[-1], _rows(blocks[-1])) if blocks else None
            self.display = False
            return
        new_lines = self._unseen_lines(blocks, below)
        preview = self._preview(blocks) if new_lines else ""
        label = pill_label(new_lines, preview, transcript.size.width - 4)
        if label != self._label:
            self._label = label
            self._restyle()
        self.display = True

    def _unseen_lines(self, blocks: list[Widget], below: int) -> int:
        end = self._transcript.virtual_size.height
        visible = end - below
        seen_line = visible
        if self._seen is not None and self._seen[0].parent is self._transcript:
            block, rows = self._seen
            seen_line = block.virtual_region.y + min(rows, _rows(block))
        if visible >= seen_line:
            seen_line = visible
            for block in reversed(blocks):
                if block.virtual_region.y <= visible:
                    self._seen = (block, visible - block.virtual_region.y)
                    break
        return max(0, end - seen_line)

    def _preview(self, blocks: list[Widget]) -> str:
        seen = self._seen[0] if self._seen is not None else None
        for block in reversed(blocks):
            if text := preview_of(block):
                return text
            if block is seen:
                break
        return ""

    def _restyle(self) -> None:
        if self._label is None:
            return
        main, detail = self._label
        text = Text(main, style="bold", no_wrap=True)
        text.append(detail, style=f"not bold {theme_for_app(self.app).get('fg2')}")
        self.update(text)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self._transcript.anchor()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()
        self._transcript.scroll_up(animate=False)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()
        self._transcript.scroll_down(animate=False)


class TranscriptScroll(App[None]):
    """Scroll the transcript from the keyboard, whatever has the focus."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("pageup", "transcript_page_up", show=False, priority=True),
        Binding("pagedown", "transcript_page_down", show=False, priority=True),
        Binding("ctrl+end", "transcript_latest", show=False, priority=True),
    ]

    def action_transcript_page_up(self) -> None:
        with contextlib.suppress(NoMatches):
            transcript = self.query_one("#transcript", VerticalScroll)
            # Paging pauses auto-follow even when there is nowhere to scroll.
            if transcript.max_scroll_y > 0:
                transcript.scroll_page_up(animate=False)

    def action_transcript_page_down(self) -> None:
        with contextlib.suppress(NoMatches):
            transcript = self.query_one("#transcript", VerticalScroll)
            if transcript.is_vertical_scroll_end:
                transcript.anchor()
            else:
                transcript.scroll_page_down(animate=False)

    def action_transcript_latest(self) -> None:
        """Go to the end of the transcript and follow new output again."""
        with contextlib.suppress(NoMatches):
            self.query_one("#transcript", VerticalScroll).anchor()


__all__ = ["KEY_HINT", "JumpToLatest", "TranscriptScroll", "pill_label", "preview_of"]
