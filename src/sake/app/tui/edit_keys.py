"""Composer editing keys that follow Claude Code and readline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from textual import events
from textual.document._document import Document

from sake.app.tui.kill_ring import (
    KillRing,
    blank_start,
    cover_spans,
    line_end,
    line_start,
    word_end,
    word_start,
)

if TYPE_CHECKING:
    from sake.app.tui.widgets import Composer

# Some terminals report Shift+Enter and Alt+Enter with xterm's modifyOtherKeys
# format, which Textual names after the raw carriage return.
NEWLINE_KEYS = frozenset({"ctrl+j", "shift+enter", "alt+enter", "shift+\r", "\r"})
HISTORY_KEYS = {"ctrl+p": "up", "ctrl+n": "down"}

_Boundary = Callable[[str, int], int]
_MOVES: dict[str, _Boundary] = {
    "alt+b": word_start,
    "alt+left": word_start,
    "ctrl+left": word_start,
    "alt+f": word_end,
    "alt+right": word_end,
    "ctrl+right": word_end,
}
_KILLS: dict[str, _Boundary] = {
    "ctrl+w": blank_start,
    "alt+backspace": word_start,
    "ctrl+backspace": word_start,
    "alt+d": word_end,
    "alt+delete": word_end,
    "ctrl+u": line_start,
    "super+backspace": line_start,
    "ctrl+k": line_end,
}


@dataclass(frozen=True)
class _Stash:
    text: str
    cursor: tuple[int, int]
    shell_mode: bool


class EditKeys:
    """Handles the keys above for one composer and keeps their state."""

    def __init__(self, composer: Composer) -> None:
        self._composer = composer
        self._ring = KillRing()
        self._stash: _Stash | None = None
        self._last: Literal["kill", "yank"] | None = None
        self._yanked = (0, 0)
        self._actions: dict[str, Callable[[], None]] = {
            **dict.fromkeys(NEWLINE_KEYS, lambda: self._insert("\n")),
            "ctrl+y": self._yank,
            "ctrl+s": self._toggle_stash,
            "ctrl+underscore": composer.undo,
            "ctrl+shift+minus": composer.undo,
            "ctrl+shift+z": composer.redo,
            "super+shift+z": composer.redo,
        }

    def handle(self, event: events.Key) -> bool:
        """Run the edit bound to ``event``; return False when there is none."""
        key, last, self._last = event.key, self._last, None
        if key == "alt+f" and not self._composer.text:
            return False  # bubbles to the app's "Fix failed turn"
        if (move := _MOVES.get(key)) is not None:
            self._move(move)
        elif (boundary := _KILLS.get(key)) is not None:
            self._kill(boundary, joined=last == "kill")
        elif key == "alt+y" and last == "yank":
            self._yank_older()
        elif (action := self._actions.get(key)) is not None:
            action()
        else:
            return False
        event.prevent_default()
        event.stop()
        return True

    @property
    def _document(self) -> Document:
        return cast(Document, self._composer.document)

    def _index(self, location: tuple[int, int]) -> int:
        return self._document.get_index_from_location(location)

    def _location(self, index: int) -> tuple[int, int]:
        return self._document.get_location_from_index(index)

    def _insert(self, text: str) -> None:
        composer = self._composer
        composer.replace(text, *composer.selection, maintain_selection_offset=False)
        composer.scroll_cursor_visible()

    def _move(self, boundary: _Boundary) -> None:
        composer = self._composer
        index = self._index(composer.cursor_location)
        composer.move_cursor(self._location(boundary(composer.text, index)))

    def _kill(self, boundary: _Boundary, *, joined: bool) -> None:
        composer = self._composer
        text = composer.text
        cursor = self._index(composer.cursor_location)
        if composer.selection.is_empty:
            target = boundary(text, cursor)
        else:
            joined = False
            target = self._index(composer.selection.start)
        start, end = cover_spans(
            min(cursor, target),
            max(cursor, target),
            composer.pastes.token_spans(text),
        )
        if start == end:
            return
        self._ring.add(text[start:end], before=target < cursor, joined=joined)
        composer.history.checkpoint()
        composer.replace(
            "",
            self._location(start),
            self._location(end),
            maintain_selection_offset=False,
        )
        self._last = "kill"

    def _put(self, text: str, start: int, end: int) -> None:
        composer = self._composer
        composer.history.checkpoint()
        composer.replace(
            text,
            self._location(start),
            self._location(end),
            maintain_selection_offset=False,
        )
        self._yanked = (start, start + len(text))
        self._last = "yank"

    def _yank(self) -> None:
        if (text := self._ring.latest()) is not None:
            start, end = sorted(map(self._index, self._composer.selection))
            self._put(text, start, end)

    def _yank_older(self) -> None:
        if (text := self._ring.older()) is not None:
            self._put(text, *self._yanked)

    def _toggle_stash(self) -> None:
        composer = self._composer
        if composer.text:
            self._stash = _Stash(
                composer.text, composer.cursor_location, composer.shell_mode
            )
            composer.clear_after_submit()
            composer.show_notice("Draft stashed · Ctrl+S brings it back")
        elif (stash := self._stash) is not None:
            self._stash = None
            composer.reset_input_history()
            composer.set_shell_mode(stash.shell_mode)
            composer.text = stash.text
            composer.move_cursor(stash.cursor)
            composer.show_notice("Draft restored")


async def handle_history_key(composer: Composer, key: str, runtime: Any) -> bool:
    """Step through earlier prompts from the first or last visual row."""
    if not composer.selection.is_empty:
        return False
    location, history = composer.cursor_location, composer.input_history
    if key == "up" and composer.navigator.is_first_wrapped_line(location):
        await history.load_earlier(runtime)
        item = history.older(runtime, composer.text)
    elif key == "down" and composer.navigator.is_last_wrapped_line(location):
        if (item := history.newer(runtime, composer.text)) is None:
            return False
    else:
        return False
    if item is not None:
        composer.apply_history_text(item)
    return True


__all__ = ["HISTORY_KEYS", "NEWLINE_KEYS", "EditKeys", "handle_history_key"]
