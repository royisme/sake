"""Copy text as soon as it is selected, and say where the copy went."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from textual import events
from textual.app import App
from textual.css.query import NoMatches
from textual.dom import NoScreen
from textual.widget import Widget
from textual.widgets import TextArea

from sake import config
from sake.app.tui.clipboard import CopyRoute, deliver_text


def has_selection(widget: Widget) -> bool:
    """Whether the click ``widget`` is handling ended a drag selection.

    A plain click clears the selection first, so clickable text can use this to
    ignore the click that Textual sends when a drag starts and ends on it.
    """
    try:
        return bool(widget.screen.selections)
    except NoScreen:
        return False


def _enabled() -> bool:
    try:
        return config.load_prefs().copy_on_select is not False
    except (OSError, ValueError):
        return True


def _message(text: str, route: CopyRoute) -> str:
    count = f"{len(text):,} character{'' if len(text) == 1 else 's'}"
    if route == "tmux":
        return f"Copied {count} to the tmux buffer"
    if route == "terminal":
        # The terminal never confirms an OSC 52 write, and some block it.
        return f"Sent {count} to your terminal's clipboard"
    return f"Copied {count} to clipboard"


class SelectionCopy(App[None]):
    """Copy on select for the transcript, sidebar, dialogs, and composer."""

    _copied_selections: object = None
    _copy_lock: asyncio.Lock | None = None

    def copy_to_clipboard(self, text: str) -> None:
        """Copy ``text`` in the background and report the result."""
        if not text:
            return
        self._clipboard = text
        self.run_worker(self._copy(text), group="clipboard")

    async def deliver_copy(self, text: str) -> CopyRoute:
        """Copy ``text`` by the best route here, leaving the report to the caller."""
        if self._copy_lock is None:
            self._copy_lock = asyncio.Lock()
        # One at a time, so the latest selection is what stays on the clipboard.
        async with self._copy_lock:
            return await deliver_text(text, self._write_osc52)

    def _write_osc52(self, text: str) -> None:
        latest = self._clipboard
        super().copy_to_clipboard(text)
        self._clipboard = latest  # a newer copy may already be waiting

    async def _copy(self, text: str) -> None:
        self._report(_message(text, await self.deliver_copy(text)))

    def _report(self, message: str) -> None:
        if len(self.screen_stack) == 1:
            with contextlib.suppress(NoMatches):
                dock: Any = self.query_one("#dock")
                dock.key_hints.show_notice(message)
                return
        self.notify(message, timeout=2, markup=False)

    def _copy_screen_selection(self) -> None:
        selections = self.screen.selections
        # Every mouse release lands here, even one that left the selection alone.
        if not selections or selections is self._copied_selections:
            return
        self._copied_selections = selections
        text = self.screen.get_selected_text()
        if text and text.strip() and _enabled():
            self.copy_to_clipboard(text)

    def on_text_selected(self, _event: events.TextSelected) -> None:
        """Copy when a drag over text ends."""
        self._copy_screen_selection()

    def on_click(self, event: events.Click) -> None:
        """Copy the block that a double or triple click selected."""
        if event.chain > 1:
            self._copy_screen_selection()

    def capture_mouse(self, widget: Widget | None) -> None:
        """Copy when a drag inside a text area ends.

        Text areas keep their own selection and hold the mouse while it grows.
        """
        area = self.mouse_captured
        super().capture_mouse(widget)
        if (
            widget is None
            and isinstance(area, TextArea)
            and area.selected_text.strip()
            and _enabled()
        ):
            self.copy_to_clipboard(area.selected_text)

    def on_text_area_changed(self, _event: TextArea.Changed) -> None:
        """Typing drops a transcript selection, so Ctrl+C acts normally again."""
        if self.screen.selections:
            self.screen.clear_selection()

    def copy_selection(self) -> bool:
        """Copy and drop the active selection; ``False`` when there is none."""
        if text := self.screen.get_selected_text():
            self.screen.clear_selection()
        elif isinstance(area := self.focused, TextArea) and area.selected_text:
            text = area.selected_text
            area.move_cursor(area.selection.end)
        else:
            return False
        self.copy_to_clipboard(text)
        return True


__all__ = ["SelectionCopy", "has_selection"]
