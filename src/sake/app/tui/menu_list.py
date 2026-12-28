"""Option list whose selected row is unmistakable, with or without focus."""

from __future__ import annotations

from contextlib import suppress
from typing import ClassVar

from rich.segment import Segment
from rich.style import Style
from textual.css.query import NoMatches
from textual.strip import Strip
from textual.widgets import OptionList

from sake.app.tui.key_hints import KeyHint, KeyHintBar

POINTER = "❯ "  # noqa: RUF001 - same caret as the prompt
_NOT_DIM = Style(dim=False)


class MenuList(OptionList):
    """List with a pointer and a solid bar on the selected row.

    The dropdowns above the composer never take focus, so the bar must not
    depend on ``:focus``. The pointer keeps the row readable without color.
    While the list is on screen the footer shows ``KEY_HINTS``.
    """

    DEFAULT_CSS = """
    MenuList > .option-list--option-highlighted,
    MenuList:focus > .option-list--option-highlighted {
        background: $secondary;
        color: $block-cursor-foreground;
        text-style: bold;
    }
    """

    KEY_HINTS: ClassVar[tuple[KeyHint, ...]] = (
        KeyHint("↑/↓", "Select"),
        KeyHint("Enter", "Confirm"),
        KeyHint("Esc", "Cancel"),
    )

    def _get_left_gutter_width(self) -> int:
        return len(POINTER)

    def render_line(self, y: int) -> Strip:
        """Draw the row after its pointer, undimmed when it is selected."""
        strip = super().render_line(y)
        lines = self._lines
        number = self.scroll_offset.y + y
        if number >= len(lines):
            return strip
        index, offset = lines[number]
        first = next(iter(strip), None)
        style = first.style if first is not None else None
        if self.highlighted != index:
            return Strip([Segment(" " * len(POINTER), style), *strip])
        pointer = POINTER if offset == 0 else " " * len(POINTER)
        return Strip(
            [
                Segment(text, (style or Style()) + _NOT_DIM, control)
                for text, style, control in [Segment(pointer, style), *strip]
            ]
        )

    def on_show(self) -> None:
        """Explain the keys that move and confirm the selection."""
        with suppress(NoMatches):
            self.app.query_one(KeyHintBar).set_menu(self, self.KEY_HINTS)

    def on_hide(self) -> None:
        """Give the footer back."""
        with suppress(NoMatches):
            self.app.query_one(KeyHintBar).clear_menu(self)


__all__ = ["MenuList"]
