"""Horizontal level slider used by ``/effort``."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress

from rich.text import Text
from textual import events
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Static

from sake.app.commands.picker import SESSION_ONLY, PickerOption
from sake.app.level_track import layout_track
from sake.app.tui.key_hints import KeyHint, KeyHintBar
from sake.app.tui.theme import theme_for_app


class LevelSlider(Static, can_focus=True):
    """Pick one level with Left and Right; Enter saves it, ``s`` does not."""

    DEFAULT_CSS = """
    LevelSlider {
        display: none;
        height: auto;
        padding-left: 2;
    }
    """

    KEY_HINTS = (
        KeyHint("←/→", "Adjust"),
        KeyHint("Enter", "Save as default"),
        KeyHint("s", "This session only"),
        KeyHint("Esc", "Cancel"),
    )

    class Chosen(Message):
        """Posted with the level, prefixed by ``SESSION_ONLY`` after ``s``."""

        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__("", id=id)
        self._options: list[PickerOption] = []
        self.index = 0

    def set_options(self, options: Sequence[PickerOption], initial: str | None) -> None:
        """Show ``options`` and start on ``initial``."""
        self._options = list(options)
        values = [option.value for option in options]
        self.index = values.index(initial) if initial in values else 0
        self._redraw()

    def _redraw(self) -> None:
        if not self._options:
            return
        theme = theme_for_app(self.app)
        labels = [option.label for option in self._options]
        track = layout_track(labels, self.index, self.app.size.width - 4)
        out = Text(no_wrap=True)
        out.append(track.ends + "\n", style=theme.get("muted"))
        before, marker, after = track.rail
        out.append(before, style=theme.get("border_strong"))
        out.append(marker, style=theme.style("teal", bold=True))
        out.append(after + "\n", style=theme.get("border_strong"))
        for index, cell in enumerate(track.labels):
            if index != self.index:
                out.append(cell, style=theme.get("fg2"))
                continue
            # Take one space from each side so the bar frames the word.
            label = labels[index]
            start = max(0, cell.index(label) - 1)
            end = cell.index(label) + len(label) + 1
            out.append(cell[:start])
            chip = theme.style("on_accent", bg="teal", bold=True)
            if theme.no_color:
                chip = "bold reverse"
            out.append(cell[start:end], style=chip)
            out.append(cell[end:])
        out.append("\n" + self._options[self.index].description, theme.get("muted"))
        self.update(out)

    def on_resize(self) -> None:
        """Refit the track to the terminal."""
        self._redraw()

    def on_show(self) -> None:
        """Explain the keys while the slider is up."""
        with suppress(NoMatches):
            self.app.query_one(KeyHintBar).set_menu(self, self.KEY_HINTS)

    def on_hide(self) -> None:
        """Give the footer back."""
        with suppress(NoMatches):
            self.app.query_one(KeyHintBar).clear_menu(self)

    def on_key(self, event: events.Key) -> None:
        """Move with the arrows, choose with Enter or ``s``."""
        step = {"left": -1, "right": 1}.get(event.key)
        if step is not None:
            self.index = max(0, min(self.index + step, len(self._options) - 1))
            self._redraw()
        elif event.key in ("enter", "s"):
            prefix = SESSION_ONLY if event.key == "s" else ""
            self.post_message(self.Chosen(prefix + self._options[self.index].value))
        else:
            return
        event.prevent_default()
        event.stop()


__all__ = ["LevelSlider"]
