"""Read-only grouped keyboard shortcuts modal with narrow-screen layout."""

from __future__ import annotations

from typing import ClassVar

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import BindingType
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

SHORTCUT_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Input & Send",
        (
            ("Enter", "Send / steer"),
            ("Ctrl+Q", "Queue follow-up"),
            ("Shift+Enter", "Insert newline"),
            ("Alt+Enter / Ctrl+J", "Insert newline"),
            ("\\ then Enter", "Insert newline"),
            ("!", "Run a shell command"),
            ("↑ / ↓", "History / queue"),
            ("Ctrl+R", "Search history"),
            ("Tab", "Complete / accept"),
            ("Ctrl+V", "Paste image"),
            ("Ctrl+G", "Voice input"),
            ("Ctrl+C / Esc Esc", "Clear draft (↑ restores)"),
            ("Ctrl+S", "Stash / restore draft"),
        ),
    ),
    (
        "Edit",
        (
            ("Ctrl+A / Ctrl+E", "Line start / end"),
            ("Alt+B / Alt+F", "Previous / next word"),
            ("Ctrl+W", "Delete back to space"),
            ("Alt+⌫ / Alt+D", "Delete previous / next word"),
            ("Ctrl+U / Ctrl+K", "Delete to line start / end"),
            ("Ctrl+Y", "Paste deleted text"),
            ("Alt+Y", "Older deleted text"),
            ("Ctrl+_ / Ctrl+Z", "Undo"),
        ),
    ),
    (
        "Run Control",
        (
            ("Esc / Ctrl+C", "Interrupt turn"),
            ("Ctrl+B", "Background step"),
            ("Esc Esc", "Rewind (idle, no draft)"),
            ("Alt+R", "Retry failed"),
            ("Alt+F", "Fix with sake"),
            ("Ctrl+D Ctrl+D", "Quit"),
        ),
    ),
    (
        "Transcript & Fold",
        (
            ("Ctrl+T", "Focus blocks"),
            ("↑ / ↓", "Select block"),
            ("Enter", "Toggle block"),
            ("Ctrl+O", "Reasoning / output"),
            ("PgUp / PgDn", "Scroll transcript"),
            ("Ctrl+End", "Jump to latest output"),
            ("Drag / double-click", "Select and copy"),
            ("Ctrl+C", "Copy selection, if any"),
        ),
    ),
    (
        "Mode & Model",
        (
            ("Shift+Tab", "Cycle mode (Auto → Plan → Ask)"),
            ("Alt+P", "Cycle model"),
            ("Shift+↑ / Shift+↓", "Raise / lower effort"),
            ("Ctrl+X then = / -", "Raise / lower effort"),
            ("F2", "Toggle workspace sidebar"),
            ("F6", "Switch input/sidebar focus"),
            ("? / F1", "Shortcuts help"),
            ("/", "Slash commands"),
            ("@", "Mention file"),
        ),
    ),
)

_NARROW_MODAL_COLS = 60


def _pad_right(text: str, cols: int) -> str:
    pad = max(0, cols - cell_len(text))
    return text + (" " * pad)


def render_shortcuts_text(width: int = 80) -> Text:
    """Build grouped shortcut lines adapted to the available modal width."""
    narrow = 0 < width < _NARROW_MODAL_COLS
    content_width = max(24, width - 6) if width > 0 else 66
    key_col = min(13, max(10, content_width // 3)) if narrow else 20

    out = Text()
    for group_idx, (title, items) in enumerate(SHORTCUT_GROUPS):
        if group_idx > 0:
            out.append("\n\n")
        out.append(title, style="bold underline")
        for key, label in items:
            out.append("\n")
            if narrow:
                if cell_len(key) >= key_col or (
                    key_col + cell_len(label) > content_width
                ):
                    out.append(key, style="bold")
                    if cell_len(key) + 2 + cell_len(label) <= content_width:
                        out.append("  ")
                        out.append(label, style="dim")
                    else:
                        out.append(f"\n  {label}", style="dim")
                else:
                    out.append(_pad_right(key, key_col), style="bold")
                    out.append(label, style="dim")
            else:
                out.append("  ")
                out.append(_pad_right(key, key_col), style="bold")
                out.append(label, style="dim")
    return out


class ShortcutsModal(ModalScreen[None]):
    """Grouped read-only keyboard shortcut reference modal."""

    CSS = """
    ShortcutsModal {
        align: center middle;
    }
    #shortcuts-box {
        width: 92%;
        max-width: 72;
        min-width: 30;
        height: auto;
        max-height: 85%;
        padding: 1 2;
        background: $surface;
        border: round $primary;
    }
    #shortcuts-title {
        text-style: bold;
        margin-bottom: 1;
    }
    #shortcuts-scroll {
        height: auto;
        max-height: 24;
    }
    #shortcuts-body {
        height: auto;
    }
    #shortcuts-footer {
        margin-top: 1;
        color: $text-muted;
    }
    Screen.-narrow #shortcuts-box {
        width: 96%;
        padding: 1 1;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        ("escape", "close", "Close"),
        ("q", "close", "Close"),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="shortcuts-box"):
            yield Static("Keyboard shortcuts", id="shortcuts-title")
            with VerticalScroll(id="shortcuts-scroll"):
                yield Static(
                    render_shortcuts_text(self._target_width()),
                    id="shortcuts-body",
                    markup=False,
                )
            yield Static("Esc / ? / q  Close", id="shortcuts-footer")

    def _target_width(self) -> int:
        try:
            return int(self.app.size.width or 80)
        except RuntimeError:
            return 80

    def _refresh_body(self, width: int) -> None:
        self.query_one("#shortcuts-body", Static).update(render_shortcuts_text(width))

    def on_mount(self) -> None:
        self._refresh_body(self._target_width())
        self.query_one("#shortcuts-scroll", VerticalScroll).focus()

    def on_resize(self, event: events.Resize) -> None:
        self._refresh_body(event.size.width)

    def action_close(self) -> None:
        """Dismiss the shortcuts modal."""
        self.dismiss(None)

    def on_key(self, event: events.Key) -> None:
        if event.character == "?":
            event.prevent_default()
            event.stop()
            self.action_close()


__all__ = ["SHORTCUT_GROUPS", "ShortcutsModal", "render_shortcuts_text"]
