"""Interactive session picker — a modal list of saved sessions, grouped by day.

Opened by the TUI when the user runs ``/sessions`` (the headless/server path
keeps the plain text table in ``router._cmd_sessions``). Mirrors ``LoginScreen``'s
``ModalScreen`` + ``OptionList`` structure. Selecting a session dismisses with
its id, which the app uses to resume that session.
"""

from __future__ import annotations

from datetime import UTC
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from sake.app.tui.live_sessions import (
    STATUS_GLYPHS as STATUS_GLYPHS,
)
from sake.app.tui.live_sessions import (
    render_session_row as render_session_row,
)
from sake.app.tui.menu_list import MenuList
from sake.session import SessionMeta


def _day_label(meta: SessionMeta) -> str:
    """Human-friendly day bucket for grouping (Today / YYYY-MM-DD)."""
    day = meta.updated.date()
    # Compare against the local date (meta.updated is UTC) for "Today".
    from datetime import datetime

    today = datetime.now(UTC).date()
    if day == today:
        return "Today"
    return day.isoformat()


class SessionsPicker(ModalScreen[str | None]):
    """Pick a saved session from a grouped list.

    Resolves to the selected ``SessionMeta.id``, or ``None`` when cancelled
    (Escape). Sessions are grouped by their ``updated`` day; day headers are
    non-selectable separator options.
    """

    CSS = """
    SessionsPicker { align: center middle; }
    #sessions-box {
        width: 90%;
        max-width: 72;
        min-width: 32;
        height: auto;
        max-height: 80%;
        padding: 1 2;
        background: $surface;
        border: round $primary;
    }
    #sessions-title { margin-bottom: 1; }
    #sessions-list { height: auto; max-height: 20; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, sessions: list[SessionMeta]) -> None:
        super().__init__()
        # Newest-first (store.list already sorts by updated desc, but be safe).
        self._sessions = sorted(sessions, key=lambda m: m.updated, reverse=True)

    def compose(self) -> ComposeResult:
        with Vertical(id="sessions-box"):
            yield Static("Resume a session", id="sessions-title")
            options = list(self._build_options())
            yield MenuList(*options, id="sessions-list", markup=False)

    def _build_options(self):
        """Yield Options grouped by day, with disabled header separators."""
        last_day: str | None = None
        for meta in self._sessions:
            day = _day_label(meta)
            if day != last_day:
                # Non-selectable group header.
                yield Option(f"— {day} —", id=f"header-{day}", disabled=True)
                last_day = day
            label = f"{meta.title}  ({meta.profile or '-'}@{meta.model or '-'})"
            yield Option(label, id=meta.id)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_option_list_option_selected(
        self,
        event: OptionList.OptionSelected,
    ) -> None:
        """A session was chosen — dismiss with its id."""
        if event.option.disabled:
            return  # a day header, not selectable
        self.dismiss(event.option.id)
