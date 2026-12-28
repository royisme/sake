"""``@`` file-mention dropdown widget and dock wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from sake.app.tui.file_index import (
    AtMentionMatch,
    collect_workspace_files,
    extract_at_mention,
    filter_workspace_files,
    format_at_token,
    is_sensitive_path,
    resolve_mention,
    truncate_middle_path,
)
from sake.app.tui.key_hints import KeyHint
from sake.app.tui.menu_list import MenuList
from sake.provider.media import IMAGE_EXTENSIONS

_DEFAULT_LIMIT = 20
_NARROW_COLS = 60


class _FileOption(Option):
    def __init__(self, rel_path: str, display_label: str) -> None:
        self.rel_path = rel_path
        text = Text()
        if "/" in display_label:
            prefix, name = display_label.rsplit("/", 1)
            text.append(prefix + "/", style="dim")
            text.append(name, style="bold")
        else:
            text.append(display_label, style="bold")
        super().__init__(text, id=rel_path)


class FileMentionAutocomplete(MenuList):
    """Filtered ``@`` file-mention dropdown rendered above the composer."""

    DEFAULT_CSS = """
    FileMentionAutocomplete {
        display: none;
        height: auto;
        max-height: 10;
        min-height: 1;
        padding: 0 2 0 0;
        background: transparent;
        border: none;
    }
    FileMentionAutocomplete:focus {
        border: none;
    }
    """

    KEY_HINTS = (
        KeyHint("↑/↓", "Select"),
        KeyHint("Enter", "Insert"),
        KeyHint("Esc", "Close"),
    )

    class Selected(Message):
        """Posted when the user chooses a file with Tab, Enter, or click."""

        def __init__(self, rel_path: str) -> None:
            super().__init__()
            self.rel_path = rel_path

    class Dismissed(Message):
        """Posted when the user dismisses the file-mention dropdown."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._query = ""
        self._active_row = 0
        self._active_match: AtMentionMatch | None = None
        self._dismissed_key: tuple[int, int, str] | None = None

    def update_query(
        self,
        workspace: Path,
        query: str,
        *,
        row: int = 0,
        match: AtMentionMatch | None = None,
        width: int = 80,
    ) -> None:
        """Populate options for ``query`` within ``workspace``."""
        self._query = query
        self._active_row = row
        self._active_match = match
        files = collect_workspace_files(workspace)
        hits = filter_workspace_files(files, query, limit=_DEFAULT_LIMIT)
        narrow = 0 < width < _NARROW_COLS
        label_budget = max(20, width - 6) if narrow else 0
        options: list[Option] = [
            _FileOption(
                path,
                truncate_middle_path(path, label_budget) if narrow else path,
            )
            for path in hits
        ]
        if not options:
            options = [Option(Text("  No matching files", style="dim"), id="")]
        self.clear_options()
        self.add_options(options)
        if hits:
            self.highlighted = 0

    def _selected_option(self) -> _FileOption | None:
        idx = self.highlighted
        if idx is None:
            return None
        try:
            option = self.get_option_at_index(idx)
        except IndexError:
            return None
        return option if isinstance(option, _FileOption) else None

    @property
    def selected_path(self) -> str | None:
        """Relative path of the highlighted option, or ``None`` if empty."""
        opt = self._selected_option()
        return opt.rel_path if opt is not None else None

    def action_select_current(self) -> None:
        """Post :class:`Selected` for the highlighted path."""
        path = self.selected_path
        if path is not None:
            self.post_message(self.Selected(path))

    def action_cancel(self) -> None:
        """Record the dismissed token and close the dropdown."""
        if self._active_match is not None:
            self._dismissed_key = (
                self._active_row,
                self._active_match.start_col,
                self._active_match.query,
            )
        self.post_message(self.Dismissed())

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.action_select_current()

    def on_key(self, event: Any) -> None:
        if event.key in ("enter", "tab"):
            event.prevent_default()
            event.stop()
            self.action_select_current()
        elif event.key == "escape":
            event.prevent_default()
            event.stop()
            self.action_cancel()


def _composer_at_match(composer: Any) -> tuple[int, AtMentionMatch | None]:
    row, col = composer.cursor_location
    line = composer.document.get_line(row)
    return row, extract_at_mention(line[:col])


def _resolve_workspace(dock: Any) -> Path:
    controller = getattr(dock, "_controller", None)
    runtime = getattr(controller, "runtime", None) or getattr(dock.app, "runtime", None)
    ws = getattr(runtime, "workspace", None) or getattr(dock.app, "workspace", None)
    return Path(ws) if ws is not None else Path.cwd()


def sync_file_mention_dropdown(dock: Any) -> None:
    """Show, refresh, or hide ``#file-complete`` from the composer cursor state."""
    try:
        fc = dock.file_complete
    except NoMatches:
        return
    if (
        dock.slash_complete.display
        or dock.dock_picker.is_open
        or dock.approval_panel.is_open
    ):
        hide_file_complete(dock, refocus=False)
        return
    row, match = _composer_at_match(dock.composer)
    if match is None:
        fc._dismissed_key = None
        hide_file_complete(dock, refocus=False)
        return
    token_key = (row, match.start_col, match.query)
    if fc._dismissed_key == token_key:
        return
    fc._dismissed_key = None
    width = int(getattr(dock.app.size, "width", 80) or 80)
    fc.update_query(
        _resolve_workspace(dock),
        match.query,
        row=row,
        match=match,
        width=width,
    )
    fc.styles.display = "block"


def hide_file_complete(dock: Any, *, refocus: bool = True) -> None:
    """Hide and clear the file-mention dropdown."""
    try:
        fc = dock.file_complete
    except NoMatches:
        return
    was_visible = fc.styles.display != "none"
    fc.styles.display = "none"
    fc.clear_options()
    if refocus and was_visible and not dock.dock_picker.is_open:
        dock.focus_input()


def apply_file_mention_selection(dock: Any, rel_path: str) -> None:
    """Insert ``@path `` or attach image files without submitting the composer."""
    fc = dock.file_complete
    composer = dock.composer
    row, match = _composer_at_match(composer)
    if match is None and fc._active_match is not None:
        row, match = fc._active_row, fc._active_match
    hide_file_complete(dock, refocus=False)
    if match is None:
        dock.focus_input()
        return

    workspace = _resolve_workspace(dock)
    real_path = resolve_mention(workspace, rel_path)
    if real_path is None:
        dock.app.notify(f"{rel_path} is no longer available.", severity="warning")
    elif real_path.suffix.lower() in IMAGE_EXTENSIONS:
        composer.replace(
            "",
            (row, match.start_col),
            (row, match.end_col),
            maintain_selection_offset=False,
        )
        dock._attach_paths((real_path,))
    else:
        composer.replace(
            format_at_token(rel_path),
            (row, match.start_col),
            (row, match.end_col),
            maintain_selection_offset=False,
        )
    dock.focus_input()


def handle_file_mention_key(composer: Any, event: events.Key) -> bool:
    """Route navigation and selection keys while ``FileMentionAutocomplete`` is open."""
    try:
        fc = composer.app.query_one(FileMentionAutocomplete)
    except NoMatches:
        return False
    if not fc.display:
        return False
    if event.key in ("tab", "enter"):
        event.prevent_default()
        event.stop()
        if fc.selected_path is not None:
            fc.action_select_current()
        elif event.key == "enter":
            fc.action_cancel()
        return True
    actions = {
        "up": fc.action_cursor_up,
        "shift+tab": fc.action_cursor_up,
        "down": fc.action_cursor_down,
        "escape": fc.action_cancel,
    }
    action = actions.get(event.key)
    if action is None:
        return False
    event.prevent_default()
    event.stop()
    action()
    return True


__all__ = [
    "AtMentionMatch",
    "FileMentionAutocomplete",
    "apply_file_mention_selection",
    "collect_workspace_files",
    "extract_at_mention",
    "filter_workspace_files",
    "format_at_token",
    "handle_file_mention_key",
    "hide_file_complete",
    "is_sensitive_path",
    "sync_file_mention_dropdown",
    "truncate_middle_path",
]
