"""Slash-command autocomplete dropdown backed by ``commands.catalog``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual.message import Message
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from sake.app.commands.catalog import CompletionItem, query_command_completions
from sake.app.extensions.models import Skill
from sake.app.tui.key_hints import KeyHint
from sake.app.tui.menu_list import MenuList


def _filtered_items(
    prefix: str,
    skills: Sequence[Skill] = (),
    custom_commands: Mapping[str, Any] | None = None,
) -> list[CompletionItem]:
    raw = prefix.lstrip("/")
    if " " in raw:
        return []
    return query_command_completions(
        raw,
        frontend="tui",
        custom_commands=custom_commands,
        skills=skills,
        subsequence=False,
    )


def _filtered_commands(
    prefix: str,
    skills: Sequence[Skill] = (),
    custom_commands: Mapping[str, Any] | None = None,
) -> list[tuple[str, str]]:
    return [
        (item.name, item.description)
        for item in _filtered_items(prefix, skills, custom_commands)
    ]


def _primary_column_width(items: list[CompletionItem]) -> int:
    if not items:
        return 0
    longest = max(len(item.name) for item in items)
    return min(longest + 2, 30)


class _CommandOption(Option):
    """Option rendering aligned command name + description."""

    def __init__(self, item: CompletionItem, name_col: int) -> None:
        self.command_name = item.name
        self.requires_args = item.requires_args
        text = Text()
        text.append(item.name, style="bold")
        if item.description:
            text.append(" " * max(1, name_col - len(item.name)))
            text.append(item.description, style="dim")
        super().__init__(text, id=item.name)


@dataclass
class _EmptyState:
    """Marker for empty-state dropdown rows."""


class SlashAutocomplete(MenuList):
    """Filtered slash-command dropdown rendered above the composer."""

    DEFAULT_CSS = """
    SlashAutocomplete {
        display: none;
        height: auto;
        max-height: 10;
        min-height: 1;
        padding: 0 2 0 0;
        background: transparent;
        border: none;
    }
    SlashAutocomplete:focus {
        border: none;
    }
    """

    KEY_HINTS = (
        KeyHint("↑/↓", "Select"),
        KeyHint("Enter", "Run"),
        KeyHint("Tab", "Fill in"),
        KeyHint("Esc", "Close"),
    )

    class Selected(Message):
        """Posted when the user presses Enter on a highlighted command."""

        def __init__(self, command: str, *, requires_args: bool = False) -> None:
            super().__init__()
            self.command = command
            self.requires_args = requires_args

    class Completed(Message):
        """Posted when the user presses Tab to fill without executing."""

        def __init__(self, command: str) -> None:
            super().__init__()
            self.command = command

    class Dismissed(Message):
        """Posted when the user cancels the dropdown (Esc)."""

    def __init__(
        self,
        *args: Any,
        skills_provider: Callable[[], Sequence[Skill]] | None = None,
        custom_commands_provider: Callable[[], Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._query = ""
        self._skills_provider = skills_provider
        self._custom_commands_provider = custom_commands_provider

    def update_query(self, composer_text: str) -> None:
        """Re-filter options for ``composer_text`` and highlight the first match."""
        self._query = composer_text
        skills = self._skills_provider() if self._skills_provider is not None else ()
        custom = (
            self._custom_commands_provider()
            if self._custom_commands_provider is not None
            else None
        )
        items = _filtered_items(composer_text, skills, custom)
        name_col = _primary_column_width(items)
        options: list[Option] = [_CommandOption(item, name_col) for item in items]
        if not options:
            options = [Option(Text("  No matching commands", style="dim"), id="")]
        self.clear_options()
        self.add_options(options)
        if items:
            self.highlighted = 0

    def _selected_option(self) -> _CommandOption | None:
        idx = self.highlighted
        if idx is None:
            return None
        try:
            option = self.get_option_at_index(idx)
        except IndexError:
            return None
        return option if isinstance(option, _CommandOption) else None

    @property
    def selected_command(self) -> str | None:
        """The command name under the highlight, or ``None`` if empty-state."""
        opt = self._selected_option()
        return opt.command_name if opt is not None else None

    def action_select_current(self) -> None:
        """Enter: post :class:`Selected` for the highlighted command."""
        opt = self._selected_option()
        if opt is not None:
            self.post_message(
                self.Selected(opt.command_name, requires_args=opt.requires_args)
            )

    def action_complete_current(self) -> None:
        """Tab: post :class:`Completed` for the highlighted command."""
        cmd = self.selected_command
        if cmd is not None:
            self.post_message(self.Completed(cmd))

    def action_cancel(self) -> None:
        """Esc: post :class:`Dismissed`."""
        self.post_message(self.Dismissed())

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Route mouse clicks on an option to :meth:`action_select_current`."""
        event.stop()
        self.action_select_current()

    def on_key(self, event: Any) -> None:
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            self.action_select_current()
        elif event.key == "escape":
            event.prevent_default()
            event.stop()
            self.action_cancel()


__all__ = ["SlashAutocomplete"]
