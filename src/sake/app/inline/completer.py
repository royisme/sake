"""Slash-command completion for the inline prompt (backed by ``commands.catalog``)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document

from sake.app.commands.catalog import (
    entry_visible_on_frontend,
    query_command_completions,
    query_subcommand_completions,
)
from sake.app.commands.dispatch import COMMANDS
from sake.app.extensions.models import Skill


def default_command_descriptions(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return Inline-visible built-in descriptions merged with workspace ``extra``."""
    descriptions = {
        name: entry.description
        for name, entry in COMMANDS.items()
        if entry_visible_on_frontend(entry, "inline") and not entry.hidden
    }
    if extra:
        for name, desc in extra.items():
            if name not in COMMANDS:
                descriptions[name] = desc
    return descriptions


def _subsequence(candidate: str, partial: str) -> bool:
    remaining = iter(candidate)
    return all(char in remaining for char in partial)


class _DescStub:
    def __init__(self, description: str) -> None:
        self.description = description


class SlashCompleter(Completer):
    """Complete ``/`` commands, their subcommands, ``/skill:<name>``, and templates."""

    def __init__(
        self,
        commands_provider: Callable[[], dict[str, str]],
        skills_provider: Callable[[], Sequence[Skill]] | None = None,
    ) -> None:
        self._commands_provider = commands_provider
        self._skills_provider = skills_provider

    def _custom_commands(self) -> dict[str, _DescStub]:
        try:
            raw = self._commands_provider()
        except (OSError, ValueError, KeyError, TypeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {name: _DescStub(str(desc)) for name, desc in raw.items()}

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        """Yield command or subcommand completions for the text before the cursor."""
        text = document.text_before_cursor
        if not text.startswith("/"):
            return
        if " " in text:
            name, _, rest = text[1:].partition(" ")
            yield from self._subcommands(name, rest)
            return
        query = text[1:]
        skills = self._skills_provider() if self._skills_provider is not None else ()
        items = query_command_completions(
            query,
            frontend="inline",
            custom_commands=self._custom_commands(),
            skills=skills,
            subsequence=True,
        )
        prefix = [i for i in items if i.name.lower().startswith(query.lower())]
        loose = [i for i in items if not i.name.lower().startswith(query.lower())]
        for item in prefix + loose:
            yield Completion(
                f"/{item.name}",
                start_position=-len(text),
                display=f"/{item.name}",
                display_meta=item.description,
            )

    @staticmethod
    def _subcommands(name: str, rest: str) -> Iterable[Completion]:
        partial = rest.strip().lower()
        items = query_subcommand_completions(name, "", frontend="inline")
        for item in items:
            if not partial or _subsequence(item.name.lower(), partial):
                yield Completion(item.name, start_position=-len(partial))


__all__ = ["SlashCompleter", "default_command_descriptions"]
