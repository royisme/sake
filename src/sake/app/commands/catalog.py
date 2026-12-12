"""Shared slash-command completion query for TUI and Inline frontends."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sake.app.commands.dispatch import COMMANDS, CommandEntry

FrontendKind = Literal["tui", "inline", "headless"]

_POSITIONAL_ARG_RE = re.compile(r"\$[1-9]\b")


@dataclass(frozen=True)
class CompletionItem:
    """One normalized command or subcommand completion candidate."""

    name: str
    description: str
    requires_args: bool = False


def entry_visible_on_frontend(entry: CommandEntry, frontend: FrontendKind) -> bool:
    """Return True if ``entry`` is supported on ``frontend``."""
    if entry.tui_only and frontend != "tui":
        return False
    return not (entry.inline_only and frontend != "inline")


def _custom_requires_args(cmd: Any) -> bool:
    template = getattr(cmd, "body", None) or getattr(cmd, "template", None)
    if not isinstance(template, str):
        return False
    return bool(_POSITIONAL_ARG_RE.search(template))


def _custom_description(cmd: Any) -> str:
    desc = getattr(cmd, "description", "")
    return desc if isinstance(desc, str) else ""


def query_command_completions(
    query: str,
    *,
    frontend: FrontendKind,
    custom_commands: Mapping[str, Any] | None = None,
    skills: Sequence[Any] = (),
    subsequence: bool = False,
) -> list[CompletionItem]:
    """Return filtered command completions for ``query`` (without leading ``/``)."""
    lowered = query.lower()
    if lowered.startswith("skill:"):
        skill_prefix = lowered[len("skill:") :]
        items: list[CompletionItem] = []
        for skill in skills:
            if getattr(skill, "hidden", False):
                continue
            name = str(getattr(skill, "name", ""))
            if not name:
                continue
            if _matches(name.lower(), skill_prefix, subsequence=subsequence):
                desc = str(getattr(skill, "description", ""))
                items.append(CompletionItem(f"skill:{name}", desc, requires_args=False))
        return items

    results: list[CompletionItem] = []
    seen: set[str] = set()
    for name, entry in COMMANDS.items():
        if not entry_visible_on_frontend(entry, frontend):
            continue
        if entry.hidden and not lowered:
            continue
        if not _matches(name.lower(), lowered, subsequence=subsequence):
            continue
        seen.add(name)
        results.append(
            CompletionItem(
                name=name,
                description=entry.description,
                requires_args=entry.requires_args,
            )
        )

    if custom_commands:
        for name, cmd in custom_commands.items():
            # Built-in commands win (also prevents Textual DuplicateID crashes).
            if name in COMMANDS or name in seen:
                continue
            if not _matches(name.lower(), lowered, subsequence=subsequence):
                continue
            seen.add(name)
            results.append(
                CompletionItem(
                    name=name,
                    description=_custom_description(cmd),
                    requires_args=_custom_requires_args(cmd),
                )
            )
    return results


def query_subcommand_completions(
    command_name: str,
    prefix: str,
    *,
    frontend: FrontendKind,
) -> list[CompletionItem]:
    """Return static subcommand completions for ``command_name``."""
    entry = COMMANDS.get(command_name)
    if entry is None or not entry_visible_on_frontend(entry, frontend):
        return []
    lowered = prefix.lower()
    return [
        CompletionItem(name=sub, description=f"/{command_name} {sub}")
        for sub in entry.subcommands
        if sub.lower().startswith(lowered)
    ]


def _matches(candidate: str, query: str, *, subsequence: bool) -> bool:
    if not query:
        return True
    if candidate.startswith(query):
        return True
    if not subsequence:
        return False
    it = iter(candidate)
    return all(ch in it for ch in query)
