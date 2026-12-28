"""Grouped, progressive-disclosure ``/help`` rendering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sake.app.commands.catalog import FrontendKind, entry_visible_on_frontend
from sake.app.commands.dispatch import COMMANDS, RENAMED, CommandEntry

_GROUP_TITLES: dict[str, str] = {
    "core": "Core",
    "workflow": "Workflow & Extensions",
    "advanced": "Advanced",
}


def _aliases_for(target: str) -> list[str]:
    return [f"/{name}" for name, entry in COMMANDS.items() if entry.alias_of == target]


def _render_group(
    group: str,
    entries: list[tuple[str, CommandEntry]],
) -> list[str]:
    if not entries:
        return []
    width = max(len(name) + 1 for name, _ in entries)
    lines = [f"{_GROUP_TITLES[group]}:"]
    for name, entry in entries:
        cmd = f"/{name}".ljust(width)
        lines.append(f"  {cmd}  {entry.description}")
    return lines


def format_help(
    args: list[str],
    *,
    frontend: FrontendKind,
    custom_commands: Mapping[str, Any] | None = None,
) -> str:
    """Format ``/help``, ``/help all``, or ``/help <command>`` output."""
    if args:
        query = args[0].strip()
        if query.lower() == "all":
            return _format_overview(
                frontend=frontend,
                custom_commands=custom_commands,
                include_advanced=True,
            )
        return _format_single(query, custom_commands=custom_commands)
    return _format_overview(
        frontend=frontend,
        custom_commands=custom_commands,
        include_advanced=False,
    )


def _format_overview(
    *,
    frontend: FrontendKind,
    custom_commands: Mapping[str, Any] | None,
    include_advanced: bool,
) -> str:
    groups = (
        ("core", "workflow", "advanced") if include_advanced else ("core", "workflow")
    )
    sections: list[str] = []
    for group in groups:
        entries = [
            (name, entry)
            for name, entry in COMMANDS.items()
            if entry.group == group
            and not entry.hidden
            and entry_visible_on_frontend(entry, frontend)
        ]
        block = _render_group(group, entries)
        if block:
            sections.append("\n".join(block))

    if include_advanced:
        custom_lines: list[str] = []
        if custom_commands:
            for name, cmd in custom_commands.items():
                if name in COMMANDS:
                    continue
                desc = getattr(cmd, "description", "")
                line = f"  /{name}  {desc}" if desc else f"  /{name}"
                custom_lines.append(line)
        if custom_lines:
            sections.append("Custom commands:\n" + "\n".join(custom_lines))
        sections.append("Skills:\n  /skill:<name> [args]  Invoke a discovered skill")
    else:
        sections.append(
            "Run /help all for advanced commands and custom templates, "
            "or /help <command> for full usage."
        )

    return "\n\n".join(sections)


def _format_single(
    raw_name: str,
    *,
    custom_commands: Mapping[str, Any] | None,
) -> str:
    name = raw_name.lstrip("/")
    if name not in (custom_commands or {}):
        name = RENAMED.get(name, name)
    entry = COMMANDS.get(name)
    if entry is not None:
        lines = [entry.signature]
        if entry.description:
            lines.append(entry.description)
        if entry.alias_of:
            lines.append(f"Alias of: /{entry.alias_of}")
        aliases = _aliases_for(name)
        if aliases:
            lines.append(f"Aliases: {', '.join(aliases)}")
        if entry.subcommands:
            lines.append(f"Subcommands: {', '.join(entry.subcommands)}")
        return "\n".join(lines)

    if custom_commands and name in custom_commands:
        cmd = custom_commands[name]
        desc = getattr(cmd, "description", "")
        source = getattr(cmd, "source", None)
        lines = [f"/{name} (custom command)"]
        if desc:
            lines.append(str(desc))
        if source:
            lines.append(f"Source: {source}")
        return "\n".join(lines)

    return f"Unknown command: /{name}. Run /help."
