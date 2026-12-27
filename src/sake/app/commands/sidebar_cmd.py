"""``/sidebar`` slash command for the TUI workspace sidebar."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.app.commands.effects import ToggleSidebarEffect
from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter


def handle_sidebar(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Toggle, open, or close the workspace sidebar."""
    if router.frontend != "tui":
        return CommandResult("Workspace sidebar is only available in the TUI.")
    if args and args[0] not in ("open", "close"):
        return CommandResult("Usage: /sidebar [open|close]")
    return CommandResult("", effect=ToggleSidebarEffect(mode=args[0] if args else None))
