"""Slash-command dispatch package.

The one entry callers use is :class:`SlashCommandRouter`; built-in commands live
in the :data:`~sake.app.commands.dispatch.COMMANDS` table, and ``/goal`` (the
~110-line control-plane command) has its own module. See
``docs/design/front-end-structure.md`` Change 1.
"""

from sake.app.commands.dispatch import COMMANDS, CommandEntry
from sake.app.commands.router import SlashCommandRouter
from sake.app.commands.types import CommandResult

__all__ = ["COMMANDS", "CommandEntry", "CommandResult", "SlashCommandRouter"]
