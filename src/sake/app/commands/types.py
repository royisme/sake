"""Shared slash-command types.

``CommandResult`` is the one shape every command handler returns and every
caller (TUI, server) inspects — kept here so the dispatch table, the router,
and the ``/goal`` module all import it from one place without a cycle.
"""

from __future__ import annotations

from dataclasses import dataclass

from sake.app.commands.effects import FrontendEffect


@dataclass(frozen=True)
class CommandResult:
    """Result returned after running a slash command.

    ``prompt``, when set, is text the caller should submit as a user turn.
    ``effect``, when set, requests a host or UI action executed by the frontend.
    """

    message: str
    should_quit: bool = False
    prompt: str | None = None
    effect: FrontendEffect | None = None
