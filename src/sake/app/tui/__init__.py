"""Textual terminal UI for interactive sake sessions.

The package splits along its seams: ``widgets`` (display), ``screens`` (modal
dialogs and routes), and ``app`` (the App shell).  Public names are re-exported
here so ``sake.app.tui`` stays a stable import path.
"""

from sake.app.tui.app import SakeApp
from sake.app.tui.screens.modals.trust import resolve_trust
from sake.app.tui.widgets import MessageView

__all__ = ["MessageView", "SakeApp", "resolve_trust"]
