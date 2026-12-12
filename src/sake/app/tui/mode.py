"""TUI mode behavior."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.provider.types import ImageAttachment

if TYPE_CHECKING:
    from sake.app.tui.app import SakeApp


class ChatMode:
    """Route submitted text for the interactive chat mode."""

    def __init__(self, app: SakeApp) -> None:
        self.app = app

    async def submit_text(
        self,
        text: str,
        images: tuple[ImageAttachment, ...] = (),
    ) -> None:
        """Submit one user message (with optional images) or slash command."""
        text = text.strip()
        if not text and not images:
            return
        self.app._clear_welcome()
        if self.app.runtime is None or self.app.router is None:
            self.app.notify("Still starting up — try again.", severity="warning")
            return
        if text.startswith("/"):
            await self.app._run_command(text)
            return
        await self.app._submit_user_turn(text, images=images)
