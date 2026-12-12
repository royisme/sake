"""Context-usage warning banner shown above the input bar."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual.widgets import Static

from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app


class ContextWarnBanner(Static):
    """Warning strip prompting compaction when context usage is high."""

    DEFAULT_CSS = """
    ContextWarnBanner {
        display: none;
        height: auto;
        padding: 0 1;
        margin: 0 2 0 2;
        background: $warning 15%;
    }
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__("", *args, **kwargs)
        self.display = False

    @staticmethod
    def build_text(ctx_pct: float, theme: SakeTheme | None = None) -> Text:
        """Build the warning text for ``ctx_pct`` percent context usage."""
        resolved = theme or get_theme()
        warning_style = resolved.get("yellow")
        actions_style = resolved.get("fg2")
        text = Text()
        text.append(
            f"▲ Context {round(ctx_pct)}% used  ",
            style=warning_style or None,
        )
        text.append(
            "/compact summarize history · /new fresh session",
            style=actions_style or None,
        )
        return text

    def update_usage(
        self, ctx_pct: float | None, *, threshold_pct: float | None = None
    ) -> None:
        """Show the banner when ``ctx_pct`` reaches ``threshold_pct``."""
        if ctx_pct is None:
            self.display = False
            return
        try:
            theme = theme_for_app(self.app)
        except RuntimeError:
            theme = get_theme()
        threshold = (
            threshold_pct
            if threshold_pct is not None
            else theme.context_warn_threshold * 100.0
        )
        if ctx_pct < threshold:
            self.display = False
            return
        self.update(self.build_text(ctx_pct, theme))
        self.display = True


__all__ = ["ContextWarnBanner"]
