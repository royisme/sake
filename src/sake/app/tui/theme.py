"""Token-driven dark/light theme for the TUI."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from textual.theme import Theme

ThemeMode = Literal["ink", "paper", "dark", "light"]

SAKE_INK_THEME: str = "sake-ink"
SAKE_PAPER_THEME: str = "sake-paper"
SAKE_DARK_THEME: str = "sake-dark"
SAKE_LIGHT_THEME: str = "sake-light"
DEFAULT_THEME: str = SAKE_INK_THEME


@dataclass(frozen=True)
class StateVisual:
    """Glyph, color token, and label encoding one turn state."""

    glyph: str
    color_token: str
    label: str
    animated: bool = False
    threshold: float | None = None


@lru_cache(maxsize=1)
def load_tokens() -> dict[str, Any]:
    """Load the bundled token JSON (cached)."""
    path = Path(__file__).with_name("tokens.json")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def is_no_color() -> bool:
    """Return True when the ``NO_COLOR`` environment variable is set."""
    return bool(os.environ.get("NO_COLOR"))


class SakeTheme:
    """Resolved semantic colors for one mode, honoring ``NO_COLOR``."""

    def __init__(
        self, mode: ThemeMode = "ink", *, no_color: bool | None = None
    ) -> None:
        self.mode: ThemeMode = mode
        self.no_color: bool = is_no_color() if no_color is None else no_color
        self._tokens: dict[str, Any] = load_tokens()

    def raw(self, role_or_token: str) -> str:
        """Resolve a semantic role or token name to its hex value."""
        roles: dict[str, str] = self._tokens.get("roles", {})
        token = roles.get(role_or_token, role_or_token)
        themes: dict[str, dict[str, str]] = self._tokens["themes"]
        return themes[self.mode][token]

    def get(self, role_or_token: str) -> str:
        """Resolve a color, or ``""`` under ``NO_COLOR``."""
        return "" if self.no_color else self.raw(role_or_token)

    def state(self, name: str) -> StateVisual:
        """Return the visual encoding for a turn state name."""
        entry: dict[str, Any] = self._tokens["states"][name]
        threshold = entry.get("threshold")
        return StateVisual(
            glyph=str(entry["glyph"]),
            color_token=str(entry["color"]),
            label=str(entry["label"]),
            animated=bool(entry.get("animated", False)),
            threshold=float(threshold) if threshold is not None else None,
        )

    def state_color(self, name: str) -> str:
        """Return the hex color for a state, or ``""`` under ``NO_COLOR``."""
        if self.no_color:
            return ""
        return self.raw(self.state(name).color_token)

    def style(
        self,
        fg: str | None = None,
        *,
        bg: str | None = None,
        bold: bool = False,
        italic: bool = False,
    ) -> str:
        """Build a Rich style string from token names and modifiers."""
        parts: list[str] = []
        if fg is not None and not self.no_color:
            parts.append(self.get(fg))
        if bg is not None and not self.no_color:
            parts.append(f"on {self.get(bg)}")
        if bold:
            parts.append("bold")
        if italic:
            parts.append("italic")
        return " ".join(parts)

    @property
    def prose_max_cols(self) -> int:
        """Maximum prose column width from the typography tokens."""
        return int(self._tokens["typography"]["tui_prose_max_cols"])

    @property
    def context_warn_threshold(self) -> float:
        """Context-usage fraction that triggers the compact warning."""
        return float(self._tokens["states"]["context_warn"]["threshold"])


def get_theme(mode: ThemeMode = "ink", *, no_color: bool | None = None) -> SakeTheme:
    """Create a theme for ``mode`` (defaults to ink)."""
    return SakeTheme(mode, no_color=no_color)


def theme_for_app(app: Any) -> SakeTheme:
    """Infer a theme from a Textual app's current theme settings."""
    dark = getattr(app, "current_theme", None)
    is_dark: bool | None = getattr(dark, "dark", None) if dark is not None else None
    name = str(getattr(app, "theme", "") or "")
    exact: dict[str, ThemeMode] = {
        SAKE_INK_THEME: "ink",
        SAKE_PAPER_THEME: "paper",
        SAKE_DARK_THEME: "dark",
        SAKE_LIGHT_THEME: "light",
    }
    if name in exact:
        return SakeTheme(exact[name])
    if is_dark is False or "light" in name or "day" in name or "paper" in name:
        mode: ThemeMode = "paper"
    else:
        mode = "ink"
    return SakeTheme(mode)


def build_textual_themes() -> tuple[Theme, ...]:
    """Build all four Textual themes from tokens."""
    tokens = load_tokens()
    built: list[Theme] = []
    modes: tuple[tuple[ThemeMode, str, bool], ...] = (
        ("ink", SAKE_INK_THEME, True),
        ("paper", SAKE_PAPER_THEME, False),
        ("dark", SAKE_DARK_THEME, True),
        ("light", SAKE_LIGHT_THEME, False),
    )
    for mode, name, dark in modes:
        colors: dict[str, str] = tokens["themes"][mode]
        built.append(
            Theme(
                name=name,
                primary=colors["blue"],
                secondary=colors["teal"],
                accent=colors["blue"],
                warning=colors["yellow"],
                error=colors["red"],
                success=colors["green"],
                foreground=colors["fg"],
                background=colors["bg"],
                surface=colors["surface"],
                panel=colors["bg_deep"],
                boost=colors["raised"],
                dark=dark,
                variables={
                    "text-muted": colors["muted"],
                    "border": colors["border"],
                    "border-blurred": colors["border"],
                    "footer-background": colors["bg_deep"],
                    "scrollbar": colors["scroll_thumb"],
                    "scrollbar-background": colors["surface"],
                    "block-cursor-background": colors["fg"],
                    "block-cursor-foreground": colors["on_accent"],
                    "border-strong": colors["border_strong"],
                    "text-secondary": colors["fg2"],
                    "link-color": colors["blue"],
                    "link-style": "underline",
                    "markdown-h1-color": colors["fg"],
                    "markdown-h1-background": "transparent",
                    "markdown-h1-text-style": "bold",
                    "markdown-h2-color": colors["fg"],
                    "markdown-h2-background": "transparent",
                    "markdown-h2-text-style": "bold",
                    "markdown-h3-color": colors["fg"],
                    "markdown-h3-background": "transparent",
                    "markdown-h3-text-style": "bold",
                    "markdown-h4-color": colors["fg2"],
                    "markdown-h4-text-style": "bold",
                    "markdown-h5-color": colors["fg2"],
                    "markdown-h5-text-style": "bold",
                    "markdown-h6-color": colors["muted"],
                    "markdown-h6-text-style": "bold",
                },
            )
        )
    return tuple(built)


__all__ = [
    "DEFAULT_THEME",
    "SAKE_DARK_THEME",
    "SAKE_INK_THEME",
    "SAKE_LIGHT_THEME",
    "SAKE_PAPER_THEME",
    "SakeTheme",
    "StateVisual",
    "ThemeMode",
    "build_textual_themes",
    "get_theme",
    "is_no_color",
    "load_tokens",
    "theme_for_app",
]
