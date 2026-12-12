"""Token-driven dark/light theme for the TUI."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from textual.theme import Theme

ThemeMode = Literal["dark", "light"]

SAKE_DARK_THEME: str = "sake-dark"
SAKE_LIGHT_THEME: str = "sake-light"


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
        self, mode: ThemeMode = "dark", *, no_color: bool | None = None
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


def get_theme(mode: ThemeMode = "dark", *, no_color: bool | None = None) -> SakeTheme:
    """Create a theme for ``mode`` (defaults to dark)."""
    return SakeTheme(mode, no_color=no_color)


def theme_for_app(app: Any) -> SakeTheme:
    """Infer a theme from a Textual app's current theme settings."""
    dark = getattr(app, "current_theme", None)
    is_dark: bool | None = getattr(dark, "dark", None) if dark is not None else None
    name = str(getattr(app, "theme", "") or "")
    if is_dark is False or (is_dark is None and ("light" in name or "day" in name)):
        mode: ThemeMode = "light"
    else:
        mode = "dark"
    return SakeTheme(mode)


def build_textual_themes() -> tuple[Theme, Theme]:
    """Build the ``(sake-dark, sake-light)`` Textual themes from tokens."""
    tokens = load_tokens()
    built: list[Theme] = []
    for mode, name in (("dark", SAKE_DARK_THEME), ("light", SAKE_LIGHT_THEME)):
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
                dark=(mode == "dark"),
                variables={
                    "text-muted": colors["muted"],
                    "border": colors["border"],
                    "border-blurred": colors["border"],
                    "footer-background": colors["bg_deep"],
                    "scrollbar": colors["scroll_thumb"],
                    "scrollbar-background": colors["surface"],
                    "block-cursor-background": colors["fg"],
                    "block-cursor-foreground": colors["on_accent"],
                },
            )
        )
    return built[0], built[1]


__all__ = [
    "SAKE_DARK_THEME",
    "SAKE_LIGHT_THEME",
    "SakeTheme",
    "StateVisual",
    "ThemeMode",
    "build_textual_themes",
    "get_theme",
    "is_no_color",
    "load_tokens",
    "theme_for_app",
]
