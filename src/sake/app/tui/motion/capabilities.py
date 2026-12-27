"""Glyph-tier and motion capability detection for the shinobi action line."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any, Literal

from sake.app.motion.env import motion_disabled

GlyphTier = Literal["unicode", "ascii"]

_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})


def _is_utf8_encoding(value: str | None) -> bool:
    return value is None or "utf" in value.lower().replace("-", "").replace("_", "")


def resolve_glyph_tier(
    env: Mapping[str, str] | None = None,
    encoding: str | None = None,
) -> GlyphTier:
    """Resolve ``unicode``/``ascii`` glyphs from env overrides and terminal traits."""
    source = os.environ if env is None else env
    explicit = source.get("SHINOBI_GLYPHS", "").strip().lower()
    if explicit == "ascii":
        return "ascii"
    if explicit in ("unicode", "nerd"):
        return "unicode"
    if source.get("TERM", "").strip().lower() in ("linux", "dumb"):
        return "ascii"
    effective = (
        encoding if encoding is not None else getattr(sys.stdout, "encoding", None)
    )
    if effective is not None and not _is_utf8_encoding(effective):
        return "ascii"
    for key in ("LC_ALL", "LC_CTYPE", "LANG"):
        value = source.get(key, "")
        if value:
            return "unicode" if _is_utf8_encoding(value) else "ascii"
    return "unicode"


def is_motion_disabled(
    app: Any = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Whether shinobi animation must stay static (env opt-out or app setting)."""
    source = os.environ if env is None else env
    if env is None:
        if motion_disabled():
            return True
    else:
        raw = source.get("SAKE_NO_MOTION", "").strip().lower()
        if raw in ("1", "true", "yes"):
            return True
        if source.get("TERM", "").strip().lower() == "dumb":
            return True
    if source.get("SHINOBI_MOTION", "").strip().lower() in _DISABLED_VALUES:
        return True
    for candidate in (app, getattr(app, "app", None)):
        if candidate is None:
            continue
        try:
            if getattr(candidate, "animation_level", None) == "none":
                return True
        except (AttributeError, TypeError, ValueError):
            continue
    return False


__all__ = ["GlyphTier", "is_motion_disabled", "resolve_glyph_tier"]
