"""Immutable shinobi frame specs loaded from the bundled ``shinobi.json``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from rich.cells import cell_len

from sake.app.tui.motion.types import ShinobiState

SHINOBI_STATE_NAMES: tuple[ShinobiState, ...] = (
    "think",
    "generate",
    "run",
    "read",
    "batch",
    "terminal",
    "wait",
    "save",
    "cmdDone",
    "success",
    "fail",
    "rollback",
)

COLOR_ROLE_MAP: dict[str, str] = {
    "ink": "fg",
    "muted": "muted",
    "chakra": "teal",
    "ok": "green",
    "bad": "red",
    "seal": "yellow",
}

_MIN_INTERVAL_S = 0.08


@dataclass(frozen=True)
class ShinobiStateSpec:
    """One shinobi state: frames, tempo, loop mode, and theme color role."""

    name: ShinobiState
    color_role: str
    interval_s: float
    loop: bool
    unicode_frames: tuple[str, ...]
    ascii_frames: tuple[str, ...]
    final_unicode: str | None = None
    final_ascii: str | None = None

    def frames_for(self, tier: str) -> tuple[str, ...]:
        return self.ascii_frames if tier == "ascii" else self.unicode_frames

    def final_for(self, tier: str) -> str | None:
        return self.final_ascii if tier == "ascii" else self.final_unicode


def pad_glyph_slot(glyph: str) -> str:
    """Pad ``glyph`` to a fixed 2-cell slot so the following text never shifts."""
    width = cell_len(glyph)
    if width >= 2:
        return glyph
    if width == 1:
        return glyph + " "
    return "  "


@lru_cache(maxsize=1)
def load_shinobi_states() -> dict[ShinobiState, ShinobiStateSpec]:
    """Load all 12 shinobi states from the bundled JSON (cached)."""
    path = Path(__file__).with_name("shinobi.json")
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    states: dict[str, Any] = raw["states"]
    loaded: dict[ShinobiState, ShinobiStateSpec] = {}
    for name in SHINOBI_STATE_NAMES:
        entry = states[name]
        tui = entry["tui"]
        frames = tui["frames"]
        final = tui.get("final") or {}
        interval_s = max(float(tui["intervalMs"]) / 1000.0, _MIN_INTERVAL_S)
        loaded[name] = ShinobiStateSpec(
            name=name,
            color_role=COLOR_ROLE_MAP.get(str(entry["color"]), "fg"),
            interval_s=interval_s,
            loop=bool(tui["loop"]),
            unicode_frames=tuple(str(f) for f in frames["unicode"]),
            ascii_frames=tuple(str(f) for f in frames["ascii"]),
            final_unicode=str(final["unicode"]) if final.get("unicode") else None,
            final_ascii=str(final["ascii"]) if final.get("ascii") else None,
        )
    return loaded


def shinobi_states() -> dict[ShinobiState, ShinobiStateSpec]:
    """Return the cached shinobi state specs."""
    return load_shinobi_states()


def get_shinobi_state(name: ShinobiState) -> ShinobiStateSpec:
    """Return the spec for ``name``."""
    return load_shinobi_states()[name]


__all__ = [
    "COLOR_ROLE_MAP",
    "SHINOBI_STATE_NAMES",
    "ShinobiStateSpec",
    "get_shinobi_state",
    "load_shinobi_states",
    "pad_glyph_slot",
    "shinobi_states",
]
