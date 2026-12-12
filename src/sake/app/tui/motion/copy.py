"""Plain, factual wording for the TUI motion system.

Selection is deterministic (indexed by ``frame_index``, never random) so tests
can assert exact output. Returns plain strings; widgets apply Rich styling.
"""

from sake.app.tui.motion.types import MotionKind

GLYPH_CYCLE = ("✢", "✣", "✤", "✥")

_PRIMARY: dict[MotionKind, str] = {
    "idle": "Ready",
    "model_wait": "Thinking…",
    "model_stream": "Writing…",
    "tool_wait": "Running tools…",
    "bash": "Running shell command…",
    "read": "Reading files…",
    "write": "Writing files…",
    "edit": "Editing files…",
    "approval": "Waiting for approval…",
    "success": "Done",
    "error": "Failed",
    "cancelled": "Interrupted",
}

_PHRASE: dict[MotionKind, tuple[str, ...] | None] = {
    "idle": None,
    "model_wait": None,
    "model_stream": None,
    "tool_wait": None,
    "bash": None,
    "read": None,
    "write": None,
    "edit": None,
    "approval": None,
    "success": ("Done",),
    "error": ("Failed",),
    "cancelled": ("Interrupted",),
}


class SakeMotionCopy:
    """Deterministic, self-explanatory status copy."""

    def phrase(self, kind: MotionKind, frame_index: int = 0) -> str:
        """Terminal status phrase for ``kind``; ``""`` when none applies."""
        options = _PHRASE.get(kind)
        if not options:
            return ""
        return options[frame_index % len(options)]

    def primary(self, kind: MotionKind, *, count: int | None = None) -> str:
        """Factual status line for ``kind``, pluralized when ``count > 1``."""
        if kind == "bash" and count is not None and count > 1:
            return f"Running {count} shell commands…"
        return _PRIMARY.get(kind, "")

    def glyph(self, frame_index: int = 0) -> str:
        """Animated spinner glyph rotated by frame index."""
        return GLYPH_CYCLE[frame_index % len(GLYPH_CYCLE)]


__all__ = ["GLYPH_CYCLE", "SakeMotionCopy"]
