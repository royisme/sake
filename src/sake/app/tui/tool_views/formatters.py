"""Pure formatting helpers for tool-call headers, durations, and output tails."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from rich.text import Text

if TYPE_CHECKING:
    from sake.app.tui.tool_views.view import ToolCallViewData

STATUS_STYLES: dict[str, tuple[str, str]] = {
    "success": ("✓", "green"),
    "error": ("✗", "red"),
    "pending": ("●", "yellow"),
}


def header_prefix(data: ToolCallViewData) -> Text:
    """Build the fold chevron and colored status glyph prefix."""
    chevron = "▾" if data.expanded else "▸"
    glyph, style = STATUS_STYLES.get(data.status, ("●", "dim"))
    prefix = Text()
    prefix.append(f"{chevron} ", style="dim")
    prefix.append(f"{glyph} ", style=style)
    return prefix


def format_duration(seconds: float) -> str:
    """Format a finished tool duration concisely (ms, s, or m/s)."""
    clamped = max(0.0, seconds)
    if clamped < 1.0:
        return f"{round(clamped * 1000)}ms"
    if clamped < 60.0:
        return f"{clamped:.1f}s"
    minutes, rem = divmod(int(clamped), 60)
    return f"{minutes}m{rem}s"


def pending_elapsed_s(data: ToolCallViewData) -> int | None:
    """Whole elapsed seconds for a pending tool call, or ``None`` if untracked."""
    if data.duration_s is not None:
        return max(0, int(data.duration_s))
    if data.started_at is not None:
        return max(0, int(time.monotonic() - data.started_at))
    return None


def extract_duration_s(
    metadata: dict[str, Any],
    started_at: float | None,
) -> float | None:
    """Resolve duration seconds from ``metadata['duration_ms']`` or ``started_at``."""
    raw_ms = metadata.get("duration_ms")
    if isinstance(raw_ms, int | float) and not isinstance(raw_ms, bool):
        return max(0.0, float(raw_ms) / 1000.0)
    if started_at is not None:
        return max(0.0, time.monotonic() - started_at)
    return None


def tail_non_empty_lines(text: str, limit: int) -> list[str]:
    """Return the last ``limit`` non-empty lines from ``text``."""
    if limit <= 0 or not text:
        return []
    non_empty = [line.rstrip() for line in text.splitlines() if line.strip()]
    return non_empty[-limit:]


__all__ = [
    "STATUS_STYLES",
    "extract_duration_s",
    "format_duration",
    "header_prefix",
    "pending_elapsed_s",
    "tail_non_empty_lines",
]
