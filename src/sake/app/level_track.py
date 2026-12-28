"""Text layout of a one-line level slider, shared by the TUI and inline UI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

LOW_END, HIGH_END = "Faster", "Smarter"


@dataclass(frozen=True)
class LevelTrack:
    """The three rows of a slider; ``labels`` holds one padded cell per level."""

    ends: str
    rail: tuple[str, str, str]
    labels: tuple[str, ...]


def layout_track(labels: Sequence[str], index: int, width: int) -> LevelTrack:
    """Lay out ``labels`` left to right with the marker over ``index``."""
    count = max(1, len(labels))
    longest = max((len(label) for label in labels), default=0)
    cell = max(longest + 1, min(longest + 6, width // count))
    total = cell * len(labels)
    marker = cell * index + (cell - 1) // 2
    return LevelTrack(
        ends=LOW_END + HIGH_END.rjust(total - len(LOW_END)),
        rail=("─" * marker, "▲", "─" * (total - marker - 1)),
        labels=tuple(_center(label, cell) for label in labels),
    )


def _center(label: str, cell: int) -> str:
    left = (cell - 1) // 2 - (len(label) - 1) // 2
    return " " * left + label + " " * (cell - left - len(label))


__all__ = ["HIGH_END", "LOW_END", "LevelTrack", "layout_track"]
