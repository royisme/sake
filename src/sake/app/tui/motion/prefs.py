"""Reduced-motion preference shared by every animated widget."""

import os


def motion_disabled() -> bool:
    """Return True when ``SAKE_NO_MOTION`` is set or the terminal is dumb."""
    raw = os.environ.get("SAKE_NO_MOTION", "").strip().lower()
    term = os.environ.get("TERM", "").strip().lower()
    return raw in ("1", "true", "yes") or term == "dumb"


__all__ = ["motion_disabled"]
