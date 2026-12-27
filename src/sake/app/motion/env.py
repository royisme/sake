"""Environment switches shared by the TUI and inline frontends."""

from __future__ import annotations

import os

__all__ = ["motion_disabled"]


def motion_disabled() -> bool:
    """Whether motion and stream pacing are disabled by environment.

    True when ``SAKE_NO_MOTION`` is ``1``/``true``/``yes`` or ``TERM=dumb``.
    Both frontends check this per event so an explicit user/CI opt-out takes
    effect without restarting.
    """
    raw = os.environ.get("SAKE_NO_MOTION", "").strip().lower()
    term = os.environ.get("TERM", "").strip().lower()
    return raw in ("1", "true", "yes") or term == "dumb"
