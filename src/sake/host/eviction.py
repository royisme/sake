"""Idle-session eviction selection (C-R Slice 4).

Extracted as a pure function so the host can sweep without growing
``runtime.py`` past its module line budget. The host owns the state; this
module only computes *which* sids to evict. The host then drops them from its
own registries.

Layering: stdlib only. No host/server/app imports — stays neutral and testable
in isolation.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime


def select_idle_evictions(
    sids: list[str],
    last_activity: dict[str, datetime],
    *,
    now: datetime,
    idle_threshold_seconds: float,
    is_active: Callable[[str], bool],
) -> list[str]:
    """Return sids that should be evicted from the in-memory registry.

    A sid is evicted when BOTH hold:
      - it has been idle longer than ``idle_threshold_seconds``; and
      - it has NO active task (a running turn is never dropped mid-flight).

    A sid with no recorded last-activity is treated as never-idle (it was just
    loaded) and is never evicted this cycle.

    Args:
        sids: the currently-loaded session ids (snapshot of the registry).
        last_activity: ``sid -> last-activity`` (separate from snapshot's
            ``updated_at``, which only advances on state transitions).
        now: the current time (from the host's injectable clock).
        idle_threshold_seconds: how long idle before eviction.
        is_active: predicate — True when the sid has a non-done task.

    Returns:
        The sids to evict (lazy: the host calls this on each submit).
    """
    if idle_threshold_seconds <= 0:
        return []
    evict: list[str] = []
    for sid in sids:
        last = last_activity.get(sid)
        if last is None:
            continue  # just loaded — never idle
        if is_active(sid):
            continue  # a running turn is never evicted
        idle_for = (now - last).total_seconds()
        if idle_for > idle_threshold_seconds:
            evict.append(sid)
    return evict
