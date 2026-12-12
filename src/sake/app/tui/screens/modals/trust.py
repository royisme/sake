"""Workspace trust gate: ask once per directory, then remember the decision."""

from collections.abc import Awaitable, Callable
from pathlib import Path

from sake import config


async def resolve_trust(
    workspace: Path,
    ask: Callable[[Path], Awaitable[bool]],
) -> tuple[bool, bool]:
    """Return ``(trusted, first_visit)`` for ``workspace``.

    Reuses a saved decision when the directory has been seen; otherwise asks via
    ``ask`` and persists the answer. ``first_visit`` is True only when we had to
    ask — the TUI uses it to decide whether to play the full welcome animation.
    """
    decision = config.trust_decision(workspace)
    if decision is not None:
        return decision, False
    trusted = await ask(workspace)
    config.record_trust(workspace, trusted=trusted)
    return trusted, True


__all__ = ["resolve_trust"]
