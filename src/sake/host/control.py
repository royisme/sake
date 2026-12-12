"""Per-session control intent: did the user cancel, or pause?

``AgentHost.cancel()`` and ``AgentHost.pause()`` both cancel the in-flight turn
task, and the loop reports either as ``LoopStatus.CANCELLED``. The goal-cycle
runner therefore cannot tell a user pause from a user cancel from the loop result
alone — the host records the intent here *before* cancelling and the cycle
runner polls it.

Kept out of ``host/runtime.py`` so the registry module stays within its line
budget; this is pure state, no scheduling, no tape writes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class ControlIntent:
    """Which sessions have a pending cancel / pause intent.

    Intents are cleared when a new PROCESS turn starts for the session and when
    the session is swept, so a pause can never leak into a later run.
    """

    _cancel: set[str] = field(default_factory=set)
    _pause: set[str] = field(default_factory=set)

    def mark_cancel(self, session_id: str) -> None:
        """Record that the user cancelled this session's run."""
        self._cancel.add(session_id)

    def mark_pause(self, session_id: str) -> None:
        """Record that the user paused this session's run."""
        self._pause.add(session_id)

    def cancel_requested(self, session_id: str) -> bool:
        """Whether a cancel landed for this session."""
        return session_id in self._cancel

    def pause_requested(self, session_id: str) -> bool:
        """Whether a pause landed for this session."""
        return session_id in self._pause

    def clear(self, session_id: str) -> None:
        """Drop both intents for a session (new turn, or eviction)."""
        self._cancel.discard(session_id)
        self._pause.discard(session_id)

    def is_tracked(self, session_id: str) -> bool:
        """Whether a cancel or pause intent is outstanding for this session."""
        return session_id in self._cancel or session_id in self._pause

    def watchers(
        self, session_id: str
    ) -> tuple[Callable[[], bool], Callable[[], bool]]:
        """Return live ``(cancel_requested, pause_requested)`` probes.

        The cycle runner polls these after every bounded run, so they must read
        the current state rather than snapshot it.
        """
        return (
            lambda: self.cancel_requested(session_id),
            lambda: self.pause_requested(session_id),
        )


__all__ = ["ControlIntent"]
