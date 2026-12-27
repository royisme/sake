"""Thread-safe reveal buffer plumbing for the inline renderer."""

from __future__ import annotations

import threading
import time

from sake.app.motion.reveal import RevealBuffer

__all__ = ["InlineReveal"]


class InlineReveal:
    """Own a ``RevealBuffer`` and append released text to a target list."""

    def __init__(self, target: list[str]) -> None:
        self._target = target
        self._lock = threading.Lock()
        self._buffer: RevealBuffer | None = None

    @property
    def active(self) -> bool:
        """Whether a buffer is currently receiving or withholding text."""
        with self._lock:
            return self._buffer is not None

    def feed(self, delta: str) -> None:
        with self._lock:
            if self._buffer is None:
                self._buffer = RevealBuffer()
            self._buffer.feed(delta)

    def tick(self, now: float | None = None) -> None:
        with self._lock:
            if self._buffer is None:
                return
            emitted = self._buffer.tick(time.monotonic() if now is None else now)
            if emitted:
                self._target.append(emitted)

    def flush(self) -> None:
        with self._lock:
            buffer = self._buffer
            self._buffer = None
            if buffer is None:
                return
            remainder = buffer.flush()
            if remainder:
                self._target.append(remainder)

    def reset(self) -> None:
        with self._lock:
            self._buffer = None
