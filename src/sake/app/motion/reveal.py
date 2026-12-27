"""Reveal buffer: pace streamed text out at a steady, backlog-adaptive rate.

Pure logic — no Textual, no asyncio, no clock reads. The caller injects
timestamps into :meth:`RevealBuffer.tick`/:meth:`RevealBuffer.start` and owns
feeding/flushing, so segmentation and pacing are deterministically testable.

Units are revealed whole: the trailing incomplete unit (a word still being
typed by the producer) stays in ``pending`` until a boundary arrives or
:meth:`RevealBuffer.flush` releases it. The pending tail is capped
(``RevealConfig.max_pending_graphemes``): older graphemes are promoted to a
ready unit so a long unbroken token (base64, hash, data URI) still streams
live, and ``feed`` cost stays linear instead of re-segmenting an
ever-growing tail on every chunk.

Conservation invariant: the concatenation of every ``tick`` return plus
``flush`` always equals the concatenation of every ``feed`` input, in order
(``push_front`` is the caller's rollback for a chunk it failed to write).
"""

from __future__ import annotations

import unicodedata
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

__all__ = ["MAX_PENDING_CODEPOINTS", "RevealBuffer", "RevealConfig"]

MAX_PENDING_CODEPOINTS = 512


_CLOSE_PUNCT = frozenset(",.;:!?，。；：！？、…")  # noqa: RUF001 - CJK closing punctuation
_CJK_NAME_MARKERS = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL")


@dataclass(frozen=True)
class RevealConfig:
    """Pacing knobs for :class:`RevealBuffer`."""

    base_cps: float = 110.0
    target_lag_s: float = 0.4
    max_cps: float = 20000.0
    max_pending_graphemes: int = 48


@lru_cache(maxsize=4096)
def _is_cjk(char: str) -> bool:
    name = unicodedata.name(char, "")
    return any(marker in name for marker in _CJK_NAME_MARKERS)


def _graphemes(text: str) -> list[str]:
    clusters: list[str] = []
    current = ""
    join_next = False
    ri_run = 0
    for char in text:
        if not current:
            current = char
            join_next = char == "\u200d"
            ri_run = 1 if _is_regional_indicator(char) else 0
            continue
        if (
            join_next
            or (char == "\n" and current.endswith("\r"))
            or _extends_cluster(char, ri_run)
        ):
            current += char
            join_next = char == "\u200d"
            if _is_regional_indicator(char):
                ri_run += 1
            continue
        clusters.append(current)
        current = char
        join_next = char == "\u200d"
        ri_run = 1 if _is_regional_indicator(char) else 0
    if current:
        clusters.append(current)
    return clusters


def _is_regional_indicator(char: str) -> bool:
    return "\U0001f1e6" <= char <= "\U0001f1ff"


def _extends_cluster(char: str, ri_run: int) -> bool:
    code = ord(char)
    if code == 0x200D:
        return True
    if unicodedata.combining(char) or unicodedata.category(char) in ("Mn", "Me", "Mc"):
        return True
    if 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF:
        return True
    if 0x1F3FB <= code <= 0x1F3FF:
        return True
    if 0xE0020 <= code <= 0xE007F:
        return True
    if _is_regional_indicator(char):
        return ri_run % 2 == 1
    return False


def _closes_unit(cluster: str) -> bool:
    return unicodedata.category(cluster[0]) in ("Pe", "Pf") or cluster in _CLOSE_PUNCT


class RevealBuffer:
    """Queue fed units and release them at a smoothed character rate."""

    def __init__(self, config: RevealConfig | None = None) -> None:
        self._config = config or RevealConfig()
        self._ready: deque[tuple[str, int]] = deque()
        self._ready_chars = 0
        self._pending = ""
        self._pending_count = 0
        self._speed = self._config.base_cps
        self._credit = 0.0
        self._last_tick: float | None = None

    def feed(self, text: str) -> None:
        """Buffer producer text, promoting complete units to the ready queue."""
        if not text:
            return
        units, pending, pending_count = self._split_units(self._pending + text)
        keep = max(1, self._config.max_pending_graphemes)
        if pending_count > keep:
            # Promote in small slices so a long unbroken token reveals in
            # bounded chunks instead of one burst when its boundary lands.
            clusters = _graphemes(pending)
            head = clusters[: len(clusters) - keep]
            pending = "".join(clusters[len(clusters) - keep :])
            pending_count = keep
            for idx in range(0, len(head), 16):
                units.append("".join(head[idx : idx + 16]))
        if len(pending) > MAX_PENDING_CODEPOINTS:
            head = pending
            pending = ""
            pending_count = 0
            for idx in range(0, len(head), 16):
                units.append(head[idx : idx + 16])
        self._pending = pending
        self._pending_count = pending_count
        for unit in units:
            size = len(_graphemes(unit))
            self._ready.append((unit, size))
            self._ready_chars += size

    def start(self, now: float) -> None:
        """Prime the clock without emitting (safe pump re-arm point)."""
        if self._last_tick is None:
            self._last_tick = now

    def push_front(self, text: str) -> None:
        """Re-queue previously emitted text at the front (write rollback)."""
        if not text:
            return
        size = len(_graphemes(text))
        self._ready.appendleft((text, size))
        self._ready_chars += size

    def tick(self, now: float) -> str:
        """Release whole ready units affordable at the current smoothed speed."""
        dt = 0.0 if self._last_tick is None else max(0.0, now - self._last_tick)
        self._last_tick = now
        backlog = self.backlog_chars
        if backlog == 0:
            self._credit = 0.0
            self._speed = self._config.base_cps
            return ""
        if dt == 0.0:
            return ""
        config = self._config
        target = min(
            config.max_cps, max(config.base_cps, backlog / config.target_lag_s)
        )
        self._speed += (target - self._speed) * min(1.0, dt * 5.0)
        if self._ready:
            self._credit += self._speed * min(dt, 0.25)
        emitted: list[str] = []
        while self._ready and self._ready[0][1] <= self._credit:
            unit, size = self._ready.popleft()
            self._credit -= size
            self._ready_chars -= size
            emitted.append(unit)
        if self.backlog_chars == 0:
            self._credit = 0.0
        return "".join(emitted)

    def flush(self) -> str:
        """Return everything remaining (ready + pending tail) and reset."""
        parts = [unit for unit, _ in self._ready]
        if self._pending:
            parts.append(self._pending)
        self._ready.clear()
        self._ready_chars = 0
        self._pending = ""
        self._pending_count = 0
        self._credit = 0.0
        self._speed = self._config.base_cps
        self._last_tick = None
        return "".join(parts)

    @property
    def backlog_chars(self) -> int:
        """Grapheme count buffered but not yet released."""
        return self._ready_chars + self._pending_count

    @property
    def speed_cps(self) -> float:
        """Current smoothed release rate in graphemes per second."""
        return self._speed

    @staticmethod
    def _split_units(text: str) -> tuple[list[str], str, int]:
        units: list[str] = []
        current = ""
        current_clusters = 0
        for cluster in _graphemes(text):
            if cluster.isspace():
                current += cluster
                current_clusters += 1
                units.append(current)
                current = ""
                current_clusters = 0
            elif _is_cjk(cluster[0]):
                if current:
                    units.append(current)
                    current = ""
                    current_clusters = 0
                units.append(cluster)
            elif _closes_unit(cluster):
                current += cluster
                current_clusters += 1
                units.append(current)
                current = ""
                current_clusters = 0
            else:
                current += cluster
                current_clusters += 1
        return units, current, current_clusters
