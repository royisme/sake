"""Collapse long pastes into ``[Pasted text #N +L lines]`` composer tokens."""

from __future__ import annotations

import re

PASTE_MIN_LINES = 4
PASTE_MIN_CHARS = 801

_TOKEN_RE = re.compile(r"\[Pasted text #(\d+)(?: \+\d+ lines)?\]")


class PasteStore:
    """Pasted bodies keyed by the number shown in their composer token."""

    def __init__(self) -> None:
        self._bodies: dict[int, str] = {}

    @staticmethod
    def should_collapse(text: str) -> bool:
        """Whether ``text`` is too long to show inside the composer."""
        return len(text.splitlines()) >= PASTE_MIN_LINES or len(text) >= PASTE_MIN_CHARS

    def add(self, text: str) -> str:
        """Store ``text`` and return the token that stands for it."""
        number = len(self._bodies) + 1
        self._bodies[number] = text
        extra = len(text.splitlines()) - 1
        suffix = f" +{extra} lines" if extra > 0 else ""
        return f"[Pasted text #{number}{suffix}]"

    def expand(self, text: str) -> str:
        """Replace every known token in ``text`` with its full body."""
        return _TOKEN_RE.sub(
            lambda match: self._bodies.get(int(match.group(1)), match.group(0)), text
        )

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Return the span of every known token in ``text``."""
        return [
            match.span()
            for match in _TOKEN_RE.finditer(text)
            if int(match.group(1)) in self._bodies
        ]

    def token_ending_at(self, line: str, column: int) -> tuple[int, int] | None:
        """Return the column span of the known token that ends at ``column``."""
        for match in _TOKEN_RE.finditer(line):
            if match.end() == column and int(match.group(1)) in self._bodies:
                return match.start(), match.end()
        return None

    def token_for(self, line: str, body: str) -> tuple[int, int] | None:
        """Return the column span of the token in ``line`` standing for ``body``."""
        for match in _TOKEN_RE.finditer(line):
            if self._bodies.get(int(match.group(1))) == body:
                return match.start(), match.end()
        return None


__all__ = ["PASTE_MIN_CHARS", "PASTE_MIN_LINES", "PasteStore"]
