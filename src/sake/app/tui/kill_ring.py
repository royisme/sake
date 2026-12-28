"""Readline-style word motion and the ring of recently deleted text."""

from __future__ import annotations

from collections.abc import Iterable

_MAX_KILLS = 20


def _is_cjk(char: str) -> bool:
    return (
        "\u3040" <= char <= "\u30ff"
        or "\u3400" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff"
        or "\U00020000" <= char <= "\U0003ffff"
    )


def _is_word(char: str) -> bool:
    return char.isalnum() and not _is_cjk(char)


def word_start(text: str, index: int) -> int:
    """Return where the word before ``index`` starts.

    A word is a run of letters and digits. Chinese characters and kana have no
    spaces between words, so each one counts as a word.
    """
    while index > 0 and not text[index - 1].isalnum():
        index -= 1
    if index > 0 and _is_cjk(text[index - 1]):
        return index - 1
    while index > 0 and _is_word(text[index - 1]):
        index -= 1
    return index


def word_end(text: str, index: int) -> int:
    """Return where the word at or after ``index`` ends."""
    size = len(text)
    while index < size and not text[index].isalnum():
        index += 1
    if index < size and _is_cjk(text[index]):
        return index + 1
    while index < size and _is_word(text[index]):
        index += 1
    return index


def blank_start(text: str, index: int) -> int:
    """Return where the whitespace-delimited chunk before ``index`` starts."""
    while index > 0 and text[index - 1].isspace():
        index -= 1
    while index > 0 and not text[index - 1].isspace():
        index -= 1
    return index


def line_start(text: str, index: int) -> int:
    """Return the start of the line, or the line break when already there."""
    start = text.rfind("\n", 0, index) + 1
    return start if start < index else max(0, index - 1)


def line_end(text: str, index: int) -> int:
    """Return the end of the line, or past the line break when already there."""
    end = text.find("\n", index)
    end = len(text) if end < 0 else end
    return end if end > index else min(len(text), index + 1)


def cover_spans(
    start: int, end: int, spans: Iterable[tuple[int, int]]
) -> tuple[int, int]:
    """Widen a range so that it never cuts through one of ``spans``."""
    for left, right in spans:
        if left < end and start < right:
            start, end = min(start, left), max(end, right)
    return start, end


class KillRing:
    """Deleted text, newest last; deletions in a row join into one entry."""

    def __init__(self) -> None:
        self._kills: list[str] = []
        self._offset = 0

    def add(self, text: str, *, before: bool, joined: bool) -> None:
        """Store ``text``; ``before`` says it stood left of the cursor."""
        if joined and self._kills:
            last = self._kills.pop()
            text = text + last if before else last + text
        self._kills = [*self._kills, text][-_MAX_KILLS:]
        self._offset = 0

    def latest(self) -> str | None:
        """Return the newest deleted text."""
        self._offset = 0
        return self._kills[-1] if self._kills else None

    def older(self) -> str | None:
        """Return the entry before the last one returned, wrapping around."""
        if not self._kills:
            return None
        self._offset = (self._offset + 1) % len(self._kills)
        return self._kills[-1 - self._offset]


__all__ = [
    "KillRing",
    "blank_start",
    "cover_spans",
    "line_end",
    "line_start",
    "word_end",
    "word_start",
]
