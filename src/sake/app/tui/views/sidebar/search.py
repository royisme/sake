"""In-page preview search helpers."""

from __future__ import annotations

from rich.text import Text


def find_matches(text: str, query: str) -> list[int]:
    if not query:
        return []
    haystack = text.lower()
    needle = query.lower()
    matches: list[int] = []
    start = 0
    while True:
        found = haystack.find(needle, start)
        if found < 0:
            return matches
        matches.append(found)
        start = found + max(1, len(needle))


def line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, min(offset, len(text))))


def highlighted_text(text: str, query: str, *, active: int) -> Text:
    result = Text(text)
    matches = find_matches(text, query)
    for index in range(len(matches) - 1, -1, -1):
        start = matches[index]
        result.stylize(
            "reverse bold"
            if index == active % max(1, len(matches))
            else "bold underline",
            start,
            start + len(query),
        )
    return result


__all__ = ["find_matches", "highlighted_text", "line_of_offset"]
