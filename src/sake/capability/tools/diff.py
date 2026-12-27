"""Structured, redacted, size-bounded diff construction for file write/edit tools."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from sake.redact import REDACTED, redact_text

MAX_DIFF_LINES = 200
MAX_DIFF_BYTES = 16 * 1024
MAX_DIFF_LINE_CHARS = 400

_KEY_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
_KEY_END = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
# Quoting, concatenation and wrapping around one body row in source or config text.
_KEY_NOISE = re.compile(r"""\\[nr]|\b[bBrRuUfF]{1,2}(?=["'])|[\s"'+,();]""")
_KEY_BODY = re.compile(r"[A-Za-z0-9/]*={0,2}")


def _is_key_body(line: str) -> bool:
    core = _KEY_NOISE.sub("", line)
    return (
        core.startswith(("Proc-Type:", "DEK-Info:"))
        or _KEY_BODY.fullmatch(core) is not None
    )


def _key_lines(lines: list[str]) -> list[bool]:
    """Flag every line that belongs to a private key.

    A key without its END marker (truncated or half-written) extends for as long
    as the following lines still look like key material.
    """
    closed = [False] * len(lines)
    ends_ahead = False
    for index in range(len(lines) - 1, -1, -1):
        ends_ahead = ends_ahead or bool(_KEY_END.search(lines[index]))
        closed[index] = ends_ahead
        if _KEY_BEGIN.search(lines[index]):
            ends_ahead = False

    flags = [False] * len(lines)
    inside = False
    for index, line in enumerate(lines):
        if _KEY_BEGIN.search(line):
            inside = True
        elif inside and not closed[index]:
            inside = _is_key_body(line)
        flags[index] = inside
        if _KEY_END.search(line):
            inside = False
    return flags


def _display(line: str, secret: bool) -> str:
    shown = REDACTED if secret else redact_text(line)
    if len(shown) <= MAX_DIFF_LINE_CHARS:
        return shown
    return shown[: MAX_DIFF_LINE_CHARS - 1] + "…"


def _hunk_start(index: int, count: int) -> int:
    return index if count == 0 else index + 1


def _raw_hunks(
    before: str,
    after: str,
    *,
    context: int,
) -> list[dict[str, Any]]:
    before_lines, after_lines = before.splitlines(), after.splitlines()
    before_keys, after_keys = _key_lines(before_lines), _key_lines(after_lines)
    matcher = SequenceMatcher(None, before_lines, after_lines, autojunk=False)

    def removed(i1: int, i2: int) -> list[list[str]]:
        return [["-", _display(before_lines[i], before_keys[i])] for i in range(i1, i2)]

    def added(j1: int, j2: int) -> list[list[str]]:
        return [["+", _display(after_lines[j], after_keys[j])] for j in range(j1, j2)]

    hunks: list[dict[str, Any]] = []
    for group in matcher.get_grouped_opcodes(context):
        first, last = group[0], group[-1]
        old_count = last[2] - first[1]
        new_count = last[4] - first[3]
        lines: list[list[str]] = []
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                lines.extend(
                    [" ", _display(before_lines[i], before_keys[i] or after_keys[j])]
                    for i, j in zip(range(i1, i2), range(j1, j2), strict=True)
                )
            else:
                lines.extend(removed(i1, i2) + added(j1, j2))
        hunks.append(
            {
                "old_start": _hunk_start(first[1], old_count),
                "old_count": old_count,
                "new_start": _hunk_start(first[3], new_count),
                "new_count": new_count,
                "lines": lines,
            }
        )
    return hunks


def build_file_diff(
    path: str,
    *,
    before: str | None,
    after: str,
    context: int = 3,
    max_lines: int = MAX_DIFF_LINES,
    max_bytes: int = MAX_DIFF_BYTES,
) -> dict[str, Any]:
    """Build a bounded, redacted structured diff dict without touching disk files."""
    is_new_file = before is None
    raw_hunks = _raw_hunks(before or "", after, context=context)
    added = sum(1 for h in raw_hunks for marker, _ in h["lines"] if marker == "+")
    removed = sum(1 for h in raw_hunks for marker, _ in h["lines"] if marker == "-")
    total_lines = sum(len(h["lines"]) for h in raw_hunks)

    kept_hunks: list[dict[str, Any]] = []
    kept_lines = 0
    kept_bytes = 0
    stopped = False

    for hunk in raw_hunks:
        if stopped:
            break
        kept: list[list[str]] = []
        for marker, text in hunk["lines"]:
            line_bytes = len(f"{marker}{text}\n".encode(errors="replace"))
            if kept_lines >= max_lines or kept_bytes + line_bytes > max_bytes:
                stopped = True
                break
            kept.append([marker, text])
            kept_lines += 1
            kept_bytes += line_bytes
        if kept:
            kept_hunks.append(
                {
                    "old_start": hunk["old_start"],
                    "old_count": sum(1 for m, _ in kept if m in (" ", "-")),
                    "new_start": hunk["new_start"],
                    "new_count": sum(1 for m, _ in kept if m in (" ", "+")),
                    "lines": kept,
                }
            )

    omitted_lines = total_lines - kept_lines
    return {
        "path": path,
        "is_new_file": is_new_file,
        "added": added,
        "removed": removed,
        "truncated": omitted_lines > 0,
        "omitted_lines": omitted_lines,
        "hunks": kept_hunks,
    }
