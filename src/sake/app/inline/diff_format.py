"""Rich Text diff formatting for the primary-buffer inline renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rich.text import Text

INLINE_PREVIEW_LINES = 12
INLINE_EXPANDED_LINES = 120
NARROW_WIDTH = 60


def detail_arguments(
    tool_name: str, arguments: Mapping[str, Any] | None
) -> Mapping[str, Any] | None:
    """Arguments safe to print; the redacted diff stands in for a file payload."""
    if arguments and tool_name in ("write", "edit"):
        return {"path": arguments.get("path")}
    return arguments


def _line_number_width(hunks: Sequence[Mapping[str, Any]]) -> int:
    highest = 1
    for hunk in hunks:
        old_end = int(hunk.get("old_start", 0) or 0) + int(
            hunk.get("old_count", 0) or 0
        )
        new_end = int(hunk.get("new_start", 0) or 0) + int(
            hunk.get("new_count", 0) or 0
        )
        highest = max(highest, old_end, new_end)
    return max(2, len(str(highest)))


def _hunk_header(hunk: Mapping[str, Any]) -> str:
    old_start = int(hunk.get("old_start", 0) or 0)
    old_count = int(hunk.get("old_count", 0) or 0)
    new_start = int(hunk.get("new_start", 0) or 0)
    new_count = int(hunk.get("new_count", 0) or 0)
    return f"@@ -{old_start},{old_count} +{new_start},{new_count} @@"


def _format_diff_line(
    marker: str,
    text: str,
    *,
    wide: bool,
    old_no: int,
    new_no: int,
    num_w: int,
) -> tuple[Text, int, int]:
    if marker == "-":
        style = "red"
        nums = f"{old_no:>{num_w}} {'':>{num_w}}"
        next_old, next_new = old_no + 1, new_no
    elif marker == "+":
        style = "green"
        nums = f"{'':>{num_w}} {new_no:>{num_w}}"
        next_old, next_new = old_no, new_no + 1
    else:
        style = "dim"
        nums = f"{old_no:>{num_w}} {new_no:>{num_w}}"
        next_old, next_new = old_no + 1, new_no + 1

    if wide:
        out = Text("  ")
        out.append(f"{nums} ", style="dim")
        out.append(f"{marker} {text}", style=style)
    else:
        out = Text(f" {marker} {text}", style=style)
    return out, next_old, next_new


def render_diff_lines(
    diff: object,
    *,
    width: int,
    max_lines: int = INLINE_PREVIEW_LINES,
) -> list[Text]:
    """Render structured ``metadata["diff"]`` into colored Rich ``Text`` lines."""
    if not isinstance(diff, Mapping):
        return []
    raw_hunks = diff.get("hunks")
    if not isinstance(raw_hunks, list) or not raw_hunks:
        return []

    hunks = [h for h in raw_hunks if isinstance(h, Mapping)]
    if not hunks:
        return []

    wide = width > NARROW_WIDTH
    num_w = _line_number_width(hunks) if wide else 0
    total_hunk_lines = sum(
        len(h["lines"]) for h in hunks if isinstance(h.get("lines"), list)
    )
    rendered: list[Text] = []
    shown = 0
    multi_hunk = len(hunks) > 1

    for hunk in hunks:
        if shown >= max_lines:
            break
        raw_lines = hunk.get("lines")
        if not isinstance(raw_lines, list) or not raw_lines:
            continue
        if multi_hunk:
            prefix = "  " if wide else " "
            rendered.append(Text(f"{prefix}{_hunk_header(hunk)}", style="cyan dim"))
        old_no = int(hunk.get("old_start", 1) or 0)
        new_no = int(hunk.get("new_start", 1) or 0)
        for item in raw_lines:
            if shown >= max_lines:
                break
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            marker = str(item[0])
            text = str(item[1])
            line, old_no, new_no = _format_diff_line(
                marker,
                text,
                wide=wide,
                old_no=old_no,
                new_no=new_no,
                num_w=num_w,
            )
            rendered.append(line)
            shown += 1

    omitted = int(diff.get("omitted_lines", 0) or 0)
    remaining = (total_hunk_lines - shown) + omitted
    if remaining > 0:
        hint = (
            "/expand for more"
            if shown < total_hunk_lines and max_lines < INLINE_EXPANDED_LINES
            else "truncated"
        )
        prefix = "  " if wide else " "
        rendered.append(
            Text(f"{prefix}… +{remaining} more lines ({hint})", style="dim")
        )
    return rendered
