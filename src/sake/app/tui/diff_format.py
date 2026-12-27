"""Responsive Rich Text formatting for structured edit/write diffs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rich.cells import cell_len
from rich.text import Text

DEFAULT_DIFF_PREVIEW_LINES = 12
FULL_DIFF_LINES = 120
_MAX_SOURCE_LINE_CHARS = 400
_WIDE_DIFF_COLS = 80


def _int_value(raw: object, default: int = 0) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return default


def format_diff_stats(diff: Mapping[str, Any] | None) -> str:
    """Return compact change counts such as ``+12 -3`` or ``+12``."""
    if not isinstance(diff, Mapping):
        return ""
    added = max(0, _int_value(diff.get("added")))
    removed = max(0, _int_value(diff.get("removed")))
    is_new = bool(diff.get("is_new_file", False))
    parts: list[str] = []
    if added > 0:
        parts.append(f"+{added}")
    if removed > 0 and not is_new:
        parts.append(f"-{removed}")
    return " ".join(parts)


def format_diff_stats_text(
    diff: Mapping[str, Any] | None, theme: Any = None
) -> Text | None:
    """Return styled ``+N -M`` Rich Text for a diff summary, or ``None``."""
    if not isinstance(diff, Mapping):
        return None
    added = max(0, _int_value(diff.get("added")))
    removed = max(0, _int_value(diff.get("removed")))
    is_new = bool(diff.get("is_new_file", False))
    if added <= 0 and (removed <= 0 or is_new):
        return None
    no_color = bool(getattr(theme, "no_color", False))
    out = Text()
    if added > 0:
        out.append(f"+{added}", style="" if no_color else "green")
    if removed > 0 and not is_new:
        if out.cell_len:
            out.append(" ")
        out.append(f"-{removed}", style="" if no_color else "red")
    return out


def _clip_line(raw: str) -> str:
    single = raw.rstrip("\r\n").replace("\r", " ").replace("\n", " ")
    if len(single) <= _MAX_SOURCE_LINE_CHARS:
        return single
    return single[: _MAX_SOURCE_LINE_CHARS - 1] + "…"


def _wrap_by_cells(text: str, budget: int) -> list[str]:
    if budget <= 0 or cell_len(text) <= budget:
        return [text]
    chunks: list[str] = []
    buf: list[str] = []
    used = 0
    for ch in text:
        w = cell_len(ch)
        if used + w > budget and buf:
            chunks.append("".join(buf))
            buf = [ch]
            used = w
        else:
            buf.append(ch)
            used += w
    if buf:
        chunks.append("".join(buf))
    return chunks or [""]


def _op_style(op: str, theme: Any) -> str:
    if bool(getattr(theme, "no_color", False)):
        return ""
    if op == "+":
        return "green"
    if op == "-":
        return "red"
    return "dim"


def _muted_style(theme: Any) -> str:
    if bool(getattr(theme, "no_color", False)):
        return ""
    return "dim"


def _hunk_entries(
    diff: Mapping[str, Any],
) -> tuple[list[tuple[str, int | None, str, str]], int]:
    """Flatten structured hunks into ``(kind, lineno, op, text)`` entries."""
    hunks = diff.get("hunks")
    if not isinstance(hunks, Sequence) or isinstance(hunks, (str, bytes)):
        return [], 0
    is_new = bool(diff.get("is_new_file", False))
    entries: list[tuple[str, int | None, str, str]] = []
    total_code_lines = 0
    for idx, hunk in enumerate(hunks):
        if not isinstance(hunk, Mapping):
            continue
        old_ln = max(1, _int_value(hunk.get("old_start"), 1))
        new_ln = max(1, _int_value(hunk.get("new_start"), 1))
        old_cnt = max(0, _int_value(hunk.get("old_count"), 0))
        new_cnt = max(0, _int_value(hunk.get("new_count"), 0))
        if idx > 0 and not is_new:
            header = f"@@ -{old_ln},{old_cnt} +{new_ln},{new_cnt} @@"
            entries.append(("hunk", None, "@", header))
        raw_lines = hunk.get("lines")
        if not isinstance(raw_lines, Sequence) or isinstance(raw_lines, (str, bytes)):
            continue
        for item in raw_lines:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            op = str(item[0])[:1]
            if op not in (" ", "+", "-"):
                op = " "
            content = _clip_line(str(item[1]))
            if op == "-":
                lineno = old_ln
                old_ln += 1
            elif op == "+":
                lineno = new_ln
                new_ln += 1
            else:
                lineno = new_ln
                old_ln += 1
                new_ln += 1
            entries.append(("line", lineno, op, content))
            total_code_lines += 1
    return entries, total_code_lines


def _max_lineno_width(entries: Sequence[tuple[str, int | None, str, str]]) -> int:
    highest = max((ln for _, ln, _, _ in entries if ln is not None), default=1)
    return min(5, max(4, len(str(highest))))


def _render_wide_entry(
    kind: str,
    lineno: int | None,
    op: str,
    content: str,
    *,
    num_width: int,
    muted: str,
    theme: Any,
) -> list[Text]:
    row = Text()
    if kind == "hunk":
        row.append("  " + (" " * num_width) + " │ ", style=muted)
        row.append(content, style=muted)
        return [row]
    num_str = str(lineno if lineno is not None else "").rjust(num_width)
    row.append(f"  {num_str} │ ", style=muted)
    style = _op_style(op, theme)
    row.append(f"{op} {content}", style=style)
    return [row]


def _render_narrow_entry(
    kind: str,
    op: str,
    content: str,
    *,
    width: int,
    muted: str,
    theme: Any,
) -> list[Text]:
    if kind == "hunk":
        row = Text()
        row.append("  │ ", style=muted)
        row.append(content, style=muted)
        return [row]
    effective = max(20, width - 2)
    budget = max(12, effective - 6)
    style = _op_style(op, theme)
    wrapped = _wrap_by_cells(content, budget)
    rows: list[Text] = []
    for idx, chunk in enumerate(wrapped):
        row = Text()
        row.append("  │ ", style=muted)
        if idx == 0:
            row.append(f"{op} ", style=style)
        else:
            row.append("  ", style=muted)
        row.append(chunk, style=style)
        rows.append(row)
    return rows


def format_diff_lines(
    diff: Mapping[str, Any] | None,
    *,
    width: int = 80,
    max_lines: int = DEFAULT_DIFF_PREVIEW_LINES,
    theme: Any = None,
    expanded_full: bool = False,
) -> list[Text]:
    """Render structured diff metadata into responsive Rich Text lines."""
    if not isinstance(diff, Mapping):
        return []
    entries, total_code = _hunk_entries(diff)
    if not entries:
        return []
    wide = width <= 0 or width >= _WIDE_DIFF_COLS
    muted = _muted_style(theme)
    num_width = _max_lineno_width(entries) if wide else 0

    rows: list[Text] = []
    shown_code = 0
    for kind, lineno, op, content in entries:
        if kind == "line" and shown_code >= max_lines:
            break
        if wide:
            rows.extend(
                _render_wide_entry(
                    kind,
                    lineno,
                    op,
                    content,
                    num_width=num_width,
                    muted=muted,
                    theme=theme,
                )
            )
        else:
            rows.extend(
                _render_narrow_entry(
                    kind,
                    op,
                    content,
                    width=width,
                    muted=muted,
                    theme=theme,
                )
            )
        if kind == "line":
            shown_code += 1

    backend_omitted = (
        max(0, _int_value(diff.get("omitted_lines"))) if diff.get("truncated") else 0
    )
    remaining = max(0, total_code - shown_code) + backend_omitted
    if remaining > 0:
        notice = Text()
        hint = "truncated" if expanded_full else "Ctrl+O expand"
        prefix = "  " + (" " * num_width) + " │ " if wide else "  │ "
        notice.append(prefix, style=muted)
        notice.append(f"… +{remaining} more lines ({hint})", style=muted)
        rows.append(notice)
    return rows


__all__ = [
    "DEFAULT_DIFF_PREVIEW_LINES",
    "FULL_DIFF_LINES",
    "format_diff_lines",
    "format_diff_stats",
    "format_diff_stats_text",
]
