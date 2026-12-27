"""Shared plain-text truncation by terminal cell width."""

from rich.cells import cell_len


def truncate_plain(text: str, max_width: int) -> str:
    """Truncate ``text`` to ``max_width`` cells, ellipsizing overflow."""
    if max_width <= 0:
        return ""
    if cell_len(text) <= max_width:
        return text
    if max_width == 1:
        return "…"
    out: list[str] = []
    used = 0
    for char in text:
        width = cell_len(char)
        if used + width > max_width - 1:
            break
        out.append(char)
        used += width
    return "".join(out) + "…"


__all__ = ["truncate_plain"]
