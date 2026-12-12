"""Half-block TrueColor pixel-art sake animations (open & pour) for Rich/Textual."""

from __future__ import annotations

import math
from typing import Literal

from rich.color import Color
from rich.style import Style
from rich.text import Text

SakeMode = Literal["open", "pour"]

_RAW_W, _RAW_H = 64, 32
_CROP_X0, _CROP_X1 = 8, 49
_CROP_Y0, _CROP_Y1 = 0, 30

CANVAS_COLS = _CROP_X1 - _CROP_X0
CANVAS_ROWS = (_CROP_Y1 - _CROP_Y0) // 2

OPEN_FRAMES = 22
OPEN_DURATION_S = 1.35
POUR_FRAMES = 12
POUR_DURATION_S = 0.65

_PALETTE: tuple[Color | None, ...] = (
    None,
    Color.from_rgb(38, 48, 43),
    Color.from_rgb(77, 105, 79),
    Color.from_rgb(130, 158, 106),
    Color.from_rgb(225, 204, 158),
    Color.from_rgb(174, 64, 51),
    Color.from_rgb(244, 181, 87),
    Color.from_rgb(114, 82, 60),
)

_BOTTLE: tuple[str, ...] = (
    "0001111000",
    "0001221000",
    "0001221000",
    "0001221000",
    "0001221000",
    "0012232100",
    "0122332210",
    "1222332221",
    "1222332221",
    "1222332221",
    "1244444421",
    "1244444421",
    "1244544421",
    "1245554421",
    "1244544421",
    "1244444421",
    "1244444421",
    "1222332221",
    "1222332221",
    "1222222221",
    "0111111110",
)

_CAP: tuple[str, ...] = (
    "066660",
    "644446",
    "655556",
)

_CUP: tuple[str, ...] = (
    "044444444440",
    "477777777774",
    "047777777740",
    "047777777740",
    "004777777400",
    "000477774000",
    "000044440000",
)

_CELL_STYLES: dict[tuple[int, int], Style] = {}


def _cell_style(fg_idx: int, bg_idx: int) -> Style:
    key = (fg_idx, bg_idx)
    cached = _CELL_STYLES.get(key)
    if cached is not None:
        return cached
    style = Style(
        color=_PALETTE[fg_idx] if fg_idx else None,
        bgcolor=_PALETTE[bg_idx] if bg_idx else None,
    )
    _CELL_STYLES[key] = style
    return style


def render_grid(mode: SakeMode, index: int, total: int) -> list[list[int]]:
    """Rasterize one ``64x32`` palette-indexed frame using inverse sprite rotation."""
    grid = [[0] * _RAW_W for _ in range(_RAW_H)]

    def dot(x: int, y: int, color_idx: int) -> None:
        if 0 <= x < _RAW_W and 0 <= y < _RAW_H:
            grid[y][x] = color_idx

    def sprite(rows: tuple[str, ...], x: int, y: int, angle: float = 0.0) -> None:
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        cx, cy = (len(rows[0]) - 1) / 2.0, (len(rows) - 1) / 2.0
        for yy in range(_RAW_H):
            dy = yy - y - cy
            for xx in range(_RAW_W):
                dx = xx - x - cx
                u = round(dx * cos_a + dy * sin_a + cx)
                v = round(-dx * sin_a + dy * cos_a + cy)
                if 0 <= v < len(rows) and 0 <= u < len(rows[v]) and rows[v][u] != "0":
                    dot(xx, yy, int(rows[v][u]))

    t = index / (total - 1) if total > 1 else 1.0
    if mode == "open":
        sprite(_BOTTLE, 12, 9)
        q = max(0.0, (t - 0.22) / 0.55)
        if q < 1.0:
            sprite(
                _CAP,
                14 + round(12 * q),
                6 - round(9 * math.sin(min(q, 1.0) * math.pi / 2)),
                q * 0.7,
            )
        if 0.45 < t < 0.8:
            for sx, sy in ((10, 6), (23, 5), (25, 9)):
                dot(sx, sy, 6)
                dot(sx + 1, sy, 4)
    else:
        f = min(1.0, t / 0.25, (1.0 - t) / 0.22)
        sprite(_BOTTLE, 12 + round(7 * f), 9 - round(7 * f), f * 1.17)
        if 0.28 < t < 0.76:
            for sy in range(11, 24):
                dot(round(30 + (sy - 11) * 0.8), sy, 4)
                dot(round(31 + (sy - 11) * 0.8), sy, 6)

    sprite(_CUP, 34, 23)
    if mode == "pour" and t > 0.4:
        for sx in range(37, 43):
            dot(sx, 24, 6)
    if mode == "pour" and t > 0.78:
        for sx, sy in ((34, 20), (43, 19), (46, 21)):
            dot(sx, sy, 6)
    return grid


def grid_to_rich(grid: list[list[int]]) -> Text:
    """Convert a cropped pixel grid into transparent-background half-block ``Text``."""
    out = Text()
    for row_idx, y in enumerate(range(_CROP_Y0, _CROP_Y1, 2)):
        if row_idx > 0:
            out.append("\n")
        top_row = grid[y]
        bot_row = grid[y + 1]
        for x in range(_CROP_X0, _CROP_X1):
            u, v = top_row[x], bot_row[x]
            if not u and not v:
                out.append(" ")
            elif not u:
                out.append("▄", style=_cell_style(v, 0))
            else:
                out.append("▀", style=_cell_style(u, v))
    return out


__all__ = [
    "CANVAS_COLS",
    "CANVAS_ROWS",
    "OPEN_DURATION_S",
    "OPEN_FRAMES",
    "POUR_DURATION_S",
    "POUR_FRAMES",
    "SakeMode",
    "grid_to_rich",
    "render_grid",
]
