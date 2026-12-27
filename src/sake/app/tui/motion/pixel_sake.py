"""Half-block TrueColor pixel-art sake animations (open & pour) for Rich/Textual."""

from __future__ import annotations

import math
from functools import lru_cache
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

OPEN_FRAMES = 36
OPEN_DURATION_S = 1.5
POUR_FRAMES = 32
POUR_DURATION_S = 1.35

# Palette indices 1-7 are addressed by the digit sprites below; 8-10 are only
# drawn as loose pixels (liquid body, mist, glint).
_CREAM, _AMBER, _CUP_BODY, _AMBER_DEEP, _MIST, _GLINT = 4, 6, 7, 8, 9, 10

_DARK_RGB: tuple[tuple[int, int, int], ...] = (
    (38, 48, 43),
    (77, 105, 79),
    (130, 158, 106),
    (225, 204, 158),
    (174, 64, 51),
    (244, 181, 87),
    (114, 82, 60),
    (204, 128, 52),
    (112, 118, 140),
    (212, 230, 178),
)
# Same hues with the cream, amber, and mist inked down to read on a pale terminal.
_LIGHT_RGB: tuple[tuple[int, int, int], ...] = (
    (30, 42, 36),
    (62, 92, 66),
    (112, 144, 92),
    (196, 160, 100),
    (160, 48, 38),
    (206, 122, 22),
    (92, 62, 44),
    (170, 90, 20),
    (150, 154, 172),
    (190, 214, 150),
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

_SPRITE_ROWS = {"bottle": _BOTTLE, "cap": _CAP, "cup": _CUP}
_CUP_X, _CUP_Y = 34, 23
_CUP_LEVELS = 4

# 4x4 ordered-dither thresholds, used to fade a row in without extra colors.
_BAYER = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))

Grid = list[list[int]]


def _ramp(t: float, start: float, end: float) -> float:
    """Clamped linear progress of ``t`` through ``[start, end]``."""
    return max(0.0, min(1.0, (t - start) / (end - start)))


def _ease(q: float) -> float:
    """Smoothstep easing for ``q`` in ``[0, 1]``."""
    return q * q * (3.0 - 2.0 * q)


def _dot(grid: Grid, x: float, y: float, color_idx: int) -> None:
    col, row = round(x), round(y)
    if 0 <= col < _RAW_W and 0 <= row < _RAW_H:
        grid[row][col] = color_idx


def _sprite(grid: Grid, name: str, x: float, y: float, angle: float = 0.0) -> None:
    """Draw a sprite rotated about its center by inverse nearest-pixel lookup."""
    rows = _SPRITE_ROWS[name]
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    cx, cy = (len(rows[0]) - 1) / 2.0, (len(rows) - 1) / 2.0
    reach = math.ceil(math.hypot(cx, cy)) + 1
    mid_x, mid_y = x + cx, y + cy
    for yy in range(max(0, int(mid_y) - reach), min(_RAW_H, int(mid_y) + reach + 1)):
        dy = yy - mid_y
        for xx in range(
            max(0, int(mid_x) - reach), min(_RAW_W, int(mid_x) + reach + 1)
        ):
            dx = xx - mid_x
            u = round(dx * cos_a + dy * sin_a + cx)
            v = round(-dx * sin_a + dy * cos_a + cy)
            if 0 <= v < len(rows) and 0 <= u < len(rows[v]) and rows[v][u] != "0":
                grid[yy][xx] = int(rows[v][u])


def _particles(
    grid: Grid,
    age: float,
    origin: tuple[float, float],
    velocities: tuple[tuple[float, float], ...],
    gravity: float,
) -> None:
    """Throw droplets along ballistic arcs, cooling in color as they age."""
    if not 0.0 < age < 1.0:
        return
    color = _CREAM if age < 0.3 else _AMBER if age < 0.7 else _AMBER_DEEP
    for vx, vy in velocities:
        x = origin[0] + vx * age
        y = origin[1] + vy * age + gravity * age * age
        if y < _CUP_Y or not _CUP_X <= round(x) < _CUP_X + len(_CUP[0]):
            _dot(grid, x, y, color)


def _fill_cup(grid: Grid, level: float, wave: float) -> None:
    """Fill the cup to ``level`` rows; the partial top row is ordered-dithered."""
    for row in range(1, _CUP_LEVELS + 1):
        depth = level - (_CUP_LEVELS - row)
        if depth <= 0.0:
            continue
        surface = depth <= 1.0
        y = _CUP_Y + row
        for x in range(_CUP_X, _CUP_X + len(_CUP[0])):
            if grid[y][x] != _CUP_BODY:
                continue
            if depth * 16 <= _BAYER[y % 4][x % 4]:
                continue
            crest = wave > 0.0 and math.sin(x * 1.3 - wave * 40.0) > 0.6
            grid[y][x] = (_CREAM if crest else _AMBER) if surface else _AMBER_DEEP


def _glint(grid: Grid, q: float) -> None:
    """Sweep one diagonal highlight across the upright bottle glass."""
    if not 0.0 < q < 1.0:
        return
    for y in range(9, 30):
        x = round(4 + 24 * q - (y - 9) * 0.35)
        if 0 <= x < _RAW_W and grid[y][x] in (2, 3):
            grid[y][x] = _GLINT


def _draw_open(grid: Grid, t: float) -> None:
    _sprite(grid, "bottle", 12, 9)
    pop = _ramp(t, 0.24, 0.78)
    if pop <= 0.0:
        # The cap strains against the neck before it lets go.
        wobble = math.sin(t * 90.0) * _ramp(t, 0.06, 0.22) * 0.16
        _sprite(grid, "cap", 14, 6, wobble)
    elif pop < 1.0:
        _sprite(
            grid, "cap", 14 + 25 * pop, 6 - 26 * pop + 44 * pop * pop, pop * math.tau
        )
    _particles(
        grid,
        _ramp(t, 0.24, 0.56),
        (16.5, 8.0),
        ((-9, -7), (-5, -11), (1, -13), (6, -10), (10, -6)),
        11.0,
    )
    mist = _ramp(t, 0.36, 0.9)
    if 0.0 < mist < 1.0:
        for strand in range(3):
            rise = mist * 9 - strand * 2
            if 0.0 < rise < 7.0:
                sway = math.sin(rise * 0.9 + strand * 2.1) * 1.4
                _dot(grid, 16.5 + sway, 8 - rise, _MIST)
    _sprite(grid, "cup", _CUP_X, _CUP_Y)
    _glint(grid, _ramp(t, 0.74, 0.98))


def _draw_pour(grid: Grid, t: float) -> None:
    tilt = _ease(_ramp(t, 0.0, 0.24)) * (1.0 - _ease(_ramp(t, 0.66, 0.88)))
    angle = tilt * 1.17
    left, top = 12 + 7 * tilt, 9 - 7 * tilt
    _sprite(grid, "bottle", left, top, angle)

    level = _CUP_LEVELS * _ramp(t, 0.31, 0.72)
    ripple = 1.0 - t if 0.31 < t < 0.9 else 0.0
    _sprite(grid, "cup", _CUP_X, _CUP_Y)
    _fill_cup(grid, level, ripple)

    # The stream leaves the lip, falls to the surface, then lets go of the lip.
    head = _ramp(t, 0.21, 0.31) ** 2
    tail = _ramp(t, 0.63, 0.72) ** 2
    if head > tail:
        lip_x = 19 + 4.5 + 10 * math.sin(1.17)
        lip_y = 2 + 10 - 10 * math.cos(1.17) + 1
        surface_y = _CUP_Y + _CUP_LEVELS - min(level, _CUP_LEVELS - 1)
        for y in range(round(lip_y), round(surface_y) + 1):
            fall = (y - lip_y) / (surface_y - lip_y)
            if not tail <= fall <= head:
                continue
            x = lip_x + 5.5 * math.sqrt(max(0.0, fall))
            shine = (y - round(t * 70)) % 5 == 0
            _dot(grid, x, y, _CREAM if shine else _AMBER)
            if fall < 0.75:
                _dot(grid, x + 1, y, _AMBER_DEEP)
    for start in (0.31, 0.44, 0.57):
        _particles(
            grid,
            _ramp(t, start, start + 0.2),
            (38.5, 22.0),
            ((-6, -7), (-2, -9), (4, -8), (7, -6)),
            10.0,
        )
    _glint(grid, _ramp(t, 0.86, 0.99) if tilt == 0.0 else 0.0)


def render_grid(mode: SakeMode, index: int, total: int) -> Grid:
    """Rasterize one ``64x32`` palette-indexed frame; the last frame is at rest."""
    grid = [[0] * _RAW_W for _ in range(_RAW_H)]
    t = index / (total - 1) if total > 1 else 1.0
    if mode == "open":
        _draw_open(grid, t)
    else:
        _draw_pour(grid, t)
    return grid


def palette_rgb(dark: bool = True) -> tuple[tuple[int, int, int] | None, ...]:
    """Return the RGB palette for a dark or light terminal (index 0 is empty)."""
    return (None, *(_DARK_RGB if dark else _LIGHT_RGB))


@lru_cache(maxsize=256)
def _cell_style(fg_idx: int, bg_idx: int, dark: bool) -> Style:
    palette = palette_rgb(dark)
    fg, bg = palette[fg_idx], palette[bg_idx]
    return Style(
        color=Color.from_rgb(*fg) if fg else None,
        bgcolor=Color.from_rgb(*bg) if bg else None,
    )


def grid_to_rich(grid: Grid, *, dark: bool = True) -> Text:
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
                out.append("▄", style=_cell_style(v, 0, dark))
            else:
                out.append("▀", style=_cell_style(u, v, dark))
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
    "palette_rgb",
    "render_grid",
]
