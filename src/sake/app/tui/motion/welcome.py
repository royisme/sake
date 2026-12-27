"""Dual-state pixel-art sake welcome animations (open vs pour)."""

from __future__ import annotations

from rich.cells import cell_len
from rich.text import Text

from sake.app.motion.env import motion_disabled as _motion_disabled
from sake.app.tui.motion.pixel_sake import (
    CANVAS_COLS,
    CANVAS_ROWS,
    OPEN_DURATION_S,
    OPEN_FRAMES,
    POUR_DURATION_S,
    POUR_FRAMES,
    SakeMode,
    grid_to_rich,
    render_grid,
)
from sake.app.tui.motion.types import FrameSequence
from sake.app.welcome import (
    OPEN_CAPTION,
    POUR_CAPTION,
    WORDMARK,
    format_version_tag,
)

MIN_ART_COLS = CANVAS_COLS + 2
MIN_ART_ROWS = CANVAS_ROWS + 7


def caption_for(mode: SakeMode) -> str:
    """Return the traditional-Chinese + English caption for ``mode``."""
    return OPEN_CAPTION if mode == "open" else POUR_CAPTION


def render_welcome_text(
    raw: str, *, accent: str = "yellow", stream: str = "dim"
) -> Text:
    """Render minimal text-only fallback welcome (narrow/short terminals)."""
    text = Text(raw.strip("\n"), style=stream)
    text.highlight_words([WORDMARK, "sake"], "bold")
    text.highlight_words(["開酒", "乾杯"], accent)
    return text


def _append_centered_pair(
    out: Text,
    left_text: str,
    left_style: str,
    right_text: str,
    right_style: str,
    width: int,
) -> None:
    total_w = cell_len(left_text) + cell_len(right_text)
    pad = max(0, width - total_w)
    left_pad = pad // 2
    right_pad = pad - left_pad
    if left_pad:
        out.append(" " * left_pad)
    out.append(left_text, style=left_style)
    if right_text:
        out.append(right_text, style=right_style)
    if right_pad:
        out.append(" " * right_pad)


def _wordmark_and_caption(
    mode: SakeMode,
    *,
    accent: str,
    width: int,
    version: str | None = None,
    leading_newline: bool = False,
) -> Text:
    ver_tag = format_version_tag(version)
    caption = caption_for(mode)
    zh, sep, en = caption.partition(" · ")
    out = Text("\n" if leading_newline else "")
    _append_centered_pair(out, WORDMARK, "bold", f"  {ver_tag}", "dim", width)
    out.append("\n")
    _append_centered_pair(out, zh, accent, f"{sep}{en}" if sep else "", "dim", width)
    return out


def _compose_pixel_frame(
    mode: SakeMode,
    index: int,
    total: int,
    *,
    accent: str,
    version: str | None = None,
    dark: bool = True,
) -> Text:
    frame = grid_to_rich(render_grid(mode, index, total), dark=dark)
    frame.append_text(
        _wordmark_and_caption(
            mode,
            accent=accent,
            width=CANVAS_COLS,
            version=version,
            leading_newline=True,
        )
    )
    return frame


def _text_only_frame(
    mode: SakeMode, *, accent: str, version: str | None = None
) -> Text:
    ver_tag = format_version_tag(version)
    title_w = cell_len(WORDMARK) + 2 + cell_len(ver_tag)
    width = max(title_w, cell_len(caption_for(mode)))
    return _wordmark_and_caption(mode, accent=accent, width=width, version=ver_tag)


def _fits_pixel_art(width: int | None, height: int | None) -> bool:
    if width is not None and width > 0 and width < MIN_ART_COLS:
        return False
    return not (height is not None and height > 0 and height < MIN_ART_ROWS)


def sake_frames(
    mode: SakeMode,
    *,
    accent: str = "yellow",
    version: str | None = None,
    dark: bool = True,
) -> tuple[Text, ...]:
    """Return every pixel-art frame for ``mode`` at uniform display width/height."""
    total = OPEN_FRAMES if mode == "open" else POUR_FRAMES
    return tuple(
        _compose_pixel_frame(mode, i, total, accent=accent, version=version, dark=dark)
        for i in range(total)
    )


def pour_frames(*, accent: str = "yellow", stream: str = "dim") -> tuple[Text, ...]:
    """Return the quick-pour pixel frames (``pour`` mode)."""
    del stream
    return sake_frames("pour", accent=accent)


def settled_welcome(
    mode: SakeMode = "pour",
    *,
    accent: str = "yellow",
    width: int | None = None,
    height: int | None = None,
    version: str | None = None,
    dark: bool = True,
) -> Text:
    """Return the settled final frame (pixel art, or wordmark on tiny screens)."""
    if not _fits_pixel_art(width, height):
        return _text_only_frame(mode, accent=accent, version=version)
    total = OPEN_FRAMES if mode == "open" else POUR_FRAMES
    return _compose_pixel_frame(
        mode, total - 1, total, accent=accent, version=version, dark=dark
    )


def welcome_sequence(
    mode: SakeMode,
    *,
    accent: str = "yellow",
    width: int | None = None,
    height: int | None = None,
    version: str | None = None,
    dark: bool = True,
) -> FrameSequence:
    """Build the finite ``open`` (first-trust) or ``pour`` (returning) sequence."""
    final = settled_welcome(
        mode, accent=accent, width=width, height=height, version=version, dark=dark
    )
    if _motion_disabled() or not _fits_pixel_art(width, height):
        return FrameSequence(
            frames=(final,), interval=0.05, loop=False, final_frame=final
        )
    frames = sake_frames(mode, accent=accent, version=version, dark=dark)
    duration = OPEN_DURATION_S if mode == "open" else POUR_DURATION_S
    interval = duration / len(frames)
    return FrameSequence(
        frames=frames,
        interval=interval,
        loop=False,
        final_frame=frames[-1],
    )


def open_sequence(
    *,
    accent: str = "yellow",
    width: int | None = None,
    height: int | None = None,
    version: str | None = None,
) -> FrameSequence:
    """First-visit uncork sequence (``開酒 · open``)."""
    return welcome_sequence(
        "open", accent=accent, width=width, height=height, version=version
    )


def pour_sequence(
    banner: str = "",
    *,
    accent: str = "yellow",
    stream: str = "dim",
    interval: float | None = None,
    width: int | None = None,
    height: int | None = None,
    version: str | None = None,
) -> FrameSequence:
    """Returning-visit quick-pour sequence (``乾杯 · cheers``)."""
    del banner, stream
    seq = welcome_sequence(
        "pour", accent=accent, width=width, height=height, version=version
    )
    if interval is not None:
        return FrameSequence(
            frames=seq.frames,
            interval=interval,
            loop=seq.loop,
            final_frame=seq.final_frame,
        )
    return seq


__all__ = [
    "MIN_ART_COLS",
    "MIN_ART_ROWS",
    "SakeMode",
    "caption_for",
    "open_sequence",
    "pour_frames",
    "pour_sequence",
    "render_welcome_text",
    "sake_frames",
    "settled_welcome",
    "welcome_sequence",
]
