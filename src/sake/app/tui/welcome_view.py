"""Responsive welcome banner with mode, model, cwd, and recent sessions."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.cells import cell_len
from rich.text import Text

from sake.app.tui.blocks import WelcomeBox
from sake.app.tui.motion.types import FrameSequence
from sake.app.tui.motion.welcome import (
    SakeMode,
    caption_for,
    settled_welcome,
    welcome_sequence,
)
from sake.app.tui.statusbar_format import (
    _git_branch_cached,
    format_cwd,
    shorten_cwd,
)
from sake.app.tui.theme import theme_for_app
from sake.app.welcome import WORDMARK, format_version_tag

_WIDE_MIN_COLS = 80
_WIDE_MIN_ROWS = 24
_MODE_LABELS: dict[str, tuple[str, str]] = {
    "auto": ("Auto", "Auto"),
    "plan": ("Plan (read-only)", "Plan"),
    "ask": ("Ask (approval per action)", "Ask"),
    "accept_edits": ("Accept Edits", "Edits"),
    "ro": ("Untrusted · read-only", "RO"),
}


@dataclass(frozen=True)
class WelcomeContext:
    """Metadata rendered inside the welcome screen."""

    version: str
    mode: str | None = None
    model: str | None = None
    cwd: str = ""
    branch: str | None = None
    recent: tuple[tuple[str, str], ...] = ()


def _truncate_cells(text: str, max_width: int) -> str:
    if max_width <= 0 or cell_len(text) <= max_width:
        return text
    if max_width == 1:
        return "…"
    out: list[str] = []
    used = 0
    for ch in text:
        w = cell_len(ch)
        if used + w > max_width - 1:
            break
        out.append(ch)
        used += w
    return "".join(out) + "…"


def _short_model(model: str | None) -> str:
    if not model:
        return "(none)"
    return model.rsplit("/", 1)[-1] if "/" in model else model


def _mode_display(mode: str | None, *, narrow: bool) -> str:
    if not mode:
        return "Ask"
    wide_lbl, short_lbl = _MODE_LABELS.get(mode.lower(), (mode, mode))
    return short_lbl if narrow else wide_lbl


def _resolve_recent_sessions(
    runtime: Any, root: Any, *, limit: int = 3
) -> tuple[tuple[str, str], ...]:
    store = getattr(runtime, "store", None) or getattr(root, "store", None)
    list_fn = getattr(store, "list", None)
    if not callable(list_fn):
        return ()
    record = getattr(runtime, "record", None)
    active_id = getattr(getattr(record, "meta", None), "id", None)
    with contextlib.suppress(OSError, ValueError, TypeError):
        raw_metas: Any = list_fn(limit=limit + 1)
        if not isinstance(raw_metas, list):
            return ()
        items: list[tuple[str, str]] = []
        for meta in raw_metas:
            if active_id is not None and getattr(meta, "id", None) == active_id:
                continue
            title = (getattr(meta, "title", None) or "session").strip()
            updated = getattr(meta, "updated", None)
            stamp = updated.strftime("%m-%d %H:%M") if updated is not None else ""
            items.append((title, stamp))
            if len(items) >= limit:
                break
        return tuple(items)
    return ()


def collect_welcome_context(app: Any) -> WelcomeContext:
    """Gather runtime metadata and recent sessions for the welcome banner."""
    root = getattr(app, "app", app)
    runtime = getattr(app, "runtime", None) or getattr(root, "runtime", None)
    record = getattr(runtime, "record", None)
    meta = getattr(record, "meta", None)

    raw_cwd = (
        getattr(meta, "cwd", None)
        or getattr(runtime, "workspace", None)
        or getattr(root, "workspace", None)
        or Path.cwd()
    )
    cwd_str = str(raw_cwd)
    branch = _git_branch_cached(cwd_str)
    model = getattr(runtime, "model", None)

    mode_fn = getattr(runtime, "get_effective_permission_mode", None)
    mode_val: str | None = None
    if callable(mode_fn):
        resolved = mode_fn()
        mode_val = str(resolved) if resolved else None
    elif runtime is not None:
        raw_mode = getattr(runtime, "effective_permission_mode", None)
        if isinstance(raw_mode, str) and raw_mode:
            mode_val = raw_mode
    else:
        root_trusted = getattr(root, "trusted", None)
        if root_trusted is False:
            mode_val = "ro"
        elif root_trusted is True:
            mode_val = "auto"
        else:
            mode_val = "ask"

    return WelcomeContext(
        version=format_version_tag(),
        mode=mode_val,
        model=model if isinstance(model, str) and model else None,
        cwd=format_cwd(cwd_str),
        branch=branch,
        recent=_resolve_recent_sessions(runtime, root),
    )


def _format_cwd_branch(ctx: WelcomeContext, max_width: int) -> str:
    branch_part = f" ({ctx.branch})" if ctx.branch else ""
    full = f"{ctx.cwd}{branch_part}"
    if cell_len(full) <= max_width:
        return full
    if branch_part:
        clipped_branch = _truncate_cells(
            ctx.branch or "", min(14, max(6, max_width // 3))
        )
        branch_part = f" ({clipped_branch})"
    cwd_budget = max(8, max_width - cell_len(branch_part))
    return f"{shorten_cwd(ctx.cwd, cwd_budget)}{branch_part}"


def _build_meta_block(
    ctx: WelcomeContext,
    *,
    accent: str,
    width: int,
    narrow: bool,
) -> Text:
    out = Text()
    avail = max(24, width - 2) if width > 0 else 72
    key_col = 8

    def _row(label: str, value: str, *, val_style: str = "") -> None:
        if out.cell_len:
            out.append("\n")
        out.append(f"{label:<{key_col}}", style="dim")
        clipped = _truncate_cells(value, max(10, avail - key_col))
        out.append(clipped, style=val_style)

    mode_text = _mode_display(ctx.mode, narrow=narrow)
    mode_style = (
        "bold yellow"
        if ctx.mode == "plan"
        else ("bold red" if ctx.mode == "ro" else accent)
    )
    _row("Mode", mode_text, val_style=mode_style)
    model_val = _short_model(ctx.model) if narrow else (ctx.model or "(none)")
    _row("Model", model_val)
    _row("Cwd", _format_cwd_branch(ctx, max(12, avail - key_col)))

    max_recent = (2 if width > 0 and width < 50 else 3) if narrow else 3
    if ctx.recent:
        for idx, (title, stamp) in enumerate(ctx.recent[:max_recent]):
            prefix = "Recent" if idx == 0 else ""
            suffix = f" · {stamp}" if (stamp and not narrow) else ""
            entry = f"{title}{suffix}"
            if idx == 0 and narrow and len(ctx.recent) == 1:
                entry = f"{title} (/resume)"
            _row(prefix, entry, val_style="dim" if idx > 0 else "")
        if not narrow:
            _row("", "/resume to switch", val_style="dim")
    elif narrow:
        _row("Tip", "? shortcuts · /help", val_style="dim")
    return out


def _build_narrow_welcome(
    mode: SakeMode,
    ctx: WelcomeContext,
    *,
    accent: str,
    width: int,
) -> Text:
    avail = max(24, width - 2) if width > 0 else 56
    caption = caption_for(mode)
    zh, sep, en = caption.partition(" · ")
    out = Text()
    header_plain = f"{WORDMARK}  {ctx.version}  ·  {caption}"
    if cell_len(header_plain) <= avail:
        out.append(WORDMARK, style="bold")
        out.append(f"  {ctx.version}  ·  ", style="dim")
        out.append(zh, style=accent)
        if sep:
            out.append(f"{sep}{en}", style="dim")
    else:
        out.append(WORDMARK, style="bold")
        out.append(f"  {ctx.version}", style="dim")
        out.append("\n")
        out.append(zh, style=accent)
        if sep:
            out.append(
                _truncate_cells(f"{sep}{en}", max(4, avail - cell_len(zh))), style="dim"
            )
    out.append("\n")
    out.append_text(_build_meta_block(ctx, accent=accent, width=avail, narrow=True))
    return out


def _is_wide_viewport(width: int | None, height: int | None) -> bool:
    if width is not None and width > 0 and width < _WIDE_MIN_COLS:
        return False
    return not (height is not None and height > 0 and height < _WIDE_MIN_ROWS)


def build_welcome_sequence(
    mode: SakeMode,
    ctx: WelcomeContext,
    *,
    accent: str,
    width: int | None,
    height: int | None,
    dark: bool = True,
) -> FrameSequence:
    """Build the responsive welcome sequence (pixel art + meta, or compact)."""
    if not _is_wide_viewport(width, height):
        compact = _build_narrow_welcome(mode, ctx, accent=accent, width=width or 56)
        return FrameSequence(
            frames=(compact,), interval=0.05, loop=False, final_frame=compact
        )
    seq = welcome_sequence(
        mode,
        accent=accent,
        width=width,
        height=height,
        version=ctx.version,
        dark=dark,
    )
    meta = _build_meta_block(ctx, accent=accent, width=width or 80, narrow=False)
    frames = tuple(_append_meta(frame, meta) for frame in seq.frames)
    final = _append_meta(seq.final_frame, meta) if seq.final_frame else frames[-1]
    return FrameSequence(
        frames=frames, interval=seq.interval, loop=seq.loop, final_frame=final
    )


def _append_meta(frame: Text, meta: Text) -> Text:
    combined = frame.copy()
    combined.append("\n\n")
    combined.append_text(meta)
    return combined


def build_settled_welcome(
    mode: SakeMode,
    ctx: WelcomeContext,
    *,
    accent: str,
    width: int | None,
    height: int | None,
    dark: bool = True,
) -> Text:
    """Build the settled final welcome renderable for ``width`` and ``height``."""
    if not _is_wide_viewport(width, height):
        return _build_narrow_welcome(mode, ctx, accent=accent, width=width or 56)
    base = settled_welcome(
        mode,
        accent=accent,
        width=width,
        height=height,
        version=ctx.version,
        dark=dark,
    )
    meta = _build_meta_block(ctx, accent=accent, width=width or 80, narrow=False)
    return _append_meta(base, meta)


def play_welcome(
    app: Any,
    *,
    mode: SakeMode = "pour",
    width: int | None = None,
    height: int | None = None,
    dims_fn: Any = None,
) -> None:
    """Play or render the responsive welcome sequence into ``#welcome``."""
    root = getattr(app, "app", app)
    root._welcome_mode = mode
    resolved_w, resolved_h = dims_fn(app, width, height)
    theme = theme_for_app(app)
    accent = theme.get("agent_identity") or "cyan"
    ctx = collect_welcome_context(app)
    seq = build_welcome_sequence(
        mode,
        ctx,
        accent=accent,
        width=resolved_w,
        height=resolved_h,
        dark=theme.mode in ("ink", "dark"),
    )
    box = app.query_one("#welcome", WelcomeBox)
    if len(seq.frames) <= 1:
        box.stop(seq.final_frame or (seq.frames[0] if seq.frames else ""))
        return
    box.start(seq)


def show_welcome_banner(
    app: Any,
    *,
    mode: SakeMode | None = None,
    width: int | None = None,
    height: int | None = None,
    dims_fn: Any = None,
) -> None:
    """Render the settled responsive welcome banner into ``#welcome``."""
    root = getattr(app, "app", app)
    resolved_mode: SakeMode = mode or getattr(root, "_welcome_mode", "pour")
    root._welcome_mode = resolved_mode
    resolved_w, resolved_h = dims_fn(app, width, height)
    theme = theme_for_app(app)
    accent = theme.get("agent_identity") or "cyan"
    ctx = collect_welcome_context(app)
    styled = build_settled_welcome(
        resolved_mode,
        ctx,
        accent=accent,
        width=resolved_w,
        height=resolved_h,
        dark=theme.mode in ("ink", "dark"),
    )
    app.query_one("#welcome", WelcomeBox).update(styled)


__all__ = [
    "WelcomeContext",
    "build_settled_welcome",
    "build_welcome_sequence",
    "collect_welcome_context",
    "play_welcome",
    "show_welcome_banner",
]
