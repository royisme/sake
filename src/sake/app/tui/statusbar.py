"""Single-row status bar widget and layout."""

from __future__ import annotations

from rich.console import RenderableType
from rich.text import Text
from textual.widgets import Static

from sake.app.tui.statusbar_data import (
    StatusBarData,
    _git_branch_cached,
    _git_cache,
    _git_info_cached,
    _parse_git_status,
    build_status_data,
)
from sake.app.tui.statusbar_data import (
    _has_auto_compact as _has_auto_compact,
)
from sake.app.tui.statusbar_data import (
    _runtime_mode_badge as _runtime_mode_badge,
)
from sake.app.tui.statusbar_data import (
    _runtime_reasoning as _runtime_reasoning,
)
from sake.app.tui.statusbar_format import (
    CONTEXT_WINDOW,
    UsageSummary,
    format_context_bar,
    format_cost,
    format_cwd,
    format_status_elapsed,
    format_tokens,
    resolve_context_window,
    split_context_bar,
    sum_usage,
    summarize_usage,
)
from sake.app.tui.textutil import truncate_plain as _truncate_plain
from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app

_SEP = " │ "
_STATES = frozenset(
    {"idle", "thinking", "running", "awaiting", "done", "failed", "interrupted"}
)
_SHORT_LABELS = {
    "idle": "Ready",
    "done": "Ready",
    "thinking": "Think",
    "running": "Run",
    "awaiting": "Approve",
    "failed": "Fail",
    "interrupted": "Stop",
}


def _effective_state(data: StatusBarData) -> str:
    if data.turn_state in _STATES and data.turn_state != "idle":
        return data.turn_state
    if data.run_state in ("running", "waiting"):
        return "running"
    if data.run_state == "failed":
        return "failed"
    if data.run_state == "cancelled":
        return "interrupted"
    return "idle"


def _badge_parts(data: StatusBarData, theme: SakeTheme) -> tuple[str, str, str]:
    state = _effective_state(data)
    visual_name = "idle" if state in ("idle", "done") else state
    visual = theme.state(visual_name)
    label = visual.label
    if state == "failed" and data.error_count > 0:
        unit = "error" if data.error_count == 1 else "errors"
        label = f"{data.error_count} {unit}"
    glyph = visual.glyph
    suffix = ""
    if state in ("thinking", "running"):
        elapsed = format_status_elapsed(data.state_elapsed_s)
        if elapsed:
            suffix = f" {elapsed}"
    return glyph, label + suffix, theme.state_color(visual_name)


def _badge_text(data: StatusBarData, theme: SakeTheme, *, short: bool = False) -> Text:
    state = _effective_state(data)
    glyph, label, color = _badge_parts(data, theme)
    if short:
        label = _SHORT_LABELS.get(state, label)
    return Text(f"{glyph} {label}", style=color or "")


def _perm_badge_parts(
    permission_mode: str | None,
    theme: SakeTheme,
    *,
    compact: bool = False,
) -> tuple[str, str] | None:
    if not permission_mode:
        return None
    mode = permission_mode.strip().lower()
    no_color = theme.no_color
    if mode == "auto":
        return "Auto", "" if no_color else (theme.get("teal") or "cyan")
    if mode == "plan":
        label = "Plan" if compact else "⏸ Plan"
        return label, "" if no_color else theme.style("yellow", bold=True)
    if mode == "ask":
        label = "Ask" if compact else "? Ask"
        return label, "" if no_color else (theme.get("blue") or "blue")
    if mode == "accept_edits":
        label = "Edits" if compact else "✎ Edits"
        return label, "" if no_color else (theme.get("cyan") or "cyan")
    if mode == "ro":
        return "RO", "" if no_color else theme.style("red", bold=True)
    return mode.upper(), "" if no_color else (theme.get("teal") or "cyan")


def _ctx_text(data: StatusBarData, theme: SakeTheme) -> Text:
    out = Text()
    if data.ctx_pct is not None:
        warn = data.ctx_pct >= theme.context_warn_threshold * 100.0
        out.append("ctx ", style=theme.get("muted") or None)
        out.append(
            f"{round(data.ctx_pct)}%",
            style=(theme.get("yellow") or None) if warn else (theme.get("fg2") or None),
        )
    elif data.ctx_used is not None:
        out.append("ctx ", style=theme.get("muted") or None)
        out.append(format_tokens(data.ctx_used), style=theme.get("fg2") or None)
    return out


def _left_text(
    data: StatusBarData,
    theme: SakeTheme,
    pwd_text: str = "",
    *,
    branch: bool,
    dirty: bool,
    mode: bool,
    perm: bool = True,
    branch_limit: int | None = None,
) -> Text:
    out = _badge_text(data, theme)
    if branch and data.branch:
        name = (
            _truncate_plain(data.branch, branch_limit)
            if branch_limit is not None
            else data.branch
        )
        out.append(f" ⎇ {name}", style=theme.get("branch") or None)
    if dirty and data.git_dirty:
        out.append(" ● dirty", style=theme.get("yellow") or None)
    if perm and (perm_parts := _perm_badge_parts(data.permission_mode, theme)):
        out.append(f" {perm_parts[0]}", style=perm_parts[1] or None)
    if mode and data.mode_badge:
        out.append(f" {data.mode_badge}", style=theme.get("teal") or None)
    if data.bg_jobs > 0:
        out.append(f" ⚙ {data.bg_jobs} bg", style=theme.get("cyan") or None)
    return out


def _right_text(
    data: StatusBarData,
    theme: SakeTheme,
    *,
    tokens: bool = False,
    cache: bool = False,
    bar: bool = False,
    cost: bool = False,
    show_help: bool = True,
    show_stop: bool = True,
) -> Text:
    out = Text()
    segments: list[Text] = []
    if show_stop and _effective_state(data) in ("thinking", "running"):
        segments.append(Text("Esc Esc Stop", style=theme.get("fg2") or ""))
    ctx = _ctx_text(data, theme)
    if ctx.cell_len:
        segments.append(ctx)
    if show_help and _effective_state(data) in ("idle", "done"):
        segments.append(Text("F1 Help", style=theme.get("muted") or ""))
    for index, segment in enumerate(segments):
        if index:
            out.append(_SEP, style=theme.get("muted") or None)
        out.append_text(segment)
    return out


def _candidate(
    data: StatusBarData,
    theme: SakeTheme,
    width: int,
    *,
    branch: bool = True,
    dirty: bool = True,
    mode: bool = True,
    perm: bool = True,
    branch_limit: int | None = None,
    show_help: bool = True,
    show_stop: bool = True,
) -> Text | None:
    right = _right_text(data, theme, show_help=show_help, show_stop=show_stop)
    left = _left_text(
        data,
        theme,
        branch=branch,
        dirty=dirty,
        mode=mode,
        perm=perm,
        branch_limit=branch_limit,
    )
    if not right.cell_len:
        return left if left.cell_len <= width else None
    if left.cell_len + right.cell_len + 2 > width:
        return None
    out = Text()
    out.append_text(left)
    out.append(" " * (width - left.cell_len - right.cell_len))
    out.append_text(right)
    return out


def _compose_narrow_row(
    data: StatusBarData,
    theme: SakeTheme,
    *,
    perm_compact: bool,
    branch_limit: int,
    show_ctx: bool,
    show_stop: bool = True,
    show_extras: bool = True,
    sep: str,
) -> Text:
    glyph, _, glyph_color = _badge_parts(data, theme)
    out = Text(glyph, style=glyph_color or "")
    if perm_parts := _perm_badge_parts(
        data.permission_mode, theme, compact=perm_compact
    ):
        out.append(f" {perm_parts[0]}", style=perm_parts[1] or None)
    if branch_limit > 0 and data.branch:
        clipped_branch = _truncate_plain(data.branch, branch_limit)
        out.append(f"{sep}⎇ {clipped_branch}", style=theme.get("branch") or None)
    if show_extras and branch_limit > 0 and data.branch and data.git_dirty:
        out.append(f"{sep}● dirty", style=theme.get("yellow") or None)
    if show_extras and data.mode_badge:
        out.append(f"{sep}{data.mode_badge}", style=theme.get("teal") or None)
    if show_extras and data.bg_jobs > 0:
        out.append(f"{sep}⚙ {data.bg_jobs} bg", style=theme.get("cyan") or None)
    if show_ctx:
        ctx = _ctx_text(data, theme)
        if ctx.cell_len:
            out.append(sep)
            out.append_text(ctx)
    if show_stop and _effective_state(data) in ("thinking", "running"):
        out.append(sep)
        out.append("Esc Esc Stop", style=theme.get("fg2") or None)
    return out


def _narrow_text(data: StatusBarData, theme: SakeTheme, width: int) -> Text:
    initial_compact = width < 48
    attempts = (
        (initial_compact, 12, True, True, True, "  "),
        (True, 12, True, True, True, " "),
        (True, 8, True, True, True, " "),
        (True, 12, True, True, False, " "),
        (True, 0, True, True, False, "  "),
        (True, 0, True, True, False, " "),
        (True, 0, True, False, False, " "),
        (True, 0, False, True, False, " "),
        (True, 0, False, False, False, " "),
    )
    for perm_compact, branch_limit, show_ctx, show_stop, show_extras, sep in attempts:
        candidate = _compose_narrow_row(
            data,
            theme,
            perm_compact=perm_compact,
            branch_limit=branch_limit,
            show_ctx=show_ctx,
            show_stop=show_stop,
            show_extras=show_extras,
            sep=sep,
        )
        if candidate.cell_len <= width:
            return candidate
    glyph, _, glyph_color = _badge_parts(data, theme)
    return Text(_truncate_plain(glyph, width), style=glyph_color or "")


def _full_text(data: StatusBarData, theme: SakeTheme) -> Text:
    left = _left_text(data, theme, branch=True, dirty=True, mode=True)
    right = _right_text(data, theme)
    out = Text()
    out.append_text(left)
    if right.cell_len:
        if out.cell_len:
            out.append(_SEP, style=theme.get("muted") or None)
        out.append_text(right)
    return out


class StatusBar(Static):
    """Render a ``StatusBarData`` snapshot onto exactly one physical row."""

    _data: StatusBarData = StatusBarData(pwd="")
    _rendered = False

    DEFAULT_CSS = """
    StatusBar { height: 1; background: $panel; padding: 0 2; color: $text-muted; }
    """

    def update(self, data: StatusBarData) -> None:  # type: ignore[override]
        if self._rendered and data == self._data:
            return
        self._data = data
        self._rendered = True
        self.refresh(layout=False)

    def render(self) -> RenderableType:
        """Render the stored snapshot at the current width."""
        try:
            theme = theme_for_app(self.app)
        except RuntimeError:
            theme = get_theme()
        width = self.content_size.width or self.size.width
        return self._build_text(self._data, width, theme=theme)

    @staticmethod
    def _build_text(
        data: StatusBarData,
        width: int,
        *,
        theme: SakeTheme | None = None,
    ) -> Text:
        """Build the single-row status text fitting ``width`` when positive."""
        resolved = theme or get_theme()
        if width <= 0:
            return _full_text(data, resolved)
        if width < 84:
            return _narrow_text(data, resolved, width)
        attempts: tuple[dict[str, object], ...] = (
            {"branch": True, "dirty": True, "mode": True, "perm": True},
            {
                "branch": True,
                "dirty": True,
                "mode": True,
                "perm": True,
                "show_help": False,
            },
            {
                "branch": True,
                "dirty": True,
                "mode": True,
                "perm": True,
                "branch_limit": 12,
                "show_help": False,
            },
            {
                "branch": True,
                "dirty": False,
                "mode": True,
                "perm": True,
                "branch_limit": 8,
                "show_help": False,
            },
            {
                "branch": False,
                "dirty": False,
                "mode": True,
                "perm": True,
                "show_help": False,
            },
            {
                "branch": False,
                "dirty": False,
                "mode": False,
                "perm": True,
                "show_help": False,
                "show_stop": False,
            },
        )
        for attempt in attempts:
            candidate = _candidate(data, resolved, width, **attempt)  # type: ignore[arg-type]
            if candidate is not None:
                return candidate
        return _narrow_text(data, resolved, width)


__all__ = [
    "CONTEXT_WINDOW",
    "StatusBar",
    "StatusBarData",
    "UsageSummary",
    "_git_branch_cached",
    "_git_cache",
    "_git_info_cached",
    "_parse_git_status",
    "build_status_data",
    "format_context_bar",
    "format_cost",
    "format_cwd",
    "format_status_elapsed",
    "format_tokens",
    "resolve_context_window",
    "split_context_bar",
    "sum_usage",
    "summarize_usage",
]
