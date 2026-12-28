"""Single-row status bar widget and layout."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from rich.console import RenderableType
from rich.text import Text
from textual.geometry import Size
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

_GAP = "  "


def perm_badge_parts(
    permission_mode: str | None, theme: SakeTheme
) -> tuple[str, str] | None:
    """Return the ``(label, style)`` for a permission mode, if one is set."""
    if not permission_mode:
        return None
    mode = permission_mode.strip().lower()
    if mode == "auto":
        return "Auto", theme.style("teal")
    if mode == "plan":
        return "⏸ Plan", theme.style("yellow", bold=not theme.no_color)
    if mode == "ask":
        return "? Ask", theme.style("blue")
    if mode == "accept_edits":
        return "✎ Edits", theme.style("cyan")
    if mode == "ro":
        return "RO", theme.style("red", bold=not theme.no_color)
    return mode.upper(), theme.style("teal")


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


def _status_text(
    data: StatusBarData,
    theme: SakeTheme,
    *,
    branch_limit: int | None = None,
    branch: bool = True,
    dirty: bool = True,
    jobs: bool = True,
) -> Text:
    segments: list[Text] = []
    if branch and data.branch:
        name = (
            _truncate_plain(data.branch, branch_limit)
            if branch_limit is not None
            else data.branch
        )
        segment = Text(f"⎇ {name}", style=theme.get("branch") or "")
        if dirty and data.git_dirty:
            segment.append(" ● dirty", style=theme.get("yellow") or None)
        segments.append(segment)
    if jobs and data.bg_jobs > 0:
        segments.append(Text(f"⚙ {data.bg_jobs} bg", style=theme.get("cyan") or ""))
    ctx = _ctx_text(data, theme)
    if ctx.cell_len:
        segments.append(ctx)
    return Text(_GAP).join(segments)


class StatusBar(Static):
    """Right-hand end of the footer: branch, background jobs, context use."""

    _data: StatusBarData = StatusBarData(pwd="")
    _latest: StatusBarData = _data
    _rendered = False
    _custom_active = False

    DEFAULT_CSS = """
    StatusBar { width: auto; height: 1; color: $text-muted; }
    """

    def set_custom_active(self, active: bool) -> None:
        """Leave branch and context to the custom status line while it shows."""
        if self._custom_active != active:
            self._custom_active = active
            self.update(self._latest)

    def update(self, data: StatusBarData) -> None:  # type: ignore[override]
        self._latest = data
        if self._custom_active:
            data = replace(data, branch=None, ctx_used=None, ctx_pct=None)
        if self._rendered and data == self._data:
            return
        previous = self._build_text(self._data, 0).cell_len
        self._data = data
        self._rendered = True
        self.refresh(layout=self._build_text(data, 0).cell_len != previous)

    def get_content_width(self, container: Size, viewport: Size) -> int:
        """Take what the snapshot needs, leaving over half the row for hints."""
        limit = max(1, container.width * 2 // 5)
        return self._build_text(self._data, limit).cell_len

    def render(self) -> RenderableType:
        """Render the stored snapshot at the current width."""
        try:
            theme = theme_for_app(self.app)
        except RuntimeError:
            theme = get_theme()
        width = self.content_size.width
        return self._build_text(self._data, width, theme=theme) if width else Text()

    @staticmethod
    def _build_text(
        data: StatusBarData,
        width: int,
        *,
        theme: SakeTheme | None = None,
    ) -> Text:
        """Build the status text, dropping detail to fit ``width`` when positive."""
        resolved = theme or get_theme()
        full = _status_text(data, resolved)
        if width <= 0 or full.cell_len <= width:
            return full
        attempts: tuple[dict[str, Any], ...] = (
            {"branch_limit": 12},
            {"branch_limit": 8, "dirty": False},
            {"branch": False},
            {"branch": False, "jobs": False},
        )
        for attempt in attempts:
            candidate = _status_text(data, resolved, **attempt)
            if candidate.cell_len <= width:
                return candidate
        return Text()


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
    "perm_badge_parts",
    "resolve_context_window",
    "split_context_bar",
    "sum_usage",
    "summarize_usage",
]
