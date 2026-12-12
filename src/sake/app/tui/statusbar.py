"""Single-row SPEC status bar: data carrier, pure widget, and builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich.cells import cell_len
from rich.console import RenderableType
from rich.text import Text
from textual.widgets import Static

from sake.app.tui.statusbar_format import (
    CONTEXT_WINDOW,
    UsageSummary,
    _git_branch_cached,
    _git_cache,
    _git_info_cached,
    _parse_git_status,
    cwd_leaf,
    format_context_bar,
    format_cost,
    format_cwd,
    format_pct,
    format_status_elapsed,
    format_tokens,
    has_session_turns,
    resolve_context_window,
    shorten_cwd,
    split_context_bar,
    sum_usage,
    summarize_usage,
)
from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app
from sake.provider.model_registry import lookup, provider_label

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession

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


@dataclass(frozen=True)
class StatusBarData:
    """Pure frozen contract between the runtime builder and the status widget."""

    pwd: str
    branch: str | None = None
    git_dirty: bool = False
    profile: str | None = None
    model: str | None = None
    provider_label: str | None = None
    reasoning: str | None = None
    ctx_used: int | None = None
    ctx_pct: float | None = None
    ctx_window: int | None = None
    token_in: int | None = None
    token_out: int | None = None
    cache_hit_pct: int | None = None
    cost: float | None = None
    auto_compact: bool = False
    run_state: str | None = None
    run_reason: str | None = None
    mode_badge: str | None = None
    turn_state: str = "idle"
    state_elapsed_s: float | None = None
    error_count: int = 0
    bg_jobs: int = 0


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


def _ctx_pct(data: StatusBarData) -> float | None:
    if data.ctx_pct is not None:
        return float(data.ctx_pct)
    if data.ctx_used is not None and data.ctx_window not in (None, 0):
        return data.ctx_used / data.ctx_window * 100.0
    return None


def _left_text(
    data: StatusBarData,
    theme: SakeTheme,
    pwd_text: str,
    *,
    branch: bool,
    dirty: bool,
    mode: bool,
) -> Text:
    out = _badge_text(data, theme)
    if pwd_text:
        out.append(_SEP, style=theme.get("muted") or None)
        out.append(pwd_text, style=theme.get("fg2") or None)
    if branch and data.branch:
        out.append(f" ⎇ {data.branch}", style=theme.get("branch") or None)
    if dirty and data.git_dirty:
        out.append(" ● dirty", style=theme.get("yellow") or None)
    if mode and data.mode_badge:
        out.append(f" {data.mode_badge}", style=theme.get("teal") or None)
    if data.bg_jobs > 0:
        out.append(f" ⚙ {data.bg_jobs} bg", style=theme.get("cyan") or None)
    return out


def _right_text(
    data: StatusBarData, theme: SakeTheme, *, tokens: bool, bar: bool = True
) -> Text:
    out = Text()
    pct = _ctx_pct(data)
    warn = pct is not None and pct >= theme.context_warn_threshold * 100.0
    ratio_color = theme.get("yellow") or None if warn else theme.get("fg2") or None
    if pct is not None:
        out.append("ctx ", style=theme.get("muted") or None)
        if bar:
            filled, empty = split_context_bar(pct)
            fill_color = (
                (theme.get("yellow") or None) if warn else (theme.get("blue") or None)
            )
            out.append(filled, style=fill_color)
            empty_color = (
                (theme.get("yellow") or None)
                if warn
                else (theme.get("scroll_thumb") or None)
            )
            out.append(empty, style=empty_color)
            out.append(" ")
        ratio = format_pct(pct)
        if data.ctx_used is not None and data.ctx_window is not None:
            ratio = f"{format_tokens(data.ctx_used)} / {format_tokens(data.ctx_window)}"
        out.append(ratio, style=ratio_color)
    elif data.ctx_used is not None:
        out.append("ctx ", style=theme.get("muted") or None)
        out.append(format_tokens(data.ctx_used), style=ratio_color)
    if tokens and (data.token_in is not None or data.token_out is not None):
        parts: list[str] = []
        if data.token_in is not None:
            parts.append(f"↑{format_tokens(data.token_in)}")
        if data.token_out is not None:
            parts.append(f"↓{format_tokens(data.token_out)}")
        if parts:
            if out.cell_len:
                out.append(_SEP, style=theme.get("muted") or None)
            out.append(" ".join(parts), style=theme.get("muted") or None)
    return out


def _candidate(
    data: StatusBarData,
    theme: SakeTheme,
    width: int,
    *,
    branch: bool,
    dirty: bool,
    mode: bool,
    tokens: bool,
    leaf_only: bool = False,
) -> Text | None:
    right_probe = _right_text(data, theme, tokens=tokens)
    left_probe = _left_text(data, theme, "", branch=branch, dirty=dirty, mode=mode)
    gap = 2 if right_probe.cell_len else 0
    budget = width - left_probe.cell_len - right_probe.cell_len - gap
    leaf = cwd_leaf(data.pwd) if data.pwd else ""
    if data.pwd and budget < max(1, cell_len(leaf)) and not leaf_only:
        return None
    pwd_text = shorten_cwd(data.pwd, budget) if data.pwd and budget > 0 else ""
    if leaf_only and data.pwd and budget > 0:
        pwd_text = leaf if cell_len(leaf) <= budget else _truncate_plain(leaf, budget)
    left = _left_text(data, theme, pwd_text, branch=branch, dirty=dirty, mode=mode)
    if not right_probe.cell_len:
        return left if left.cell_len <= width else None
    total = left.cell_len + gap + right_probe.cell_len
    if total > width:
        return None
    out = Text()
    out.append_text(left)
    out.append(" " * (width - left.cell_len - right_probe.cell_len))
    out.append_text(right_probe)
    return out


def _narrow_text(data: StatusBarData, theme: SakeTheme, width: int) -> Text:
    badge = _badge_text(data, theme, short=True)
    pct = _ctx_pct(data)
    threshold_pct = theme.context_warn_threshold * 100.0
    ctx_color = (
        (theme.get("yellow") or None)
        if pct is not None and pct >= threshold_pct
        else (theme.get("fg2") or None)
    )
    leaf = cwd_leaf(data.pwd) if data.pwd else ""
    out = Text()
    out.append_text(badge)
    if leaf:
        out.append("  ")
        out.append(leaf, style=theme.get("fg2") or None)
    if pct is not None:
        out.append("  ")
        out.append("ctx ", style=theme.get("muted") or None)
        out.append(format_pct(pct), style=ctx_color)
    elif data.ctx_used is not None:
        out.append("  ")
        out.append("ctx ", style=theme.get("muted") or None)
        out.append(format_tokens(data.ctx_used), style=theme.get("fg2") or None)
    if out.cell_len <= width:
        return out
    badge_only = Text()
    badge_only.append_text(badge)
    if pct is not None:
        probe = Text()
        probe.append_text(badge_only)
        probe.append("  ctx ")
        probe.append(format_pct(pct))
        if probe.cell_len <= width:
            result = Text()
            result.append_text(badge_only)
            result.append("  ")
            result.append("ctx ", style=theme.get("muted") or None)
            result.append(format_pct(pct), style=ctx_color)
            return result
    if badge_only.cell_len <= width:
        return badge_only
    glyph = _badge_parts(data, theme)[0]
    span_style = badge_only.spans[0].style if badge_only.spans else ""
    return Text(_truncate_plain(glyph, width), style=span_style or "")


def _truncate_plain(text: str, max_width: int) -> str:
    if max_width <= 0:
        return ""
    if cell_len(text) <= max_width:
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


def _full_text(data: StatusBarData, theme: SakeTheme) -> Text:
    left = _left_text(data, theme, data.pwd, branch=True, dirty=True, mode=True)
    right = _right_text(data, theme, tokens=True)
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
            theme = get_theme("dark")
        return self._build_text(self._data, self.size.width, theme=theme)

    @staticmethod
    def _build_text(
        data: StatusBarData,
        width: int,
        *,
        theme: SakeTheme | None = None,
    ) -> Text:
        """Build the single-row status text fitting ``width`` when positive."""
        resolved = theme or get_theme("dark")
        if width <= 0:
            return _full_text(data, resolved)
        if width < 84:
            return _narrow_text(data, resolved, width)
        tiers: list[dict[str, bool]] = [
            {"branch": True, "dirty": True, "mode": True, "tokens": True},
            {"branch": True, "dirty": True, "mode": True, "tokens": False},
            {"branch": True, "dirty": False, "mode": True, "tokens": False},
            {"branch": False, "dirty": False, "mode": False, "tokens": False},
        ]
        if width < 100:
            tiers = tiers[1:]
        for tier in tiers:
            candidate = _candidate(data, resolved, width, **tier)
            if candidate is not None:
                return candidate
        if width >= 100:
            leaf_candidate = _candidate(
                data, resolved, width, **tiers[-1], leaf_only=True
            )
            if leaf_candidate is not None:
                return leaf_candidate
        return _narrow_text(data, resolved, width)


def _runtime_reasoning(runtime: Any) -> str | None:
    fn = getattr(runtime, "effective_reasoning", None)
    if not callable(fn):
        return None
    try:
        level = fn()
    except (AttributeError, TypeError, ValueError):
        return None
    raw = getattr(level, "value", level)
    text = raw.lower() if isinstance(raw, str) else None
    return text if text and text != "none" else None


def _has_auto_compact(runtime: Any) -> bool:
    cfg = getattr(getattr(runtime, "session", None), "config", None)
    if cfg is None:
        return False
    fraction = getattr(cfg, "compact_policy", None)
    fraction = getattr(fraction, "compact_at_context_fraction", None)
    if (
        isinstance(fraction, (int, float))
        and not isinstance(fraction, bool)
        and fraction > 0
    ):
        return True
    idle_tokens = getattr(cfg, "idle_compact_at_tokens", 0)
    return (
        isinstance(idle_tokens, int)
        and not isinstance(idle_tokens, bool)
        and idle_tokens > 0
    )


def _runtime_mode_badge(runtime: Any, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    active = getattr(getattr(runtime, "run_state", None), "compose_active", False)
    return "COMPOSE" if active else None


def build_status_data(
    runtime: AgentSession,
    *,
    host: object | None = None,
    active_session_id: str | None = None,
    mode_badge: str | None = None,
    turn_state: str = "idle",
    state_elapsed_s: float | None = None,
    error_count: int = 0,
) -> StatusBarData:
    """Build a ``StatusBarData`` snapshot from an ``AgentSession``."""
    cwd = runtime.record.meta.cwd
    branch, git_dirty = _git_info_cached(str(cwd))
    profile = getattr(runtime, "profile", None)
    model = getattr(runtime, "model", None)
    tape = runtime.record.tape

    ctx_window = resolve_context_window(model, profile)
    if has_session_turns(tape):
        ctx_used = max(0, int(runtime.estimate_context_tokens()))
        ctx_pct = (
            round(min(ctx_used / ctx_window * 100, 999.9), 1) if ctx_window else None
        )
    else:
        ctx_used = 0
        ctx_pct = 0.0 if ctx_window is not None and ctx_window > 0 else None

    usage = summarize_usage(tape, model=model)

    info = lookup(model)
    label = info.provider_label
    if label is None and info.provider_kind is not None:
        label = provider_label(info.provider_kind)
    provider = getattr(runtime, "provider", None)
    if label is None and provider is not None:
        meta = getattr(provider, "METADATA", None)
        label = provider_label(getattr(meta, "name", None)) if meta else None

    run_state: str | None = None
    run_reason: str | None = None
    if host is not None and active_session_id is not None:
        snap = host.snapshot(active_session_id)  # type: ignore[attr-defined]
        status_value = getattr(snap.status, "value", str(snap.status))
        if status_value not in ("idle", "completed"):
            run_state = status_value
            run_reason = snap.reason

    bg_fn = getattr(getattr(runtime, "job_manager", None), "active_count", None)
    raw_bg = bg_fn() if callable(bg_fn) else 0
    bg_jobs = raw_bg if isinstance(raw_bg, int) else 0
    return StatusBarData(
        pwd=format_cwd(cwd),
        branch=branch,
        git_dirty=git_dirty,
        profile=profile,
        model=model,
        provider_label=label,
        reasoning=_runtime_reasoning(runtime),
        ctx_used=ctx_used,
        ctx_pct=ctx_pct,
        ctx_window=ctx_window,
        token_in=usage.token_in,
        token_out=usage.token_out,
        cache_hit_pct=usage.cache_hit_pct,
        cost=usage.cost,
        auto_compact=_has_auto_compact(runtime),
        run_state=run_state,
        run_reason=run_reason,
        mode_badge=_runtime_mode_badge(runtime, mode_badge),
        turn_state=turn_state,
        state_elapsed_s=state_elapsed_s,
        error_count=error_count,
        bg_jobs=bg_jobs,
    )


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
