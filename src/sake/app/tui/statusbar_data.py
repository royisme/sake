"""Status bar snapshots built from session and workspace telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sake.app.tui.statusbar_format import (
    _git_branch_cached,
    _git_cache,
    _git_info_cached,
    _parse_git_status,
    format_cwd,
    has_session_turns,
    resolve_context_window,
    summarize_usage,
)
from sake.provider.model_registry import lookup, provider_label

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession

__all__ = [
    "StatusBarData",
    "_git_branch_cached",
    "_git_cache",
    "_git_info_cached",
    "_parse_git_status",
    "build_status_data",
]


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
    permission_mode: str | None = None
    turn_state: str = "idle"
    state_elapsed_s: float | None = None
    error_count: int = 0
    bg_jobs: int = 0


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


def _runtime_permission_mode(runtime: Any) -> str | None:
    fn = getattr(runtime, "get_effective_permission_mode", None)
    if callable(fn):
        val = fn()
        return str(val) if val else None
    raw = getattr(runtime, "effective_permission_mode", None)
    return raw if isinstance(raw, str) and raw else None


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
        ctx_used = None
        ctx_pct = None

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
        permission_mode=_runtime_permission_mode(runtime),
        turn_state=turn_state,
        state_elapsed_s=state_elapsed_s,
        error_count=error_count,
        bg_jobs=bg_jobs,
    )
