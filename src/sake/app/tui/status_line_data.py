"""The JSON a custom status line command reads on stdin.

Names and nesting follow Claude Code's status line input, so scripts written for
it keep working. Fields sake has no value for are left out, and what only sake
knows sits under ``sake``.
"""

from __future__ import annotations

from typing import Any

from sake import __version__
from sake.app.tui.statusbar_data import StatusBarData
from sake.provider.pricing import compute_usage_cost


def _last_call(runtime: Any) -> dict[str, int] | None:
    """Token counts of the latest model call, or ``None`` after a compaction."""
    for entry in reversed(runtime.record.tape.entries):
        if entry.kind_value == "compaction":
            return None
        usage = entry.payload.get("usage") if entry.kind_value == "usage" else None
        if isinstance(usage, dict):
            model = entry.payload.get("model") or runtime.model
            call = compute_usage_cost(model, usage)
            return {
                "input_tokens": call.uncached_prompt_tokens,
                "output_tokens": call.completion_tokens,
                "cache_creation_input_tokens": call.cache_write_tokens,
                "cache_read_input_tokens": call.cached_tokens,
            }
    return None


def build_payload(
    runtime: Any, data: StatusBarData, *, duration_s: float = 0.0
) -> dict[str, Any]:
    """Describe the session for a status line command."""
    meta = runtime.record.meta
    cwd = str(meta.cwd)
    call = _last_call(runtime)
    used = None if data.ctx_pct is None else min(100, round(data.ctx_pct))
    model = data.model or ""
    payload: dict[str, Any] = {
        "cwd": cwd,
        "session_id": meta.id,
        "session_name": meta.title,
        "transcript_path": str(runtime.record.path),
        "version": __version__,
        "model": {"id": model, "display_name": model.rsplit("/", 1)[-1]},
        "workspace": {
            "current_dir": cwd,
            "project_dir": str(runtime.workspace),
            "added_dirs": [],
        },
        "output_style": {"name": "default"},
        "cost": {
            "total_cost_usd": data.cost or 0,
            "total_duration_ms": round(duration_s * 1000),
        },
        "context_window": {
            "total_input_tokens": data.ctx_used or 0,
            "total_output_tokens": call["output_tokens"] if call else 0,
            "context_window_size": data.ctx_window,
            "used_percentage": used,
            "remaining_percentage": None if used is None else 100 - used,
            "current_usage": call,
        },
        "exceeds_200k_tokens": (data.ctx_used or 0) > 200_000,
        "thinking": {"enabled": data.reasoning is not None},
        "sake": {
            "provider": data.provider_label,
            "profile": data.profile,
            "permission_mode": data.permission_mode,
            "mode_badge": data.mode_badge,
            "turn_state": data.turn_state,
            "git_branch": data.branch,
            "git_dirty": data.git_dirty,
            "background_jobs": data.bg_jobs,
            "session_input_tokens": data.token_in or 0,
            "session_output_tokens": data.token_out or 0,
            "cache_hit_percentage": data.cache_hit_pct,
        },
    }
    if data.reasoning is not None:
        payload["effort"] = {"level": data.reasoning}
    return payload


__all__ = ["build_payload"]
