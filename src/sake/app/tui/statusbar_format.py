"""Pure formatting, window resolution, and tape telemetry helpers for the status bar."""

from __future__ import annotations

import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.cells import cell_len

from sake.app.commands.context import resolve_context_window
from sake.provider.pricing import compute_usage_cost

CONTEXT_WINDOW = 200_000

_TURN_KINDS = frozenset({"user", "assistant", "usage"})
_GIT_CACHE_TTL = 5.0
_GIT_CACHE_MAX = 16
_git_cache: dict[str, tuple[float, str | None, bool]] = {}


def _parse_git_status(stdout: str) -> tuple[str | None, bool]:
    branch: str | None = None
    dirty = False
    for line in stdout.splitlines():
        if line.startswith("# branch.head "):
            head = line[len("# branch.head ") :].strip()
            branch = "HEAD" if head == "(detached)" else (head or None)
        elif line and not line.startswith("#"):
            dirty = True
    return branch, dirty


def _git_info_cached(cwd: str) -> tuple[str | None, bool]:
    now = time.monotonic()
    cached = _git_cache.get(cwd)
    if cached is not None and (now - cached[0]) < _GIT_CACHE_TTL:
        return cached[1], cached[2]
    try:
        out = subprocess.run(
            ["git", "-C", cwd, "status", "--porcelain=v2", "--branch"],
            capture_output=True,
            text=True,
            timeout=0.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, False
    result = _parse_git_status(out.stdout) if out.returncode == 0 else (None, False)
    if len(_git_cache) >= _GIT_CACHE_MAX:
        _git_cache.clear()
    _git_cache[cwd] = (now, result[0], result[1])
    return result


def _git_branch_cached(cwd: str) -> str | None:
    return _git_info_cached(cwd)[0]


@dataclass(frozen=True)
class UsageSummary:
    """Cumulative session token, KV-cache, and cost totals."""

    token_in: int | None = None
    token_out: int | None = None
    cached_read_tokens: int = 0
    cache_hit_pct: int | None = None
    cost: float | None = None


def _entry_kind_value(entry: Any) -> str:
    kind_val = getattr(entry, "kind_value", None)
    if isinstance(kind_val, str):
        return kind_val
    kind = getattr(entry, "kind", "")
    return getattr(kind, "value", str(kind))


def _positive_finite_float(value: object) -> float | None:

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val > 0 else None


def _starts_with_namespace(model: str, name: str) -> bool:
    prefix = f"{name}/"
    return len(model) > len(prefix) and model[: len(prefix)].lower() == prefix.lower()


def has_session_turns(tape: Any) -> bool:
    """Return True once the tape contains any user, assistant, or usage entry."""
    entries = getattr(tape, "entries", None) or ()
    return any(_entry_kind_value(entry) in _TURN_KINDS for entry in entries)


def summarize_usage(tape: Any, *, model: str | None = None) -> UsageSummary:
    """Sum cumulative tokens, KV-cache hits, and USD cost across all USAGE entries."""
    token_in = 0
    token_out = 0
    cached_read = 0
    total_cost = 0.0
    seen_any = False

    for entry in getattr(tape, "entries", None) or ():
        if _entry_kind_value(entry) != "usage":
            continue
        payload = getattr(entry, "payload", None) or {}
        raw_usage = payload.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        entry_model = payload.get("model")
        resolved_model = (
            entry_model if isinstance(entry_model, str) and entry_model else model
        )
        breakdown = compute_usage_cost(resolved_model, usage)
        token_in += breakdown.prompt_tokens
        token_out += breakdown.completion_tokens
        cached_read += breakdown.cached_tokens
        entry_cost = breakdown.total_cost_usd
        if entry_cost <= 0.0:
            explicit_cost = _positive_finite_float(usage.get("cost"))
            if explicit_cost is not None:
                entry_cost = explicit_cost
        total_cost += entry_cost
        seen_any = True

    if not seen_any:
        return UsageSummary()

    cache_hit_pct: int | None = None
    if token_in > 0 and cached_read > 0:
        cache_hit_pct = max(0, min(100, round(cached_read / token_in * 100)))

    return UsageSummary(
        token_in=token_in,
        token_out=token_out,
        cached_read_tokens=cached_read,
        cache_hit_pct=cache_hit_pct,
        cost=total_cost if total_cost > 0 else None,
    )


def sum_usage(tape: Any) -> tuple[int | None, int | None]:
    """Sum cumulative input/output tokens across the session's USAGE entries."""
    summary = summarize_usage(tape)
    return summary.token_in, summary.token_out


def format_cwd(cwd: str | Path) -> str:
    """Replace a ``$HOME`` prefix with ``~``."""
    path = Path(cwd)
    home = Path.home()
    try:
        rel = path.relative_to(home)
    except ValueError:
        return str(path)
    return "~" if rel == Path() else f"~/{rel}"


def _cwd_parts(pwd: str) -> tuple[str, list[str]]:
    if pwd.startswith("~/"):
        return "~", [part for part in pwd[2:].split("/") if part]
    if pwd.startswith("/"):
        return "", [part for part in pwd[1:].split("/") if part]
    return "", [part for part in pwd.split("/") if part]


def cwd_leaf(pwd: str) -> str:
    """Return the final path component of a display path."""
    _, parts = _cwd_parts(pwd)
    return parts[-1] if parts else pwd


def _truncate_cells(text: str, max_width: int) -> str:
    if max_width <= 0:
        return ""
    if cell_len(text) <= max_width:
        return text
    if max_width == 1:
        return "…"
    budget = max_width - 1
    out: list[str] = []
    used = 0
    for ch in text:
        width = cell_len(ch)
        if used + width > budget:
            break
        out.append(ch)
        used += width
    return "".join(out) + "…"


def shorten_cwd(pwd: str, max_width: int) -> str:
    """Shorten a display path to fit ``max_width`` cells while preserving the leaf."""
    if max_width <= 0:
        return ""
    if cell_len(pwd) <= max_width:
        return pwd
    anchor, parts = _cwd_parts(pwd)
    if len(parts) >= 2:
        prefix = f"{anchor}/…" if anchor else ("/…" if pwd.startswith("/") else "…")
        for keep in range(len(parts) - 1, 0, -1):
            candidate = f"{prefix}/{'/'.join(parts[-keep:])}"
            if cell_len(candidate) <= max_width:
                return candidate
    if parts and cell_len(parts[-1]) <= max_width:
        return parts[-1]
    return _truncate_cells(pwd, max_width)


def format_tokens(n: int) -> str:
    """Format a token count compactly (e.g. ``842``, ``9.2k``, ``14.2k``, ``200k``)."""
    if n < 1_000:
        return str(n)
    if n < 10_000:
        return f"{n / 1000:.1f}k"
    if n < 100_000:
        formatted = f"{n / 1000:.1f}"
        return f"{formatted[:-2]}k" if formatted.endswith(".0") else f"{formatted}k"
    if n < 1_000_000:
        return f"{round(n / 1000)}k"
    if n < 10_000_000:
        return f"{n / 1_000_000:.1f}M"
    return f"{round(n / 1_000_000)}M"


def format_pct(pct: float) -> str:
    """Format a percentage compactly without hiding small non-zero values."""
    if pct == 0:
        return "0%"
    if pct < 10 and pct != int(pct):
        return f"{pct:.1f}%"
    return f"{round(pct)}%"


def format_cost(cost: float) -> str:
    """Format a positive USD cost without ever displaying ``$0.000``."""
    if cost >= 0.10:
        return f"${cost:.2f}"
    if cost >= 0.001:
        return f"${cost:.3f}"
    return "<$0.001"


def split_context_bar(pct: float, cells: int = 10) -> tuple[str, str]:
    """Split a context bar into ``(filled, empty)`` glyph runs."""
    if cells <= 0:
        return "", ""
    clamped = max(0.0, min(100.0, pct))
    filled = round(clamped / 100.0 * cells)
    filled = max(0, min(cells, filled))
    return "▰" * filled, "▱" * (cells - filled)


def format_context_bar(pct: float, cells: int = 10) -> str:
    """Render a compact 10-cell context bar like ``▰▱▱▱▱▱▱▱▱▱``."""
    filled, empty = split_context_bar(pct, cells)
    return filled + empty


def format_status_elapsed(elapsed_s: float | None) -> str:
    """Format a compact elapsed duration such as ``2.1s`` or ``1m05s``."""
    if elapsed_s is None or elapsed_s < 0:
        return ""
    if elapsed_s < 60:
        return f"{elapsed_s:.1f}s"
    total = round(elapsed_s)
    if total < 3600:
        minutes, seconds = divmod(total, 60)
        return f"{minutes}m{seconds:02d}s"
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s"


def format_model_parts(
    model: str | None,
    *,
    profile: str | None = None,
    provider_label: str | None = None,
    reasoning: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(prefix, display_model, reasoning_tag)`` without prefix duplication."""
    if not model:
        return None, None, None

    display_model = model
    prefix: str | None = None
    if profile and _starts_with_namespace(model, profile):
        prefix = f"[{profile}]"
        display_model = model[len(profile) + 1 :]
    elif provider_label:
        prefix = f"({provider_label})"
        if _starts_with_namespace(model, provider_label):
            display_model = model[len(provider_label) + 1 :]
    elif profile:
        prefix = f"[{profile}]"

    cleaned_reasoning = reasoning.strip().lower() if isinstance(reasoning, str) else ""
    reasoning_tag = (
        cleaned_reasoning if cleaned_reasoning and cleaned_reasoning != "none" else None
    )
    return prefix, display_model, reasoning_tag


def format_ctx_label(
    *,
    ctx_used: int | None,
    ctx_pct: float | None,
    ctx_window: int | None,
    auto_compact: bool,
    show_bar: bool,
    show_ratio: bool,
    show_compact_soon: bool,
) -> str | None:
    """Format the Row 2 context gauge text for the active width tier."""
    if ctx_pct is not None:
        parts = ["ctx"]
        if show_bar:
            parts.append(format_context_bar(ctx_pct))
        parts.append(format_pct(ctx_pct))
        label = " ".join(parts)
        if show_ratio and ctx_window is not None:
            win = format_tokens(ctx_window)
            if ctx_used is not None:
                label += f" ({format_tokens(ctx_used)}/{win})"
            else:
                label += f" (/{win})"
        if show_compact_soon and auto_compact and ctx_pct >= 80:
            label += " · compact soon"
        return label
    if ctx_used is not None:
        return f"ctx {format_tokens(ctx_used)}" if ctx_used > 0 else "ctx 0"
    return None


def format_tokens_label(
    *,
    token_in: int | None,
    token_out: int | None,
    cache_hit_pct: int | None,
    include_cache: bool,
) -> str | None:
    """Format the Row 2 token and optional KV-cache telemetry text."""
    parts: list[str] = []
    if token_in is not None:
        parts.append(f"↑{format_tokens(token_in)}")
    if token_out is not None:
        parts.append(f"↓{format_tokens(token_out)}")
    if not parts:
        return None
    text = " ".join(parts)
    if include_cache and cache_hit_pct is not None and cache_hit_pct > 0:
        text += f" · {cache_hit_pct}% cached"
    return text


__all__ = [
    "CONTEXT_WINDOW",
    "UsageSummary",
    "cwd_leaf",
    "format_context_bar",
    "format_cost",
    "format_ctx_label",
    "format_cwd",
    "format_model_parts",
    "format_pct",
    "format_status_elapsed",
    "format_tokens",
    "format_tokens_label",
    "has_session_turns",
    "resolve_context_window",
    "shorten_cwd",
    "split_context_bar",
    "sum_usage",
    "summarize_usage",
]
