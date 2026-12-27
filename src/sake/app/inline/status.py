"""Width-responsive inline status line: honest snapshot data and a 2-row toolbar."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from prompt_toolkit.formatted_text import ANSI
from rich.cells import cell_len, chop_cells

from sake.app.commands.context import resolve_context_window
from sake.provider.model_registry import lookup, provider_label
from sake.provider.pricing import compute_usage_cost

WIDE_WIDTH = 80
_SEP, _WIDE_SEP = " · ", " │ "
_INTERRUPT_HINT = "Esc×2 interrupt"  # noqa: RUF001 - the documented hint text
_TURNS = frozenset({"user", "assistant", "usage"})
_SGR = {"dim": "2", "bold": "1", "accent": "36", "warn": "33", "err": "31"}
Row = list[tuple[str, str]]
Totals = tuple[int | None, int | None, int | None, float | None]


@dataclass(frozen=True)
class InlineStatusSnapshot:
    """Frozen status data for one inline toolbar repaint."""

    cwd: str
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
    run_state: str | None = None
    run_reason: str | None = None
    permission_mode: str | None = None


def _clip(text: str, width: int) -> str:
    if cell_len(text) <= width:
        return text
    if width <= 0:
        return ""
    return f"{chop_cells(text, width - 1)[0]}…" if width > 1 else "…"


def _plain(row: Row) -> str:
    return "".join(text for _, text in row)


def _fit(row: Row, width: int) -> Row:
    plain = _plain(row)
    return row if cell_len(plain) <= width else [("", _clip(plain, width))]


def _cost(cost: float) -> str:
    if cost >= 0.10:
        return f"${cost:.2f}"
    return f"${cost:.3f}" if cost >= 0.001 else "<$0.001"


def _tokens(count: int) -> str:
    if count < 1_000:
        return str(count)
    if count < 1_000_000:
        text = f"{count / 1000:.1f}"
        return f"{text[:-2]}k" if text.endswith(".0") else f"{text}k"
    return f"{count / 1_000_000:.1f}M"


def format_cwd_compact(cwd: str | Path, max_width: int) -> str:
    """Shorten a display path to ``max_width`` cells without losing the leaf."""
    pwd, home = str(cwd), str(Path.home())
    if pwd == home:
        pwd = "~"
    elif pwd.startswith(f"{home}/"):
        pwd = f"~{pwd[len(home) :]}"
    if max_width <= 0:
        return ""
    if cell_len(pwd) <= max_width:
        return pwd
    prefix = "~" if pwd.startswith("~/") else ""
    parts = [part for part in pwd[len(prefix) + 1 :].split("/") if part]
    for keep in range(len(parts) - 1, 0, -1):
        candidate = f"{prefix}/…/{'/'.join(parts[-keep:])}"
        if cell_len(candidate) <= max_width:
            return candidate
    return _clip(parts[-1] if parts else pwd, max_width)


@lru_cache(maxsize=64)
def _git_info(cwd: str, tick: int) -> tuple[str | None, bool]:
    del tick
    command = ["git", "-C", cwd, "status", "--porcelain=v2", "--branch"]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=0.5)
    except (OSError, subprocess.SubprocessError):
        return None, False
    if out.returncode != 0:
        return None, False
    lines = out.stdout.splitlines()
    head = next(
        (line[14:].strip() for line in lines if line[:14] == "# branch.head "), ""
    )
    branch = None if head in ("", "(detached)") else head
    return branch, any(line and not line.startswith("#") for line in lines)


def current_git_branch(cwd: str | Path) -> str | None:
    """Return the active git branch for ``cwd``, or ``None`` if unavailable."""
    return _git_info(str(cwd), int(time.monotonic() // 5))[0]


def _kind(entry: Any) -> str:
    return str(getattr(entry, "kind_value", getattr(entry, "kind", "")))


def _usage(tape: Any, model: str | None) -> Totals:
    entries = [e for e in getattr(tape, "entries", None) or () if _kind(e) == "usage"]
    token_in = token_out = cached = total = 0.0
    for entry in entries:
        payload = getattr(entry, "payload", None) or {}
        price = compute_usage_cost(
            payload.get("model") or model, payload.get("usage") or {}
        )
        token_in += price.prompt_tokens
        token_out += price.completion_tokens
        cached += price.cached_tokens
        total += price.total_cost_usd
    if not entries:
        return None, None, None, None
    hit = round(cached / token_in * 100) if token_in > 0 and cached > 0 else None
    return int(token_in), int(token_out), hit, total if total > 0 else None


def build_inline_status(
    runtime: Any,
    *,
    host: Any = None,
    active_session_id: str | None = None,
) -> InlineStatusSnapshot:
    """Project an agent runtime into one honest, width-agnostic status snapshot."""
    record = getattr(runtime, "record", None)
    cwd = str(getattr(getattr(record, "meta", None), "cwd", "") or Path.cwd())
    profile, model = getattr(runtime, "profile", None), getattr(runtime, "model", None)
    tape, window = getattr(record, "tape", None), resolve_context_window(model, profile)

    ctx_used: int | None = 0
    ctx_pct: float | None = 0.0 if window else None
    if any(_kind(entry) in _TURNS for entry in getattr(tape, "entries", None) or ()):
        counter = getattr(runtime, "estimate_context_tokens", None)
        ctx_used = max(0, cast(int, counter())) if callable(counter) else 0
        ctx_pct = round(min(ctx_used / window * 100, 999.9), 1) if window else None

    run_state = run_reason = None
    if host is not None and active_session_id is not None:
        snap = host.snapshot(active_session_id)
        state = str(getattr(getattr(snap, "status", None), "value", ""))
        if state not in ("", "idle", "completed"):
            run_state, run_reason = state, getattr(snap, "reason", None)

    try:
        level = runtime.effective_reasoning()
    except (AttributeError, TypeError, ValueError):
        level = None
    raw = level.value if isinstance(level, Enum) else level
    info = lookup(model)
    meta = getattr(getattr(runtime, "provider", None), "METADATA", None)
    token_in, token_out, cache_hit_pct, cost = _usage(tape, model)
    branch, dirty = _git_info(cwd, int(time.monotonic() // 5))
    return InlineStatusSnapshot(
        cwd=cwd,
        branch=branch,
        git_dirty=dirty,
        profile=profile,
        model=model,
        provider_label=info.provider_label
        or provider_label(info.provider_kind)
        or provider_label(getattr(meta, "name", None)),
        reasoning=raw.lower()
        if isinstance(raw, str) and raw.lower() != "none"
        else None,
        ctx_used=ctx_used,
        ctx_pct=ctx_pct,
        ctx_window=window,
        token_in=token_in,
        token_out=token_out,
        cache_hit_pct=cache_hit_pct,
        cost=cost,
        run_state=run_state,
        run_reason=run_reason,
        permission_mode=getattr(runtime, "effective_permission_mode", None),
    )


def _model_row(snapshot: InlineStatusSnapshot) -> Row:
    model = snapshot.model
    if not model:
        return []
    label = snapshot.profile or snapshot.provider_label
    row: Row = []
    if label:
        wrap = "[]" if snapshot.profile else "()"
        row.append(("dim", f"{wrap[0]}{label}{wrap[1]} "))
        if model.lower().startswith(f"{label.lower()}/"):
            model = model[len(label) + 1 :]
    row.append(("bold", model))
    if snapshot.reasoning:
        row += [("dim", _SEP), ("accent", snapshot.reasoning)]
    return row


def _metric_row(snapshot: InlineStatusSnapshot, width: int) -> Row:
    wide = width >= WIDE_WIDTH
    sep = _WIDE_SEP if wide else _SEP
    row: Row = []
    if snapshot.permission_mode:
        row += [("accent", snapshot.permission_mode), ("dim", sep)]
    if snapshot.ctx_pct is not None and snapshot.ctx_used != 0:
        pct = snapshot.ctx_pct
        tone = "err" if pct >= 90 else "warn" if pct >= 70 else "dim"
        filled = round(max(0.0, min(100.0, pct)) / 100 * 8)
        bar = f"{'█' * filled}{'░' * (8 - filled)}"
        row += [
            ("dim", f"ctx [{bar}]" if wide else "ctx"),
            (tone, f" {pct:.1f}%" if 0 < pct < 10 and pct % 1 else f" {round(pct)}%"),
        ]
        if snapshot.ctx_window:
            used = "" if snapshot.ctx_used is None else _tokens(snapshot.ctx_used)
            row.append(("dim", f" ({used}/{_tokens(snapshot.ctx_window)})"))
    elif snapshot.ctx_used is not None:
        row.append(("dim", f"ctx {_tokens(snapshot.ctx_used)}"))
    tokens = [f"↑{_tokens(snapshot.token_in)}"] if snapshot.token_in is not None else []
    if snapshot.token_out is not None:
        tokens.append(f"↓{_tokens(snapshot.token_out)}")
    if tokens:
        row += ([("dim", sep)] if row else []) + [("dim", " ".join(tokens))]
    if snapshot.cost:
        row += ([("dim", sep)] if row else []) + [("dim", _cost(snapshot.cost))]
    return row


def _rows(snapshot: InlineStatusSnapshot, width: int) -> tuple[Row, Row]:
    wide = width >= WIDE_WIDTH
    model = _model_row(snapshot)
    model_width = cell_len(_plain(model))
    suffix = ""
    if snapshot.branch:
        suffix = f" ({snapshot.branch}{'*' if snapshot.git_dirty else ''})"

    if wide:
        room = width - model_width - (1 if model else 0) - cell_len(suffix)
        cwd = format_cwd_compact(snapshot.cwd, room) if room > 0 else ""
        top: Row = [("dim", f"{cwd}{suffix}")] if cwd else []
        pad = width - cell_len(_plain(top)) - model_width
        top = (
            [*top, ("dim", " " * pad), *model]
            if model and pad >= 1
            else _fit(top, width)
        )
    else:
        leaf = format_cwd_compact(snapshot.cwd, 10_000).rsplit("/", 1)[-1]
        room = width - model_width - len(_SEP)
        suffix = suffix if cell_len(leaf) + cell_len(suffix) <= room else ""
        leaf = _clip(leaf, room - cell_len(suffix))
        head: Row = [("dim", f"{leaf}{suffix}")] if leaf else []
        top = _fit([*head, ("dim", _SEP), *model] if head else model, width)

    bottom = _metric_row(snapshot, width)
    if not wide:
        return top, _fit(bottom, width)
    hint = (
        _INTERRUPT_HINT
        if snapshot.run_state in ("running", "waiting")
        else "/model · /help"
    )
    pad = width - cell_len(_plain(bottom)) - cell_len(hint)
    bottom = (
        [*bottom, ("dim", " " * pad), ("dim", hint)]
        if pad >= 1
        else _fit(bottom, width)
    )
    return top, bottom


def render_toolbar_text(snapshot: InlineStatusSnapshot, width: int) -> str:
    """Render the two-row toolbar as plain text for the active width."""
    return "\n".join(_plain(row) for row in _rows(snapshot, width))


def render_toolbar_ansi(snapshot: InlineStatusSnapshot, width: int) -> ANSI:
    """Render the same two-row toolbar as styled prompt-toolkit ``ANSI``."""
    return ANSI(
        "\n".join(
            "".join(f"\x1b[{_SGR[s]}m{text}\x1b[0m" if s else text for s, text in row)
            for row in _rows(snapshot, width)
        )
    )


__all__ = [
    "InlineStatusSnapshot",
    "build_inline_status",
    "current_git_branch",
    "format_cwd_compact",
    "render_toolbar_ansi",
    "render_toolbar_text",
]
