"""``/context`` — render the context-window usage panel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sake import config
from sake.provider.model_registry import lookup

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession

_BAR_WIDTH = 48
_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("system", "System prompt"),
    ("tools", "System tools"),
    ("memory", "Meta context"),
    ("goal", "Goal context"),
    ("user", "User messages"),
    ("assistant", "Assistant"),
    ("tool", "Tool results"),
    ("compaction", "Compaction"),
)


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _has_namespace_prefix(model: str, name: str) -> bool:
    prefix = f"{name}/"
    return len(model) > len(prefix) and model[: len(prefix)].lower() == prefix.lower()


def _profile_record(profile: str | None) -> Any | None:
    if not profile:
        return None
    try:
        auth = config.load_auth()
    except (OSError, ValueError, RuntimeError, AttributeError, TypeError):
        return None
    profiles = getattr(auth, "profiles", None)
    return profiles.get(profile) if isinstance(profiles, dict) else None


def resolve_context_window(
    model: str | None,
    profile: str | None = None,
) -> int | None:
    """Resolve context window: profile model map → profile default → registry → None."""
    prof = _profile_record(profile)
    if prof is not None:
        model_windows = getattr(prof, "model_windows", None)
        if model and isinstance(model_windows, dict):
            win = _positive_int(model_windows.get(model))
            if win is not None:
                return win
            if profile and _has_namespace_prefix(model, profile):
                win = _positive_int(model_windows.get(model[len(profile) + 1 :]))
                if win is not None:
                    return win
        prof_window = _positive_int(getattr(prof, "context_window", None))
        if prof_window is not None:
            return prof_window

    return _positive_int(lookup(model).context_window)


def _side_query_lines(runtime: AgentSession) -> list[str]:
    ledger = getattr(getattr(runtime, "run_state", None), "side_query_ledger", None)
    if ledger is None:
        return []
    total = ledger.total()
    if total.calls == 0:
        return []
    summary = (
        f"Side queries: {total.calls} calls"
        + (f", {total.failed} failed" if total.failed else "")
        + f"  ↑{total.prompt_tokens:,} in ↓{total.completion_tokens:,} out"
    )
    if (pct := ledger.cache_hit_pct()) is not None:
        summary += f" · {pct}% cached"
    lines = ["", summary]
    breakdown = ", ".join(
        f"{name}={stats.calls}" for name, stats in ledger.snapshot().items()
    )
    if breakdown:
        lines.append(f"   {breakdown}")
    return lines


def context_view(runtime: AgentSession) -> str:
    """Format the session's context usage as a per-category breakdown."""
    counts = runtime.context_token_breakdown()
    total_tokens = sum(counts.values())
    window = resolve_context_window(runtime.model, getattr(runtime, "profile", None))

    if window is None:
        lines = [
            (
                f"Context used        {total_tokens:,} tokens "
                "(window unknown — set with /provider window <profile> <size>)"
            ),
            "",
        ]
        for key, label in _CATEGORIES:
            tokens = counts.get(key, 0)
            if tokens == 0:
                continue
            share_of_used = (
                round(tokens / total_tokens * 100, 1) if total_tokens else 0.0
            )
            lines.append(f"   ● {label:<16} {tokens:>7,}  {share_of_used:>5}%")
        return "\n".join([*lines, *_side_query_lines(runtime)])

    def share(tokens: int) -> float:
        return round(tokens / window * 100, 1)

    pct = share(total_tokens)
    filled = min(_BAR_WIDTH, max(0, int(pct / 100 * _BAR_WIDTH)))
    bar = "█" * filled + "-" * (_BAR_WIDTH - filled)
    lines = [
        f"Context window      {total_tokens:,} / {window:,} ({pct}%)",
        "",
        f"  [{bar}]",
        "",
    ]
    for key, label in _CATEGORIES:
        tokens = counts.get(key, 0)
        if tokens == 0:
            continue
        lines.append(f"   ● {label:<16} {tokens:>7,}  {share(tokens):>5}%")
    free = max(0, window - total_tokens)
    lines.append(f"   ○ {'Free space':<16} {free:>7,}  {share(free):>5}%")
    return "\n".join([*lines, *_side_query_lines(runtime)])
