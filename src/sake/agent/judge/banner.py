"""G5 — CLI banner rendering for goal-judge verdicts.

One-line verdict summaries for front-end sinks. A CLI/TUI subscriber
to the ``goal.verdict`` RuntimeEvent calls ``render_verdict_banner`` to
print a coloured (when ANSI is available) one-liner per verdict shape.

Kept in the judge package (not the TUI) so the headless CLI and tests
can use it without dragging in TUI deps. The banner intentionally
truncates the reason to one terminal line.
"""

from __future__ import annotations

from sake.agent.judge.service import Verdict

# Verdict shape → label + ANSI colour. Colours follow the same palette
# MiMo uses for the sidebar dot status (success/warning/error/muted).
_SHAPES = {
    "satisfied": ("met", "\033[32m"),  # green
    "impossible": ("impossible", "\033[31m"),  # red
    "capped": ("cap reached", "\033[33m"),  # yellow
    "judge_error": ("error (stopped)", "\033[90m"),  # muted grey
    "not_met": ("not met", "\033[33m"),  # yellow
}
_ANSI_RESET = "\033[0m"
_BANNER_PREFIX = "[goal]"
_REASON_MAX = 160


def verdict_shape(verdict: Verdict, *, capped: bool = False) -> str:
    """Classify a verdict into one of the banner shapes.

    Order matters: ``judge_failed`` is checked before ``ok`` because a
    legacy fail-open verdict may have ``ok=True`` but should render
    as an error, not a success. ``capped`` is the MAX_GOAL_REACT safety-
    valve marker; it's checked before ``ok=False`` so the user sees
    "cap reached" rather than another "not met" round.
    """
    if verdict.judge_failed:
        return "judge_error"
    if capped:
        return "capped"
    if verdict.impossible:
        return "impossible"
    if verdict.ok:
        return "satisfied"
    return "not_met"


def render_verdict_banner(
    verdict: Verdict,
    *,
    attempt: int = 0,
    capped: bool = False,
    use_color: bool = True,
) -> str:
    """One-line banner summarising a verdict.

    Examples::

        [goal] met — file written and tests pass
        [goal] round 3 · not met — pytest output missing
        [goal] cap reached (12 rounds) — paused
        [goal] impossible — no network access
        [goal] judge error — paused (cause: judge call failed: timeout)
    """
    shape = verdict_shape(verdict, capped=capped)
    _label, colour = _SHAPES[shape]
    reason = (verdict.reason or "").strip()
    if len(reason) > _REASON_MAX:
        reason = reason[: _REASON_MAX - 1] + "…"

    # Shape-specific phrasing.
    if shape == "satisfied":
        body = f"met — {reason}" if reason else "met"
    elif shape == "impossible":
        body = f"impossible — {reason}" if reason else "impossible"
    elif shape == "capped":
        body = f"cap reached ({attempt} rounds) — paused"
    elif shape == "judge_error":
        body = (
            f"judge error — paused (cause: {reason})"
            if reason
            else "judge error — paused"
        )
    else:  # not_met
        round_prefix = f"round {attempt} · " if attempt > 0 else ""
        body = (
            f"{round_prefix}not met — {reason}" if reason else f"{round_prefix}not met"
        )

    line = f"{_BANNER_PREFIX} {body}"
    if use_color:
        return f"{colour}{line}{_ANSI_RESET}"
    return line


__all__ = ["render_verdict_banner", "verdict_shape"]
