"""Bounded goal continuation policy (Phase C-H4).

A pure decision over (LoopResult, Goal, HostRunSnapshot, HostConfig,
pause/cancel state) → ``ContinuationDecision``. The host turns the decision
into a tape event + a next-cycle submission or a terminal state transition;
this module never schedules tasks, writes tape, or calls a provider.

The inner ``AgentLoop`` honours ``LoopConfig.max_steps`` when set (bounded
by default for unattended runs, nullable for interactive sessions); long-
running goal work with a step cap is chained at the host boundary by re-running
bounded loops across cycles when (and only when) a judge goal is still active. The
continuation prompt is fixed application text — not LLM-generated planning —
tagged on the tape as source ``goal``.

See ``docs/design/agent-host.md`` §Long-Running Goal Continuation and
``docs/tasks/roadmap/phase-c-h4-bounded-goal-continuation.md`` §Decision
Contract / §Cycle Rules.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from sake.agent.loop.types import LoopStatus
from sake.host.state import HostRunStatus
from sake.host.types import HostConfig, Source

# Fixed continuation prompt — never LLM-generated; tagged ``source=goal`` on
# the tape so cycle reasoning is observable.
GOAL_CONTINUATION_PROMPT = (
    "Continue the active goal from the persisted task ledger and latest "
    "evidence. Do not repeat completed work. Verify before declaring "
    "completion."
)

# C-R Model A skip-set: synthetic sources that never launch an autonomous
# multi-cycle run. ``user`` and ``goal`` are intentionally NOT here — ``goal``
# marks the host's own continuation turns and MUST be allowed to return
# CONTINUE_GOAL or multi-cycle breaks.
_NO_CONTINUE_SOURCES: frozenset[Source] = frozenset(
    {Source.CRON, Source.HEARTBEAT, Source.SUBAGENT, Source.SWARM}
)


class ContinuationDecision(StrEnum):
    """The pure decision the host acts on after each bounded loop run."""

    COMPLETE = "complete"
    CONTINUE_GOAL = "continue_goal"
    PAUSE_BUDGET = "pause_budget"
    PAUSE_USER = "pause_user"
    PAUSE_PROVIDER = "pause_provider"
    FAIL_CONTEXT = "fail_context"
    FAIL_TOOL = "fail_tool"
    CANCELLED = "cancelled"


def decide(
    result: Any,
    goal: Any,
    snapshot: Any,
    config: HostConfig,
    *,
    cancel_requested: bool = False,
    pause_requested: bool = False,
    consecutive_failures: int = 0,
    source: Source = Source.USER,
) -> ContinuationDecision:
    """Decide what to do after a bounded loop run.

    Pure function: callers (``AgentHost``) translate the decision into tape
    events, transitions, and the next-cycle submission.

    Args:
        result: a ``LoopResult`` (duck-typed: ``status`` + optional
            ``error_type``). ``None`` is treated as a CANCELLED outcome.
        goal: the session's ``Goal`` (duck-typed: ``status`` + ``gate_kind``)
            or ``None``.
        snapshot: the current ``HostRunSnapshot`` (duck-typed: ``status`` +
            ``cycle``).
        config: ``HostConfig`` for budget caps.
        cancel_requested: True when a user cancel landed during/after this
            cycle's loop. Cancellation wins over every other outcome.
        pause_requested: True when a user pause landed during/after this
            cycle. A pause cancels the in-flight loop (which surfaces as
            ``LoopStatus.CANCELLED``), so it must be mapped to
            ``PAUSE_USER`` — never to a provider error.
        consecutive_failures: count of consecutive stalled cycles (see
            ``host.cycles._is_stalled_cycle``): a cycle that ended in a
            recoverable non-completion while appending no new assistant/tool
            evidence. The host cycle runner (``host.cycles.continue_goal``)
            maintains the counter across cycles within one run and resets it
            when a cycle makes progress or completes.
        source: origin of the turn (C-R). A synthetic poke (cron/heartbeat/
            subagent/swarm) never launches an autonomous multi-cycle run — it
            returns COMPLETE before the goal logic. ``user``/``goal`` fall
            through.
            Model A: no thread-original-source defense (a synthetic first
            ``decide`` already returns COMPLETE, so ``continue_goal`` never
            re-submits).
    """
    # Cancellation always wins over any pending continuation.
    if cancel_requested:
        return ContinuationDecision.CANCELLED
    if result is None:
        return ContinuationDecision.CANCELLED

    status = getattr(result, "status", None)

    if status == LoopStatus.CANCELLED:
        # A user pause cancels the in-flight loop, which the loop reports as
        # CANCELLED. Preserve the user's intent: a pause is not a cancel.
        if pause_requested:
            return ContinuationDecision.PAUSE_USER
        return ContinuationDecision.CANCELLED

    # Hard error mapping: a fatal tool error or an irreducible context error
    # terminates with FAILED. A recoverable provider error pauses.
    if status == LoopStatus.TOOL_ERROR:
        return ContinuationDecision.FAIL_TOOL
    if status == LoopStatus.PROVIDER_ERROR:
        error_type = getattr(result, "error_type", None)
        if error_type == "ContextLengthError":
            return ContinuationDecision.FAIL_CONTEXT
        return ContinuationDecision.PAUSE_PROVIDER

    # A pause landing during the cycle stops the run before another cycle
    # starts, whether the loop completed or exhausted its step budget. It is a
    # user pause, never a provider error.
    if pause_requested:
        return ContinuationDecision.PAUSE_USER

    # Synthetic turns retain their actual outcome but never start goal cycles.
    if source in _NO_CONTINUE_SOURCES or status == LoopStatus.COMPLETED:
        return ContinuationDecision.COMPLETE

    # MAX_STEPS path — continuation candidate.
    if status == LoopStatus.MAX_STEPS:
        # Only an active judge goal authorises automatic continuation. Shell/
        # no-gate goals stop at MAX_STEPS; open tasks alone are not enough.
        if goal is None:
            return ContinuationDecision.COMPLETE
        # A goal restored from tape stays disarmed until the user re-arms it.
        if getattr(goal, "activation", "armed") != "armed":
            return ContinuationDecision.COMPLETE
        if getattr(goal, "status", None) != "active":
            return ContinuationDecision.COMPLETE
        if getattr(goal, "gate_kind", None) != "judge":
            return ContinuationDecision.COMPLETE
        # Snapshot must be RUNNING (not paused/waiting/terminal); the host
        # records RUNNING before each cycle, so a non-RUNNING projection here
        # means a control raced ahead.
        if getattr(snapshot, "status", None) is not HostRunStatus.RUNNING:
            return ContinuationDecision.CANCELLED
        cycle = int(getattr(snapshot, "cycle", 1) or 1)
        if cycle >= config.max_goal_cycles:
            return ContinuationDecision.PAUSE_BUDGET
        if consecutive_failures >= config.max_consecutive_cycle_failures:
            return ContinuationDecision.PAUSE_BUDGET
        return ContinuationDecision.CONTINUE_GOAL

    # Unknown future status: COMPLETE is the safe default (do not auto-continue).
    return ContinuationDecision.COMPLETE


__all__ = [
    "GOAL_CONTINUATION_PROMPT",
    "ContinuationDecision",
    "decide",
]
