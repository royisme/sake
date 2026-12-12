"""Execute bounded goal cycles inside one host-owned turn."""

from collections.abc import Callable
from contextlib import suppress
from typing import Any

from sake.agent.harness import AgentSession
from sake.agent.harness.run_state import GoalOutcome
from sake.agent.loop.types import LoopStatus
from sake.host.continuation import (
    GOAL_CONTINUATION_PROMPT,
    ContinuationDecision,
    decide,
)
from sake.host.persistence import record_transition
from sake.host.state import HostReason, HostRunSnapshot, HostRunStatus, HostStateError
from sake.host.types import HostConfig, HostTurnResult, Source

# Outcomes that can be retried by another cycle: the step budget ran out, or a
# provider error that is not an irreducible context error. Fatal outcomes
# (tool errors, context errors) terminate on their own and never count.
_RECOVERABLE_STALL_STATUSES: frozenset[LoopStatus] = frozenset(
    {LoopStatus.MAX_STEPS, LoopStatus.PROVIDER_ERROR}
)


def _added_evidence(result: Any) -> bool:
    """Return whether one loop run recorded new assistant/tool evidence.

    Evidence is read from the loop result's step summaries: a step that issued
    at least one tool call (``tool_call_count > 0``) or produced non-empty
    assistant text appended an assistant and/or tool-result tape entry. This
    mirrors the design rule (``docs/design/agent-host.md`` §Long-Running Goal
    Continuation): new assistant or tool evidence resets the failure streak.
    A result with missing, empty, or all-blank steps added no evidence.
    """
    steps = getattr(result, "steps", None) or ()
    return any(
        getattr(step, "tool_call_count", 0) > 0
        or bool((getattr(step, "assistant_text", "") or "").strip())
        for step in steps
    )


def _is_stalled_cycle(result: Any) -> bool:
    """Return whether a cycle ended recoverably without new evidence.

    A stalled cycle exhausted its step budget (``MAX_STEPS``) or hit a
    retryable provider error other than an irreducible context error, *and*
    recorded no new assistant/tool evidence (see ``_added_evidence``). This is
    the input to ``HostConfig.max_consecutive_cycle_failures``: N consecutive
    stalls pause the run instead of burning the remaining goal-cycle budget on
    cycles that do no work.
    """
    status = getattr(result, "status", None)
    if status not in _RECOVERABLE_STALL_STATUSES:
        return False
    if (
        status == LoopStatus.PROVIDER_ERROR
        and getattr(result, "error_type", None) == "ContextLengthError"
    ):
        return False
    return not _added_evidence(result)


async def continue_goal(
    session: AgentSession,
    turn_result: HostTurnResult | None,
    *,
    config: HostConfig,
    snapshots: dict[str, HostRunSnapshot],
    source: Source = Source.USER,
    cancel_requested: Callable[[], bool] | None = None,
    pause_requested: Callable[[], bool] | None = None,
    is_current: Callable[[], bool] | None = None,
) -> HostTurnResult | None:
    """Chain bounded goal cycles without releasing single-writer ownership.

    ``source`` is the originating turn's source (what ``submit`` received). Under
    Model A a synthetic first turn (cron/heartbeat/subagent) already returned
    COMPLETE from ``decide`` and never reached here, so by the time we are cycling
    the source is ``user`` — and each *continuation* cycle is its own turn tagged
    ``source=goal`` (passed to ``decide`` so it may CONTINUE_GOAL again).

    ``cancel_requested``/``pause_requested`` are polled after every cycle (and
    before every decision) because the host owns the per-run control state: a
    pause or cancel cancels the in-flight task, so the loop reports
    ``LoopStatus.CANCELLED`` and only the host's flag distinguishes a user pause
    from a cancel. ``None`` means the host exposes no control state.

    ``is_current`` probes whether this run's generation is still the session
    owner and the projection still exists; a stale generation or missing
    snapshot invalidates the run (every write is skipped and ``turn_result``
    is returned as-is). ``None`` disables the check.

    The failure brake is tracked here, across cycles within this run: a stalled
    cycle (``_is_stalled_cycle``) increments ``consecutive_failures``, while any
    cycle that adds evidence or completes resets it to zero.
    """
    if turn_result is None or turn_result.loop_result is None:
        return turn_result
    sid = session.record.meta.id

    def _owns() -> bool:
        # A stale generation or missing (evicted) projection invalidates the
        # run: abort instead of raising KeyError or fabricating an IDLE prior.
        if is_current is not None and not is_current():
            return False
        return snapshots.get(sid) is not None

    if not _owns():
        return turn_result
    loop_result = turn_result.loop_result
    snap = snapshots[sid]
    had_judge_goal = snap.max_cycles > 1
    first_cycle = True
    consecutive_failures = 0
    while True:
        goal = session.goal
        had_judge_goal |= (
            getattr(goal, "status", None) == "active"
            and getattr(goal, "gate_kind", None) == "judge"
        )
        if not _owns():
            return turn_result  # invalidated mid-cycle (stale gen / evicted)
        snap = snapshots[sid]
        if had_judge_goal and snap.max_cycles == 1:
            if not _owns():
                return turn_result
            record_transition(
                session,
                snapshots,
                HostRunStatus.RUNNING,
                reason=HostReason.GOAL_CYCLE,
                cycle=1,
                max_cycles=config.max_goal_cycles,
            )
            snap = snapshots[sid]
        consecutive_failures = (
            consecutive_failures + 1 if _is_stalled_cycle(loop_result) else 0
        )
        # Model A: the first cycle's decide uses the originating turn's source
        # (``user`` by reachability — synthetic sources COMPLETE in ``decide``
        # before reaching here); every continuation cycle is its own turn and
        # decides as ``goal``.
        decide_source = source if first_cycle else Source.GOAL
        action = decide(
            loop_result,
            goal,
            snap,
            config,
            cancel_requested=bool(cancel_requested()) if cancel_requested else False,
            pause_requested=bool(pause_requested()) if pause_requested else False,
            consecutive_failures=consecutive_failures,
            source=decide_source,
        )
        outcome = getattr(getattr(session, "run_state", None), "goal_outcome", None)
        if action is ContinuationDecision.COMPLETE and outcome is not None:
            if not _owns():
                return turn_result
            record_transition(
                session,
                snapshots,
                HostRunStatus.COMPLETED
                if outcome == GoalOutcome.MET
                else HostRunStatus.PAUSED,
                reason=HostReason(outcome),
            )
            return turn_result
        if action is ContinuationDecision.CONTINUE_GOAL:
            first_cycle = False
            next_cycle = snap.cycle + 1
            if not _owns():
                return turn_result
            session.session.tape.append_event(
                "host.goal_cycle",
                {
                    "previous_status": loop_result.status.value,
                    "next_cycle": next_cycle,
                    "source": "goal",
                },
            )
            record_transition(
                session,
                snapshots,
                HostRunStatus.RUNNING,
                reason=HostReason.GOAL_CYCLE,
                cycle=next_cycle,
                max_cycles=config.max_goal_cycles,
            )
            loop_result = await session.submit_user(GOAL_CONTINUATION_PROMPT)
            turn_result = HostTurnResult(
                loop_result=loop_result,
                command_result=turn_result.command_result,
            )
            continue
        terminal = {
            ContinuationDecision.COMPLETE: (
                HostRunStatus.COMPLETED,
                HostReason.NORMAL_COMPLETION,
            ),
            ContinuationDecision.PAUSE_BUDGET: (
                HostRunStatus.PAUSED,
                HostReason.GOAL_CYCLE_BUDGET_EXHAUSTED,
            ),
            ContinuationDecision.PAUSE_USER: (
                HostRunStatus.PAUSED,
                HostReason.USER_PAUSE,
            ),
            ContinuationDecision.PAUSE_PROVIDER: (
                HostRunStatus.PAUSED,
                HostReason.PROVIDER_ERROR,
            ),
            ContinuationDecision.FAIL_CONTEXT: (
                HostRunStatus.FAILED,
                HostReason.CONTEXT_IRREDUCIBLE,
            ),
            ContinuationDecision.FAIL_TOOL: (
                HostRunStatus.FAILED,
                HostReason.TOOL_ERROR,
            ),
            ContinuationDecision.CANCELLED: (
                HostRunStatus.CANCELLED,
                HostReason.USER_CANCEL,
            ),
        }[action]
        if not _owns():
            return turn_result
        with suppress(HostStateError):
            record_transition(session, snapshots, terminal[0], reason=terminal[1])
        return turn_result


__all__ = ["continue_goal"]
