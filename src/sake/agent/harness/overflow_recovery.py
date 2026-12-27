"""Context-overflow recovery flow for ``AgentSession``."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from sake.agent.harness.compaction_flow import (
    CompactionFlowHost,
    compact,
    projected_context_fits,
)
from sake.agent.harness.context_budget import snapshot
from sake.agent.loop import LoopResult


def compaction_ladder(
    owner: CompactionFlowHost,
) -> list[tuple[str, Callable[[], Awaitable[bool]]]]:
    """Progressive context-reduction steps, cheapest first."""
    policy = owner.session.config.compact_policy

    async def _prune() -> bool:
        return bool(owner.prune_tool_output(force=True)["pruned_results"])

    async def _summarize(keep_recent: int) -> bool:
        outcome = await owner.compact(force=True, keep_recent=keep_recent)
        return outcome.startswith("Compacted")

    async def _summarize_within_turn() -> bool:
        return (await compact(owner, within_turn=True)).startswith("Compacted")

    if policy.mode != "sake":
        return [
            ("prune_tool_output", _prune),
            ("summarize_within_turn", _summarize_within_turn),
        ]
    keep = policy.keep_recent_turns
    return [
        ("prune_tool_output", _prune),
        ("summarize_old_turns", lambda: _summarize(keep)),
        ("summarize_to_last_turn", lambda: _summarize(1)),
        ("summarize_within_turn", _summarize_within_turn),
    ]


async def retry_after_context_overflow(
    owner: CompactionFlowHost, result: LoopResult
) -> LoopResult:
    """Recover from context overflow with progressive compaction."""
    policy = owner.session.config.compact_policy
    owner.session.tape.append_event(
        "context.overflow",
        {"message": "Provider rejected context length.", "attempt": 0},
    )
    if not policy.retry_on_context_length or policy.max_context_length_retries <= 0:
        return result

    passes = 0
    for step_name, reduce in owner._compaction_ladder():
        if passes >= policy.max_context_length_retries:
            break
        try:
            progressed = await reduce()
        except Exception as exc:
            owner.session.tape.append_event(
                "context.overflow.retry_failed",
                {
                    "step": step_name,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
            return result
        window = snapshot(owner.session, owner.model)
        owner.session.tape.append_event(
            "context.overflow.compaction",
            {
                "step": step_name,
                "progressed": progressed,
                "estimate_tokens": window.total,
                "fits": projected_context_fits(owner, window),
            },
        )
        if not progressed:
            continue
        passes += 1
        retried = await owner._run_agent_once()
        if retried.error_type != "ContextLengthError":
            return retried
        result = retried
        owner.session.tape.append_event(
            "context.overflow",
            {"message": "Retry still exceeded context length.", "attempt": passes},
        )

    owner.session.tape.append_event(
        "context.overflow.exhausted",
        {
            "message": "Context irreducible after progressive compaction.",
            "estimate_tokens": snapshot(owner.session, owner.model).total,
        },
    )
    return result
