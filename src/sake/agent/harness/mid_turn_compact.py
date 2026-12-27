"""Compact between provider steps of one long turn."""

from __future__ import annotations

from sake.agent.harness.compact_triggers import mid_turn_threshold
from sake.agent.harness.compaction_flow import (
    CompactionFlowHost,
    _compact_or_record_failure,
)
from sake.agent.harness.context_budget import snapshot

_PRUNE_FRACTION = 0.85
_RAPID_REFILL_STEPS = 2
_MAX_RAPID_REFILLS = 2


async def maybe_mid_turn_compact(owner: CompactionFlowHost, turn: int) -> None:
    """Compact the whole history when the next provider request would be too big."""
    state = owner.run_state.mid_turn
    if turn <= 1 or state.off or owner.provider is None:
        return
    threshold = mid_turn_threshold(owner)
    if threshold <= 0:
        return
    policy = owner.session.config.compact_policy
    window = snapshot(owner.session, owner.model)
    if (
        policy.prune_tool_output
        and window.total + policy.reserve_tokens >= int(threshold * _PRUNE_FRACTION)
        and owner.prune_tool_output()["pruned_tokens"]
    ):
        window = snapshot(owner.session, owner.model)
    if window.total + policy.reserve_tokens < threshold:
        return
    result = await _compact_or_record_failure(owner, "mid_turn", within_turn=True)
    if result is None or not result.startswith("Compacted"):
        state.off = True
        return
    event = {"turn": turn, "estimate_tokens": window.total, "threshold": threshold}
    owner.session.tape.append_event(
        "context.mid_turn_compact", {**event, "result": result}
    )
    rapid = (
        state.last_compact_step is not None
        and state.step - state.last_compact_step <= _RAPID_REFILL_STEPS
    )
    state.rapid_refills = state.rapid_refills + 1 if rapid else 0
    state.last_compact_step = state.step
    if state.rapid_refills >= _MAX_RAPID_REFILLS:
        owner.session.tape.append_event("compaction.thrashing", event)
        state.off = True
