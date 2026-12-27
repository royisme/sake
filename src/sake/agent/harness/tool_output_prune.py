"""Zero-LLM pruning of old tool-result bodies from the provider view."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sake.agent.runtime import TapeEntryKind

if TYPE_CHECKING:
    from sake.agent.harness.compaction_flow import CompactionFlowHost

_STICKY_PRUNE_TOOLS = frozenset(
    {"skill", "memory", "memory_search", "memory_save", "memory_forget"}
)


def _latest_tool_batch(entries: list[Any]) -> set[int]:
    """Result ids of the trailing unread tool-call batch at the tape tail."""
    batch: set[int] = set()
    for entry in reversed(entries):
        if entry.kind == TapeEntryKind.TOOL_RESULT:
            batch.add(entry.id)
            continue
        if entry.kind == TapeEntryKind.ASSISTANT and entry.payload.get(
            "message", {}
        ).get("tool_calls"):
            return batch
        return set()
    return set()


def prune_tool_output(
    owner: CompactionFlowHost, *, force: bool = False
) -> dict[str, int]:
    """Replace old tool-result bodies with a placeholder."""
    policy = owner.session.config.compact_policy
    if not force and not policy.prune_tool_output:
        return {"pruned_results": 0, "pruned_tokens": 0}
    protect = policy.prune_protect_tokens
    seen = 0
    before_id: int | None = None
    prunable_tokens = 0
    prunable_count = 0
    entries = owner.session.tape.provider_entries()
    latest_batch = _latest_tool_batch(entries)
    for entry in reversed(entries):
        if entry.kind != TapeEntryKind.TOOL_RESULT:
            continue
        if entry.payload.get("tool_name") in _STICKY_PRUNE_TOOLS:
            continue
        meta = entry.payload.get("metadata") or {}
        if isinstance(meta, dict) and meta.get("pruned"):
            continue
        size = len(str(entry.payload.get("content", ""))) // 4
        if (not force and entry.id in latest_batch) or seen < protect:
            seen += size
            continue
        if before_id is None:
            before_id = entry.id + 1
        prunable_tokens += size
        prunable_count += 1
    if before_id is None or (
        not force and prunable_tokens < policy.prune_minimum_tokens
    ):
        return {"pruned_results": 0, "pruned_tokens": 0}
    owner.session.tape.mark_pruned(before_id, protect=_STICKY_PRUNE_TOOLS)
    owner.session.tape.append_event(
        "tool_output_pruned",
        {
            "before_id": before_id,
            "pruned_results": prunable_count,
            "pruned_tokens": prunable_tokens,
        },
    )
    # Pruning may replace earlier task outputs, so re-pin the ledger in Role.SYSTEM.
    owner.refresh_task_ledger()
    return {"pruned_results": prunable_count, "pruned_tokens": prunable_tokens}
