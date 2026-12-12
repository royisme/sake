"""Compaction and context-overflow recovery flow for ``AgentSession``."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from sake.agent.harness.context_budget import (
    DEFAULT_CONTEXT_WINDOW,
    ContextWindow,
    snapshot,
)
from sake.agent.harness.memory_flow import freeze_directory_on_compaction
from sake.agent.harness.run_state import RunState
from sake.agent.loop import LoopResult
from sake.agent.runtime import TapeEntryKind
from sake.agent.runtime.compaction import Compactor, ExtractCompactor, LLMCompactor
from sake.agent.runtime.surface import entries_to_messages, find_balanced_cut_index
from sake.agent.runtime.types import MemoryContextProvider
from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.clients.converter.media_parts import strip_images_for_text_only
from sake.provider.types import Message, Role

_COMPACT_SYSTEM = (
    "You compress prior conversation history. Produce a concise summary that "
    "preserves decisions made, facts established, file paths, and open tasks. "
    "Omit pleasantries. Output only the summary."
)

_STICKY_PRUNE_TOOLS = frozenset(
    {"skill", "memory", "memory_search", "memory_save", "memory_forget"}
)


class CompactionFlowHost(Protocol):
    """The session slice compaction + overflow recovery touches.

    Mostly facade callbacks (``compact``, ``prune_tool_output``,
    ``estimate_context_tokens``) plus the private budget/compactor resolvers.
    The deepest host after ``RunFlowHost`` — this is what A2 (the
    context-budget/compaction merge) will later shrink. Structural.
    """

    provider: ProviderClient | None
    model: str | None
    compactor: Compactor | None
    memory_provider: MemoryContextProvider | None
    run_state: RunState

    @property
    def session(self) -> Any: ...

    async def compact(
        self, *, keep_recent: int | None = None, force: bool = False
    ) -> str: ...

    def prune_tool_output(self, *, force: bool = False) -> dict[str, int]: ...

    def _compaction_ladder(self) -> list[tuple[str, Callable[[], Awaitable[bool]]]]: ...

    async def _run_agent_once(self) -> LoopResult: ...

    def _context_window(self) -> int: ...

    def _raw_compact_threshold(self) -> int: ...

    def _find_compact_cut_point(
        self, *, keep_recent: int, force: bool = False
    ) -> int | None: ...

    def _resolve_compactor(self) -> Compactor: ...

    def resolve_role_runtime(self, slot: str) -> tuple[ProviderClient, str | None]: ...

    def refresh_task_ledger(self) -> None: ...


def compaction_ladder(
    owner: CompactionFlowHost,
) -> list[tuple[str, Callable[[], Awaitable[bool]]]]:
    """Progressive context-reduction steps, cheapest first."""
    keep = owner.session.config.compact_policy.keep_recent_turns

    async def _prune() -> bool:
        return bool(owner.prune_tool_output(force=True)["pruned_results"])

    async def _summarize(keep_recent: int) -> bool:
        outcome = await owner.compact(force=True, keep_recent=keep_recent)
        return outcome.startswith("Compacted")

    return [
        ("prune_tool_output", _prune),
        ("summarize_old_turns", lambda: _summarize(keep)),
        ("summarize_to_last_turn", lambda: _summarize(1)),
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


def context_window(owner: CompactionFlowHost) -> int:
    """The active model's context window in tokens."""
    return model_registry.lookup(owner.model).context_window or DEFAULT_CONTEXT_WINDOW


def projected_context_fits(owner: CompactionFlowHost, window: ContextWindow) -> bool:
    """Whether the estimated prompt plus reply reserve fits the window."""
    context_window = owner._context_window()
    if context_window <= 0:
        return True
    reserve = owner.session.config.compact_policy.reserve_tokens
    return window.total + reserve < context_window


async def maybe_preflight_compact(owner: CompactionFlowHost) -> None:
    """Compact before the provider call when the projected prompt is too full."""
    if owner.provider is None:
        return
    context_window = owner._context_window()
    # One snapshot per checkpoint (the tape is stable across these checks).
    window = snapshot(owner.session, owner.model)
    if context_window <= 0 or projected_context_fits(owner, window):
        return
    compact_result = await owner.compact(force=True)
    owner.session.tape.append_event(
        "context.preflight_compact",
        {
            "estimate_tokens": window.total,
            "window": window,
            "reserve_tokens": owner.session.config.compact_policy.reserve_tokens,
            "result": compact_result,
        },
    )


async def maybe_idle_compact(owner: CompactionFlowHost) -> None:
    """Auto-compact when the estimated context crosses the configured budget."""
    threshold = owner._raw_compact_threshold()
    if threshold <= 0 or owner.provider is None:
        return
    window = snapshot(owner.session, owner.model)
    estimate = window.total
    if owner.session.config.compact_policy.prune_tool_output and estimate >= int(
        threshold * 0.85
    ):
        pruned = owner.prune_tool_output()
        if pruned["pruned_tokens"]:
            # Prune mutated the tape; re-snapshot before re-deciding.
            window = snapshot(owner.session, owner.model)
            estimate = window.total
    if not should_compact(owner, window):
        return
    result = await owner.compact()
    entries = owner.session.tape.entries
    entry_id = entries[-1].id if entries else 0
    label = f"auto_compact_{entry_id}"
    owner.session.tape.append_event(
        "checkpoint",
        {"label": label, "entry_id": entry_id, "reason": "context_fill"},
    )
    owner.session.tape.append_label(label, entry_id)
    owner.session.tape.append_event(
        "idle_compact",
        {"estimate_tokens": estimate, "threshold": threshold, "result": result},
    )


def maybe_threshold_checkpoints(owner: CompactionFlowHost) -> None:
    """Write rewind checkpoints when configured context-fill fractions cross."""
    thresholds = owner.session.config.compact_policy.checkpoint_thresholds
    if not thresholds:
        return
    context_window = (
        model_registry.lookup(owner.model).context_window or DEFAULT_CONTEXT_WINDOW
    )
    if context_window <= 0:
        return
    fill = snapshot(owner.session, owner.model).total / context_window
    entries = owner.session.tape.entries
    entry_id = entries[-1].id if entries else 0
    for frac in sorted(thresholds):
        if frac in owner.run_state.fired_thresholds:
            continue
        if fill >= frac:
            label = f"checkpoint_{int(frac * 100)}pct_{entry_id}"
            owner.session.tape.append_event(
                "checkpoint",
                {
                    "label": label,
                    "entry_id": entry_id,
                    "reason": f"fill_{int(frac * 100)}pct",
                },
            )
            owner.session.tape.append_label(label, entry_id)
            owner.run_state.fired_thresholds.add(frac)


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


def raw_compact_threshold(owner: CompactionFlowHost) -> int:
    """Effective compaction threshold in tokens before the reserve margin."""
    policy = owner.session.config.compact_policy
    fraction = policy.compact_at_context_fraction
    if fraction is not None:
        window = (
            model_registry.lookup(owner.model).context_window or DEFAULT_CONTEXT_WINDOW
        )
        return int(window * fraction)
    return owner.session.config.idle_compact_at_tokens


def should_compact(
    owner: CompactionFlowHost,
    window: ContextWindow,
    *,
    force: bool = False,
) -> bool:
    """Return whether policy says a compaction attempt should run."""
    if force:
        return True
    threshold = owner._raw_compact_threshold()
    if threshold <= 0:
        return False
    reserve = owner.session.config.compact_policy.reserve_tokens
    return window.total + reserve >= threshold


def find_compact_cut_point(
    owner: CompactionFlowHost,
    *,
    keep_recent: int,
    force: bool = False,
) -> int | None:
    """Find the first entry id that remains raw after compaction."""
    branch_entries = owner.session.tape.provider_entries()
    user_indices = [
        idx
        for idx, entry in enumerate(branch_entries)
        if entry.kind == TapeEntryKind.USER
    ]
    if len(user_indices) <= keep_recent:
        if not force or len(user_indices) <= 1:
            return None
        keep_recent = 1
    candidate_index = user_indices[-keep_recent]
    cut_index = find_balanced_cut_index(branch_entries, candidate_index)
    if cut_index is None:
        return None
    return branch_entries[cut_index].id


def resolve_compactor(owner: CompactionFlowHost) -> Compactor:
    """Return the active compactor, defaulting to a live-provider LLMCompactor.

    The LLMCompactor uses the THINKING role slot when assigned; falls back to
    the session's own provider+model when unset (zero behaviour change until
    the slot is filled).
    """
    if owner.compactor is not None:
        if (
            isinstance(owner.compactor, ExtractCompactor)
            and owner.memory_provider is None
            and owner.provider is not None
        ):
            owner.session.tape.append_event(
                "compaction.lossy_guard",
                {
                    "from": "extract",
                    "to": "llm",
                    "reason": "recall disabled; keeping facts in the summary",
                },
            )
            client, model = owner.resolve_role_runtime("thinking")
            return LLMCompactor(client, model, _COMPACT_SYSTEM)
        return owner.compactor
    assert owner.provider is not None
    client, model = owner.resolve_role_runtime("thinking")
    return LLMCompactor(client, model, _COMPACT_SYSTEM)


def _build_compaction_prefix_messages(
    owner: CompactionFlowHost,
    visible: list[Any],
    split_id: int,
) -> list[Message]:
    prefix_entries = [entry for entry in visible if entry.id < split_id]
    if not prefix_entries:
        return []
    messages: list[Message] = []
    builder = getattr(owner.session, "context_builder", None)
    if builder is not None:
        system_content = "\n\n".join(
            section for section in builder.static_sections() if section
        )
        if system_content:
            messages.append(Message(role=Role.SYSTEM, content=system_content))
    messages.extend(
        strip_images_for_text_only(
            entries_to_messages(prefix_entries),
            reason="compaction",
        )
    )
    return messages


async def compact(
    owner: CompactionFlowHost,
    *,
    keep_recent: int | None = None,
    force: bool = False,
) -> str:
    """Summarize the oldest branch turns into one append-only entry."""
    if owner.provider is None:
        return "No model selected; run /login or /switch first."
    tape = owner.session.tape
    policy = owner.session.config.compact_policy
    keep = keep_recent if keep_recent is not None else policy.keep_recent_turns
    split_id = owner._find_compact_cut_point(keep_recent=keep, force=force)
    if split_id is None:
        return "Nothing to compact yet."
    visible = tape.provider_entries()
    previous_summary: str | None = None
    if visible and visible[0].kind == TapeEntryKind.COMPACTION:
        previous_summary = str(visible[0].payload.get("content", "")) or None
    old = [
        e
        for e in visible
        if e.id < split_id
        and e.kind != TapeEntryKind.SYSTEM
        and e.kind != TapeEntryKind.COMPACTION
    ]
    if not old:
        return "Nothing to compact yet."
    compactor = owner._resolve_compactor()
    if isinstance(compactor, LLMCompactor):
        await tape.flush()
        prefix_messages = _build_compaction_prefix_messages(owner, visible, split_id)
        summary = await compactor.summarize(
            old,
            previous_summary=previous_summary,
            prefix_messages=prefix_messages or None,
        )
        if compactor.last_prefix_fallback:
            tape.append_event(
                "compaction.prefix_fallback",
                {"reason": compactor.last_prefix_fallback},
            )
    else:
        summary = await compactor.summarize(old, previous_summary=previous_summary)
    entry = tape.append_compaction(
        keep_from_id=split_id,
        summary=f"[Summary of {len(old)} earlier entries]\n{summary}",
        compacted=len(old),
        source_entry_ids=[e.id for e in old],
    )
    await freeze_directory_on_compaction(owner, entry)
    tape.append_event(
        "compaction",
        {
            "entry_id": entry.id,
            "compacted": len(old),
            "kept_from": split_id,
            "compactor": policy.compactor,
            "mode": getattr(compactor, "last_mode", None),
            "merged_previous": previous_summary is not None,
        },
    )
    await tape.flush()
    # Compaction dropped earlier task tool outputs; re-sync the ledger into Role.SYSTEM.
    owner.refresh_task_ledger()
    owner.run_state.fired_thresholds.clear()
    return f"Compacted {len(old)} entries into a summary."
