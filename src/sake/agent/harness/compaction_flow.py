"""Compaction flow for ``AgentSession``."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from sake.agent.harness.compact_triggers import (
    restored_files_budget,
    should_compact,
    user_messages_budget,
)
from sake.agent.harness.context_budget import (
    DEFAULT_CONTEXT_WINDOW,
    ContextWindow,
    snapshot,
)
from sake.agent.harness.memory_flow import freeze_directory_on_compaction
from sake.agent.harness.run_state import RunState
from sake.agent.harness.subagents import spec_profile
from sake.agent.loop import LoopResult
from sake.agent.runtime import TapeEntryKind
from sake.agent.runtime.compaction import Compactor, ExtractCompactor, LLMCompactor
from sake.agent.runtime.compaction.prompts import compaction_prompt
from sake.agent.runtime.compaction.restore import restore_modified_files
from sake.agent.runtime.compaction.user_messages import render_user_messages
from sake.agent.runtime.surface import entries_to_messages, find_balanced_cut_index
from sake.agent.runtime.tape import TapeEntry
from sake.agent.runtime.types import MemoryContextProvider
from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.clients.converter.media_parts import strip_images_for_text_only
from sake.provider.types import Message, Role

logger = logging.getLogger(__name__)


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
        self,
        *,
        keep_recent: int | None = None,
        force: bool = False,
        focus: str = "",
    ) -> str: ...

    def prune_tool_output(self, *, force: bool = False) -> dict[str, int]: ...

    def _compaction_ladder(self) -> list[tuple[str, Callable[[], Awaitable[bool]]]]: ...

    async def _run_agent_once(self) -> LoopResult: ...

    def _context_window(self) -> int: ...

    def _raw_compact_threshold(self) -> int: ...

    def _find_compact_cut_point(
        self, *, keep_recent: int, force: bool = False
    ) -> int | None: ...

    def _resolve_compactor(self, *, focus: str = "") -> Compactor: ...

    def resolve_role_runtime(self, slot: str) -> tuple[ProviderClient, str | None]: ...

    def refresh_task_ledger(self) -> None: ...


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


async def _compact_or_record_failure(
    owner: CompactionFlowHost,
    trigger: str,
    *,
    force: bool = False,
    within_turn: bool = False,
) -> str | None:
    """Run automatic compaction; its failure must never cost the user's turn."""
    try:
        if within_turn:
            return await compact(owner, within_turn=True)
        return await owner.compact(force=force)
    except Exception as exc:
        logger.warning("%s compaction failed", trigger, exc_info=exc)
        owner.session.tape.append_event(
            "compaction.failed",
            {
                "trigger": trigger,
                "error_type": type(exc).__name__,
                "message": str(exc),
            },
        )
        return None


async def maybe_preflight_compact(owner: CompactionFlowHost) -> None:
    """Compact before the provider call when the projected prompt is too full."""
    if owner.provider is None:
        return
    context_window = owner._context_window()
    # One snapshot per checkpoint (the tape is stable across these checks).
    window = snapshot(owner.session, owner.model)
    if context_window <= 0 or projected_context_fits(owner, window):
        return
    compact_result = await _compact_or_record_failure(owner, "preflight", force=True)
    if compact_result is None:
        return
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
    policy = owner.session.config.compact_policy
    if policy.prune_tool_output and estimate + policy.reserve_tokens >= int(
        threshold * 0.85
    ):
        pruned = owner.prune_tool_output()
        if pruned["pruned_tokens"]:
            # Prune mutated the tape; re-snapshot before re-deciding.
            window = snapshot(owner.session, owner.model)
            estimate = window.total
    if not should_compact(owner, window):
        return
    result = await _compact_or_record_failure(owner, "idle")
    if result is None:
        return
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


def resolve_compactor(owner: CompactionFlowHost, *, focus: str = "") -> Compactor:
    """Return the active compactor, defaulting to a live-provider LLMCompactor.

    The LLMCompactor uses the THINKING role slot when assigned; falls back to
    the session's own provider+model when unset (zero behaviour change until
    the slot is filled).
    """
    mode = owner.session.config.compact_policy.mode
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
            return _llm_compactor(owner, compaction_prompt(mode, focus))
        if isinstance(owner.compactor, LLMCompactor):
            owner.compactor.tape = owner.session.tape
        return owner.compactor
    assert owner.provider is not None
    return _llm_compactor(owner, compaction_prompt(mode, focus))


def _llm_compactor(owner: CompactionFlowHost, prompt: str) -> LLMCompactor:
    client, model = owner.resolve_role_runtime("thinking")
    return LLMCompactor(
        client,
        model,
        prompt,
        tape=owner.session.tape,
        profile=spec_profile(owner, "thinking"),
    )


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


def _whole_history_cut(visible: list[TapeEntry]) -> int | None:
    if not visible:
        return None
    last = visible[-1]
    return last.id if last.kind == TapeEntryKind.USER else last.id + 1


def _few_users_behind_compaction(visible: list[TapeEntry]) -> bool:
    return (
        bool(visible)
        and visible[0].kind == TapeEntryKind.COMPACTION
        and visible[0].payload.get("origin") != "handoff"
        and sum(e.kind == TapeEntryKind.USER for e in visible) < 2
    )


async def finish_compaction(
    owner: CompactionFlowHost,
    entry: TapeEntry,
    event_data: dict[str, Any],
) -> None:
    """Run shared post-compaction persistence, ledger sync, and threshold reset."""
    tape = owner.session.tape
    await freeze_directory_on_compaction(owner, entry)
    tape.append_event("compaction", event_data)
    await tape.flush()
    # Compaction dropped earlier task tool outputs; re-sync the ledger into Role.SYSTEM.
    owner.refresh_task_ledger()
    owner.run_state.fired_thresholds.clear()


async def compact(
    owner: CompactionFlowHost,
    *,
    keep_recent: int | None = None,
    force: bool = False,
    within_turn: bool = False,
    cut_all: bool = False,
    focus: str = "",
    origin: str | None = None,
    label: str | None = None,
) -> str:
    """Summarize the oldest branch turns into one append-only entry.

    ``within_turn`` cuts at the end of the whole history (the unsent user message
    stays raw) and carries the user's own messages verbatim in the entry.
    """
    if owner.provider is None:
        return "No model selected; run /login or /switch first."
    tape = owner.session.tape
    policy = owner.session.config.compact_policy
    visible = tape.provider_entries()
    mode = policy.mode
    within_turn = within_turn or (
        mode == "sake" and _few_users_behind_compaction(visible)
    )
    if within_turn or cut_all or mode != "sake":
        split_id = _whole_history_cut(visible)
    else:
        keep = keep_recent if keep_recent is not None else policy.keep_recent_turns
        split_id = owner._find_compact_cut_point(keep_recent=keep, force=force)
    if split_id is None:
        return "Nothing to compact yet."
    carry_users = within_turn or mode == "codex"
    previous_summary: str | None = None
    if visible and visible[0].kind == TapeEntryKind.COMPACTION:
        payload = visible[0].payload
        previous_content = str(payload.get("content", ""))
        if bare := str(payload.get("summary") or ""):
            # Without re-carrying user messages, the summary must absorb the carried
            # ones; restored files follow the summary and would be stale by now.
            carried = "" if carry_users else previous_content.partition(bare)[0]
            previous_content = carried + bare
        previous_summary = previous_content or None
    old = [
        e
        for e in visible
        if e.id < split_id
        and e.kind not in (TapeEntryKind.SYSTEM, TapeEntryKind.COMPACTION)
    ]
    if not old:
        return "Nothing to compact yet."
    compactor = owner._resolve_compactor(focus=focus)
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
    content = f"[Summary of {len(old)} earlier entries]\n{summary}"
    if carry_users and (
        user_messages := render_user_messages(
            tape.entries,
            tape.lineage(),
            before_id=split_id,
            max_tokens=user_messages_budget(owner),
            model=owner.model,
        )
    ):
        content = f"{user_messages}\n\n{content}"
    if mode == "claude" and (
        restored := restore_modified_files(
            tape.lineage(),
            owner.session.config.workspace,
            max_total_tokens=restored_files_budget(owner),
            model=owner.model,
        )
    ):
        content = f"{content}\n\n{restored}"
    entry = tape.append_compaction(
        keep_from_id=split_id,
        summary=content,
        compacted=len(old),
        source_entry_ids=[e.id for e in old],
        bare_summary=summary,
        origin=origin,
        label=label,
    )
    await finish_compaction(
        owner,
        entry,
        {
            "entry_id": entry.id,
            "compacted": len(old),
            "kept_from": split_id,
            "compactor": policy.compactor,
            "mode": getattr(compactor, "last_mode", None),
            "merged_previous": previous_summary is not None,
            **({"origin": origin} if origin is not None else {}),
            **({"label": label} if label is not None else {}),
        },
    )
    return f"Compacted {len(old)} entries into a summary."
