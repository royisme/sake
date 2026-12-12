"""Append-only in-memory runtime tape."""

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from sake.agent.tools import ToolResult
from sake.provider.types import CompletionResponse, ImageAttachment, Message


class TapeEntryKind(StrEnum):
    """Kinds of entries stored in the runtime tape."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_RESULT = "tool_result"
    COMPACTION = "compaction"
    BRANCH_SUMMARY = "branch_summary"
    MODEL_CHANGE = "model_change"
    LABEL = "label"
    LEAF = "leaf"
    PRUNE = "prune"
    META_UPDATE = "meta_update"
    CUSTOM = "custom"
    EVENT = "event"
    USAGE = "usage"


ReplayEntryKind = {
    TapeEntryKind.SYSTEM,
    TapeEntryKind.USER,
    TapeEntryKind.ASSISTANT,
    TapeEntryKind.TOOL_RESULT,
    TapeEntryKind.COMPACTION,
}

# Placeholder substituted for pruned tool-result bodies. Short, so the saving is
# the original body size minus this; the tool call + envelope are kept so the
# provider message sequence stays valid.
_PRUNE_PLACEHOLDER = "[output pruned to reclaim context]"


class TapeEntry(BaseModel):
    """One immutable tape entry."""

    id: int
    kind: TapeEntryKind | str
    payload: dict[str, Any]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    parent_id: int | None = None

    @field_validator("kind", mode="before")
    @classmethod
    def _coerce_known_kind(cls, value: object) -> TapeEntryKind | str:
        if isinstance(value, TapeEntryKind):
            return value
        if isinstance(value, str):
            try:
                return TapeEntryKind(value)
            except ValueError:
                return value
        return str(value)

    @property
    def kind_value(self) -> str:
        """Return the persisted string value for known or future entry kinds."""
        if isinstance(self.kind, TapeEntryKind):
            return self.kind.value
        return self.kind


class InMemoryTape:
    """Simple append-only tape for one runtime session."""

    def __init__(self, entries: list[TapeEntry] | None = None) -> None:
        self._entries: list[TapeEntry] = [
            entry.model_copy(deep=True) for entry in entries or []
        ]
        self._next_id = max((entry.id for entry in self._entries), default=0) + 1
        self._active_leaf_id: int | None = None
        self._pruned_before_id: int = 0
        self._prune_protected_tools: frozenset[str] = frozenset()
        self._hydrate_tree_state()

    @property
    def entries(self) -> list[TapeEntry]:
        """Return a copy of all tape entries."""
        return list(self._entries)

    @property
    def active_leaf_id(self) -> int | None:
        """Return the provider-visible entry currently used as replay leaf."""
        return self._active_leaf_id

    def append(
        self,
        kind: TapeEntryKind | str,
        payload: dict[str, Any],
        *,
        parent_id: int | None = None,
    ) -> TapeEntry:
        """Append a new tape entry and assign a monotonic ID."""
        coerced_kind = _coerce_kind(kind)
        if parent_id is None and _is_replay_kind(coerced_kind):
            parent_id = self._active_leaf_id
        entry = TapeEntry(
            id=self._next_id,
            kind=coerced_kind,
            payload=payload,
            parent_id=parent_id,
        )
        self._next_id += 1
        self._entries.append(entry)
        self._apply_active_leaf(entry)
        return entry

    def append_system(self, content: str) -> TapeEntry:
        """Append a system message."""
        return self.append(TapeEntryKind.SYSTEM, {"content": content})

    def append_user(
        self,
        content: str,
        *,
        images: Sequence[ImageAttachment] | None = None,
        memory_refs: Sequence[Mapping[str, Any]] | None = None,
        memory_directory: str | None = None,
    ) -> TapeEntry:
        """Append a user message with optional images, memory refs, and directory."""
        payload: dict[str, Any] = {"content": content}
        if images:
            payload["images"] = [img.model_dump(mode="json") for img in images]
        if memory_refs:
            payload["memory_refs"] = [dict(ref) for ref in memory_refs]
        if memory_directory:
            payload["memory_directory"] = memory_directory
        return self.append(TapeEntryKind.USER, payload)

    def freeze_memory_directory(self, entry_id: int, directory: str) -> None:
        """Attach the frozen directory to a USER/COMPACTION entry not yet sent."""
        for entry in reversed(self._entries):
            if entry.id == entry_id and entry.kind in (
                TapeEntryKind.USER,
                TapeEntryKind.COMPACTION,
            ):
                entry.payload["memory_directory"] = directory
                return

    def append_assistant_response(
        self,
        response: CompletionResponse,
        *,
        model: str | None = None,
    ) -> TapeEntry:
        """Append the assistant message and token usage from a provider response."""
        choice = response.choices[0]
        entry = self.append(
            TapeEntryKind.ASSISTANT,
            {
                "message": choice.message.model_dump(mode="json", exclude_none=True),
                "finish_reason": choice.finish_reason,
            },
        )
        if response.usage is not None:
            self.append(
                TapeEntryKind.USAGE,
                {
                    "usage": response.usage.model_dump(mode="json", exclude_none=True),
                    **({"model": model} if model is not None else {}),
                },
            )
        return entry

    def append_tool_result(self, result: ToolResult) -> TapeEntry:
        """Append a provider-facing tool result message."""
        payload: dict[str, Any] = {
            "tool_call_id": result.tool_call_id,
            "tool_name": result.tool_name,
            "content": result.content,
            "status": result.status,
            "metadata": result.metadata,
            "fatal": result.fatal,
            "terminate": result.terminate,
        }
        if result.images:
            payload["images"] = [img.model_dump(mode="json") for img in result.images]
        return self.append(TapeEntryKind.TOOL_RESULT, payload)

    def append_event(self, event_type: str, data: dict[str, Any]) -> TapeEntry:
        """Append an observability event not shown to the provider."""
        return self.append(TapeEntryKind.EVENT, {"type": event_type, "data": data})

    def append_model_change(
        self,
        *,
        profile: str,
        model: str,
        status: str = "applied",
        turn: int | None = None,
    ) -> TapeEntry:
        """Append provider/model metadata without changing replay context."""
        payload: dict[str, Any] = {"profile": profile, "model": model, "status": status}
        if turn is not None:
            payload["turn"] = turn
        return self.append(TapeEntryKind.MODEL_CHANGE, payload)

    def append_label(self, label: str, target_id: int | None = None) -> TapeEntry:
        """Append a durable label that points to an entry or active leaf."""
        resolved = self._resolve_target(target_id)
        return self.append(
            TapeEntryKind.LABEL,
            {"label": label, "target_id": resolved},
        )

    def append_leaf(
        self,
        target_id: int | None,
        *,
        reason: str = "checkout",
        label: str | None = None,
    ) -> TapeEntry:
        """Append an active-leaf marker without deleting any history."""
        resolved = self._resolve_target(target_id)
        payload: dict[str, Any] = {"target_id": resolved, "reason": reason}
        if reason == "rewind":
            payload["surface_op"] = "rewind"
        if label is not None:
            payload["label"] = label
        return self.append(TapeEntryKind.LEAF, payload)

    def append_branch_summary(
        self,
        target_id: int | None = None,
        *,
        label: str | None = None,
    ) -> TapeEntry:
        """Start a branch at ``target_id`` and mark it as the active leaf."""
        resolved = self._resolve_target(target_id)
        payload: dict[str, Any] = {"target_id": resolved}
        if label is not None:
            payload["label"] = label
        entry = self.append(TapeEntryKind.BRANCH_SUMMARY, payload)
        self._active_leaf_id = resolved
        return entry

    def rewind(self, target_id: int | None, *, label: str | None = None) -> TapeEntry:
        """Move replay to a prior entry through an append-only leaf marker."""
        return self.append_leaf(target_id, reason="rewind", label=label)

    def append_compaction(
        self,
        *,
        keep_from_id: int,
        summary: str,
        compacted: int | None = None,
        source_entry_ids: list[int] | None = None,
    ) -> TapeEntry:
        """Append a provider-visible summary while preserving raw history."""
        resolved_ids = (
            list(source_entry_ids)
            if source_entry_ids is not None
            else [
                entry.id
                for entry in self.lineage()
                if _is_replay_kind(entry.kind)
                and _entry_kind(entry)
                not in (TapeEntryKind.SYSTEM, TapeEntryKind.COMPACTION)
                and entry.id < keep_from_id
            ]
        )
        return self.append(
            TapeEntryKind.COMPACTION,
            {
                "surface_op": "replace",
                "content": summary,
                "keep_from_id": keep_from_id,
                "compacted": len(resolved_ids) if compacted is None else compacted,
                "source_entry_ids": resolved_ids,
            },
        )

    def compact_before(self, keep_from_id: int, summary: str) -> TapeEntry:
        """Append a compaction summary replacing entries before ``keep_from_id``."""
        return self.append_compaction(keep_from_id=keep_from_id, summary=summary)

    def fork(self, at_id: int | None = None) -> "InMemoryTape":
        """Return an independent in-memory copy of entries up to ``at_id``.

        Always a plain ``InMemoryTape`` (RAM only): sub-agent branches are
        ephemeral and never touch a persisted parent file. Mutating either
        side afterwards does not affect the other.
        """
        cutoff = at_id if at_id is not None else self._next_id - 1
        clone = InMemoryTape()
        clone._entries = [
            entry.model_copy(deep=True) for entry in self._entries if entry.id <= cutoff
        ]
        clone._next_id = max((entry.id for entry in clone._entries), default=0) + 1
        clone._hydrate_tree_state()
        return clone

    def resolve_label(self, label: str) -> int | None:
        """Resolve a durable label, falling back to legacy checkpoint events."""
        for entry in reversed(self._entries):
            if (
                _entry_kind(entry) == TapeEntryKind.LABEL
                and entry.payload.get("label") == label
            ):
                target = entry.payload.get("target_id")
                return int(target) if isinstance(target, int) else None
            if _entry_kind(entry) == TapeEntryKind.EVENT:
                if entry.payload.get("type") != "checkpoint":
                    continue
                data = entry.payload.get("data")
                if isinstance(data, dict) and data.get("label") == label:
                    target = data.get("entry_id")
                    return int(target) if isinstance(target, int) else None
        return None

    def lineage(self, entry_id: int | None = None) -> list[TapeEntry]:
        """Return active branch ancestry from root to ``entry_id``."""
        from sake.agent.runtime.surface import resolve_lineage

        target = (
            self._active_leaf_id if entry_id is None else self._resolve_target(entry_id)
        )
        return resolve_lineage(self._entries, target)

    def mark_pruned(self, before_id: int, *, protect: Iterable[str] = ()) -> None:
        """Persist a monotonic prune watermark without mutating raw entries."""
        next_before = max(self._pruned_before_id, before_id)
        next_protected = self._prune_protected_tools | frozenset(protect)
        if (
            next_before <= self._pruned_before_id
            and next_protected == self._prune_protected_tools
        ):
            return
        source_ids = [
            entry.id
            for entry in self._entries
            if _entry_kind(entry) == TapeEntryKind.TOOL_RESULT
            and entry.id < next_before
            and entry.id >= self._pruned_before_id
            and entry.payload.get("tool_name") not in next_protected
        ]
        self._pruned_before_id = next_before
        self._prune_protected_tools = next_protected
        self.append(
            TapeEntryKind.PRUNE,
            {
                "surface_op": "replace",
                "before_id": next_before,
                "protected_tools": sorted(next_protected),
                "source_entry_ids": source_ids,
            },
        )

    @property
    def pruned_before_id(self) -> int:
        """Lowest kept tool-result id; tool results below it show a placeholder."""
        return self._pruned_before_id

    def provider_entries(self) -> list[TapeEntry]:
        """Return provider-visible entries on the active branch."""
        from sake.agent.runtime.surface import project_provider_entries

        return project_provider_entries(
            self._entries,
            self._active_leaf_id,
            pruned_before_id=self._pruned_before_id,
            protected_tools=self._prune_protected_tools,
        )

    def provider_messages(self) -> list[Message]:
        """Reconstruct provider messages, excluding events and usage entries."""
        from sake.agent.runtime.surface import project_provider_messages

        return project_provider_messages(
            self._entries,
            self._active_leaf_id,
            pruned_before_id=self._pruned_before_id,
            protected_tools=self._prune_protected_tools,
        )

    async def flush(self) -> None:
        """Flush buffered writes to durable storage (no-op in memory)."""

    def _hydrate_tree_state(self) -> None:
        """Fill legacy parent links in memory and recover leaf and prune state."""
        from sake.agent.runtime.surface import hydrate_prune_state

        last_replay_id: int | None = None
        self._active_leaf_id = None
        for entry in self._entries:
            entry_kind = _entry_kind(entry)
            if _is_replay_kind(entry.kind):
                if entry.parent_id is None:
                    entry.parent_id = last_replay_id
                last_replay_id = entry.id
                self._active_leaf_id = entry.id
            elif entry_kind == TapeEntryKind.LEAF:
                target = entry.payload.get("target_id")
                self._active_leaf_id = int(target) if isinstance(target, int) else None
        self._pruned_before_id, self._prune_protected_tools = hydrate_prune_state(
            self._entries
        )

    def _apply_active_leaf(self, entry: TapeEntry) -> None:
        entry_kind = _entry_kind(entry)
        if _is_replay_kind(entry.kind):
            self._active_leaf_id = entry.id
        elif entry_kind == TapeEntryKind.LEAF:
            target = entry.payload.get("target_id")
            self._active_leaf_id = int(target) if isinstance(target, int) else None

    def _resolve_target(self, target_id: int | None) -> int | None:
        if target_id is None:
            return self._active_leaf_id
        if target_id <= 0:
            return None
        return target_id


def _coerce_kind(kind: TapeEntryKind | str) -> TapeEntryKind | str:
    if isinstance(kind, TapeEntryKind):
        return kind
    try:
        return TapeEntryKind(kind)
    except ValueError:
        return kind


def _entry_kind(entry: TapeEntry) -> TapeEntryKind | str:
    return _coerce_kind(entry.kind)


def _is_replay_kind(kind: TapeEntryKind | str) -> bool:
    return _coerce_kind(kind) in ReplayEntryKind
