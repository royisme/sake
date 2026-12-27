"""Immutable entry models and kind helpers for the runtime tape."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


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


def coerce_kind(kind: TapeEntryKind | str) -> TapeEntryKind | str:
    if isinstance(kind, TapeEntryKind):
        return kind
    try:
        return TapeEntryKind(kind)
    except ValueError:
        return kind


def entry_kind(entry: TapeEntry) -> TapeEntryKind | str:
    return coerce_kind(entry.kind)


def is_replay_kind(kind: TapeEntryKind | str) -> bool:
    return coerce_kind(kind) in ReplayEntryKind


__all__ = [
    "_PRUNE_PLACEHOLDER",
    "ReplayEntryKind",
    "TapeEntry",
    "TapeEntryKind",
    "coerce_kind",
    "entry_kind",
    "is_replay_kind",
]
