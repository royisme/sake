"""Composer input history sourced lazily from the active session tape."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sake.agent.runtime.surface import AUTO_INJECTED_SOURCES, injected_user_sources
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.host.continuation import GOAL_CONTINUATION_PROMPT

_UNSET = object()


def auto_nudge_ids(entries: Sequence[TapeEntry], lineage_ids: set[int]) -> set[int]:
    """Return USER entry ids injected by ``pre_stop`` auto-nudges."""
    sources = injected_user_sources(entries, lineage_ids)
    return {
        uid for uid, source in sources.items() if source in AUTO_INJECTED_SOURCES
    }


def history_entries(entries: Sequence[TapeEntry], auto_ids: set[int]) -> list[str]:
    """Filter lineage entries into deduplicated user prompt history (oldest first)."""
    items: list[str] = []
    for entry in entries:
        if entry.kind_value != TapeEntryKind.USER or entry.id in auto_ids:
            continue
        text = entry.payload.get("content")
        if not isinstance(text, str) or not text.strip():
            continue
        if (
            text.startswith(("<system-reminder>", "<skill "))
            or text == GOAL_CONTINUATION_PROMPT
        ):
            continue
        if not items or items[-1] != text:
            items.append(text)
    return items


def _owner_of(runtime: Any) -> tuple[Any, Any] | None:
    tape = getattr(getattr(runtime, "record", None), "tape", None)
    return (runtime, tape) if runtime is not None and tape is not None else None


class InputHistory:
    """Browse state for one Composer; snapshot taken lazily on first Up."""

    def __init__(self) -> None:
        self.reset()

    @property
    def browsing(self) -> bool:
        """True while recalling a historical entry instead of editing a draft."""
        return self._shown is not None

    def _same_owner(self, owner: tuple[Any, Any] | None) -> bool:
        return (
            self._owner is not None
            and owner is not None
            and self._owner[0] is owner[0]
            and self._owner[1] is owner[1]
        )

    def older(self, runtime: Any, current: str) -> str | None:
        """Step toward older entries; returns ``None`` if empty or at oldest."""
        self.note_text(current)
        owner = _owner_of(runtime)
        if not self._same_owner(owner):
            self.reset()
        if not self.browsing:
            if owner is None:
                return None
            lineage = owner[1].lineage()
            raw = getattr(owner[1], "entries", lineage)
            nudge_ids = auto_nudge_ids(raw, {e.id for e in lineage})
            items = history_entries(lineage, nudge_ids)
            if not items:
                return None
            self._items, self._idx = items, len(items) - 1
            self._draft, self._owner = current, owner
            self._shown = items[self._idx]
            return self._shown
        if self._idx <= 0:
            return None
        self._idx -= 1
        self._shown = self._items[self._idx]
        return self._shown

    def newer(self, runtime: Any = _UNSET, current: str | None = None) -> str | None:
        """Step toward newer entries, restoring the draft past the newest entry."""
        if current is not None:
            self.note_text(current)
        if not self.browsing:
            return None
        if runtime is not _UNSET and not self._same_owner(_owner_of(runtime)):
            self.reset()
            return None
        if self._idx < len(self._items) - 1:
            self._idx += 1
            self._shown = self._items[self._idx]
            return self._shown
        draft = self._draft
        self.reset()
        return draft

    def note_text(self, text: str) -> None:
        """Exit browse mode when the user edits recalled text."""
        if self._shown is not None and text != self._shown:
            self.reset()

    def reset(self) -> None:
        """Clear browse state and cached snapshot."""
        self._items: list[str] = []
        self._idx: int = -1
        self._draft: str = ""
        self._shown: str | None = None
        self._owner: tuple[Any, Any] | None = None


__all__ = ["InputHistory", "auto_nudge_ids", "history_entries"]
