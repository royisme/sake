"""Composer input history sourced lazily from the active session tape."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from sake.agent.runtime.surface import AUTO_INJECTED_SOURCES, injected_user_sources
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.host.continuation import GOAL_CONTINUATION_PROMPT

_UNSET = object()
MAX_DRAFTS = 10
_MAX_SESSIONS = 30


def auto_nudge_ids(entries: Sequence[TapeEntry], lineage_ids: set[int]) -> set[int]:
    """Return USER entry ids injected by ``pre_stop`` auto-nudges."""
    sources = injected_user_sources(entries, lineage_ids)
    return {uid for uid, source in sources.items() if source in AUTO_INJECTED_SOURCES}


def history_entries(entries: Sequence[TapeEntry], auto_ids: set[int]) -> list[str]:
    """Filter lineage entries into deduplicated user prompt history (oldest first)."""
    items: list[str] = []
    for entry in entries:
        if entry.kind_value != TapeEntryKind.USER or entry.id in auto_ids:
            continue
        shell = entry.payload.get("shell")
        text = (
            f"! {shell.get('command', '')}"
            if isinstance(shell, dict)
            else entry.payload.get("content")
        )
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


def tape_prompts(tape: Any) -> list[str]:
    """Return the user prompts on ``tape``, oldest first."""
    lineage = tape.lineage()
    entries = getattr(tape, "entries", lineage)
    return history_entries(lineage, auto_nudge_ids(entries, {e.id for e in lineage}))


def saved_prompts(store: Any, current_id: str) -> list[str]:
    """Return prompts from this workspace's other sessions, newest first."""
    prompts: list[str] = []
    for meta in store.list()[:_MAX_SESSIONS]:
        if meta.id == current_id:
            continue
        try:
            tape = store.load(meta.id).tape
        except (OSError, ValueError):
            continue
        prompts.extend(reversed(tape_prompts(tape)))
    return prompts


def _owner_of(runtime: Any) -> tuple[Any, Any] | None:
    tape = getattr(getattr(runtime, "record", None), "tape", None)
    return (runtime, tape) if runtime is not None and tape is not None else None


class InputHistory:
    """Browse state for one Composer; snapshot taken lazily on first Up."""

    def __init__(self) -> None:
        # Cleared drafts as ``(tape, prompts already sent, text)``.
        self._drafts: list[tuple[Any, int, str]] = []
        # Prompts from other sessions, oldest first, and the tape they precede.
        self._earlier: tuple[Any, list[str]] = (None, [])
        self.reset()

    async def load_earlier(self, runtime: Any) -> None:
        """Read prompts from the workspace's other sessions, once per session."""
        owner, store = _owner_of(runtime), getattr(runtime, "store", None)
        if owner is None or store is None or self._earlier[0] is owner[1]:
            return
        prompts = await asyncio.to_thread(saved_prompts, store, runtime.record.meta.id)
        self._earlier = (owner[1], prompts[::-1])

    def _recall_items(self, runtime: Any, tape: Any) -> list[str]:
        earlier = self._earlier[1] if self._earlier[0] is tape else []
        items = [*earlier, *self.prompts(runtime)]
        return [text for i, text in enumerate(items) if i == 0 or items[i - 1] != text]

    def remember_draft(self, runtime: Any, text: str) -> None:
        """Keep a cleared draft so Up can bring it back in this session."""
        owner = _owner_of(runtime)
        if owner is None or not text.strip():
            return
        sent = len(tape_prompts(owner[1]))
        self._drafts = [d for d in self._drafts if d[2] != text][1 - MAX_DRAFTS :]
        self._drafts.append((owner[1], sent, text))

    def prompts(self, runtime: Any) -> list[str]:
        """Return sent prompts with cleared drafts in the order they happened."""
        owner = _owner_of(runtime)
        if owner is None:
            return []
        items = tape_prompts(owner[1])
        for tape, sent, text in reversed(self._drafts):
            if tape is owner[1]:
                items.insert(min(sent, len(items)), text)
        return items

    def shown_as(self, text: str) -> None:
        """Record how the recalled entry reads once its ``!`` prefix is removed."""
        if self._shown is not None:
            self._shown = text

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
            items = self._recall_items(runtime, owner[1])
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


__all__ = [
    "InputHistory",
    "auto_nudge_ids",
    "history_entries",
    "saved_prompts",
    "tape_prompts",
]
