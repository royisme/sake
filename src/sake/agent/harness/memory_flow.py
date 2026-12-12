"""Automatic memory recall, trust gating, and attachment resolution for a session."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from sake.agent.loop.types import QueuedUserMessage, UserQueueItem
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.agent.runtime.types import RecalledText
from sake.provider.types import ImageAttachment


def auto_memory_eligible(owner: Any) -> bool:
    """Return whether automatic memory recall, recording, and projection are active.

    A session authorized by the on-disk trust record (it carries a live
    ``_trust_decision_fn``) stays eligible only while that record still says
    trusted; a deleted, corrupt, or mismatched record fails closed.
    """
    meta = getattr(getattr(owner, "record", None), "meta", None)
    if getattr(meta, "internal", False):
        return False
    if getattr(owner, "trusted", False) is not True:
        return False
    trust_fn = getattr(owner, "_trust_decision_fn", None)
    return trust_fn is None or trust_fn() is True


def recall_query(text: str, images: Sequence[ImageAttachment] | None) -> str:
    """Return the text to recall against for a user message."""
    if not text.strip() and images:
        return " ".join(img.placeholder_text() for img in images)
    return text


def _frozen_directory(entry: TapeEntry) -> str:
    raw = entry.payload.get("memory_directory")
    return raw if isinstance(raw, str) else ""


def has_frozen_directory(entries: Sequence[TapeEntry]) -> bool:
    """Whether any visible USER/COMPACTION entry already carries a snapshot."""
    return any(_frozen_directory(entry) for entry in entries)


def resolve_memory_attachments(owner: Any, entries: Sequence[Any]) -> dict[int, str]:
    """Resolve visible USER tape entries' memory refs against store and trust state."""
    if not auto_memory_eligible(owner):
        return {}
    provider = getattr(owner, "memory_provider", None)
    resolve_fn = getattr(provider, "resolve_entry_attachment", None)
    if provider is None or resolve_fn is None:
        return {}
    attachments: dict[int, str] = {}
    for entry in entries:
        if entry.kind not in (TapeEntryKind.USER, TapeEntryKind.COMPACTION):
            continue
        raw_refs = entry.payload.get("memory_refs")
        refs = raw_refs if isinstance(raw_refs, list) else ()
        directory = _frozen_directory(entry)
        if not refs and not directory:
            continue
        try:
            block = resolve_fn(refs, directory=directory, trusted=True)
        except (OSError, ValueError):
            continue
        if block:
            attachments[entry.id] = block
    return attachments


async def _visible_valid_ref_keys(
    provider: Any, visible: Sequence[Any]
) -> set[tuple[str, str]]:
    raw_refs: list[Mapping[str, Any]] = []
    for entry in visible:
        if entry.kind != TapeEntryKind.USER:
            continue
        entry_refs = entry.payload.get("memory_refs")
        if isinstance(entry_refs, list):
            raw_refs.extend(r for r in entry_refs if isinstance(r, Mapping))
    if not raw_refs:
        return set()
    valid_fn = getattr(provider, "valid_ref_keys", None)
    if valid_fn is not None:
        try:
            return set(await asyncio.to_thread(valid_fn, raw_refs))
        except (OSError, ValueError):
            return set()
    return {
        (str(ref["scope"]), str(ref["slug"]))
        for ref in raw_refs
        if isinstance(ref.get("scope"), str) and isinstance(ref.get("slug"), str)
    }


async def recall_refs_payload(
    owner: Any,
    query: str,
    visible: Sequence[Any],
    *,
    extra_seen: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]] | None:
    """Recall store-verified refs not already visible on the tape."""
    seen = await _visible_valid_ref_keys(owner.memory_provider, visible)
    seen |= extra_seen or set()
    try:
        recalled = await owner.memory_provider.recall_refs(query, exclude=seen)
    except (OSError, ValueError) as exc:
        owner.session.tape.append_event(
            "memory.recall_failed", {"error_type": type(exc).__name__}
        )
        return None
    if not auto_memory_eligible(owner):
        return None
    return [ref.model_dump(mode="json") for ref in recalled] or None


async def render_directory(owner: Any) -> str:
    """Render the sanitized lesson directory to freeze onto a USER entry."""
    render = getattr(owner.memory_provider, "render_directory_snapshot", None)
    if render is None:
        return ""
    try:
        return str(await asyncio.to_thread(render))
    except (OSError, ValueError):
        return ""


async def refreeze_directory_after_compaction(owner: Any, entry: TapeEntry) -> None:
    """Re-attach the directory when preflight compaction made the unsent USER the first.

    Compaction may drop the only USER entry that carried the snapshot. The new
    entry has not reached the provider yet, so freezing it now is cache-safe.
    """
    visible = owner.session.tape.provider_entries()
    users = [e for e in visible if e.kind == TapeEntryKind.USER]
    if not users or users[0].id != entry.id or has_frozen_directory(visible):
        return
    if directory := await render_directory(owner):
        owner.session.tape.freeze_memory_directory(entry.id, directory)


async def freeze_directory_on_compaction(owner: Any, entry: TapeEntry) -> None:
    """Carry the directory on a fresh COMPACTION entry when no visible entry has it.

    Compaction projects without attachments, so the snapshot never reaches the
    next summary; the kept USER entries stay byte-identical.
    """
    if owner.memory_provider is None or not auto_memory_eligible(owner):
        return
    if has_frozen_directory(owner.session.tape.provider_entries()):
        return
    if directory := await render_directory(owner):
        owner.session.tape.freeze_memory_directory(entry.id, directory)


async def recall_for_follow_ups(
    owner: Any, items: list[UserQueueItem]
) -> list[UserQueueItem]:
    """Attach recalled refs to queued user follow-ups (not to pre-stop nudges)."""
    if not items or owner.memory_provider is None or not auto_memory_eligible(owner):
        return items
    visible = owner.session.tape.provider_entries()
    seen: set[tuple[str, str]] = set()
    out: list[UserQueueItem] = []
    for item in items:
        if isinstance(item, str):
            text, images = item, None
        else:
            text, images = item.text, item.images
        refs = await recall_refs_payload(
            owner, recall_query(text, images), visible, extra_seen=seen
        )
        if not refs:
            out.append(item)
            continue
        seen |= {(str(r["scope"]), str(r["slug"])) for r in refs}
        recalled = RecalledText(text, tuple(refs))
        out.append(
            recalled
            if isinstance(item, str)
            else replace(item, text=recalled)
            if isinstance(item, QueuedUserMessage)
            else item
        )
    return out
