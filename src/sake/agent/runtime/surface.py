"""Pure surface projection and tool-pairing invariants over immutable tape entries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sake.agent.runtime.tape import ReplayEntryKind, TapeEntry, TapeEntryKind
from sake.provider.types import ImageAttachment, Message, Role

PRUNE_PLACEHOLDER = "[output pruned to reclaim context]"
_REPLAY_VALUES = frozenset(kind.value for kind in ReplayEntryKind)


def _call_id(entry: TapeEntry) -> str:
    raw = entry.payload.get("tool_call_id")
    return str(raw) if raw is not None else ""


def _assistant_call_ids(entry: TapeEntry) -> list[str]:
    message = entry.payload.get("message")
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list):
        return []
    return [str(c["id"]) for c in calls if isinstance(c, dict) and c.get("id")]


def hydrate_prune_state(entries: Sequence[TapeEntry]) -> tuple[int, frozenset[str]]:
    """Fold persistent PRUNE entries into ``(pruned_before_id, protected_tools)``."""
    before_id = 0
    protected: set[str] = set()
    for entry in entries:
        if entry.kind_value != TapeEntryKind.PRUNE:
            continue
        raw_before = entry.payload.get("before_id")
        if isinstance(raw_before, int) and not isinstance(raw_before, bool):
            before_id = max(before_id, raw_before)
        raw_tools = entry.payload.get("protected_tools")
        if isinstance(raw_tools, (list, tuple, set, frozenset)):
            protected.update(str(name) for name in raw_tools)
    return before_id, frozenset(protected)


def resolve_lineage(
    entries: Sequence[TapeEntry], target_id: int | None
) -> list[TapeEntry]:
    """Return active branch ancestry from root to ``target_id``."""
    by_id = {entry.id: entry for entry in entries}
    ancestry: list[TapeEntry] = []
    seen: set[int] = set()
    current = target_id
    while current is not None and current not in seen and (e := by_id.get(current)):
        ancestry.append(e)
        seen.add(current)
        current = e.parent_id
    ancestry.reverse()
    return ancestry


def resolve_compaction_source_ids(
    compaction_entry: TapeEntry, ancestry: Sequence[TapeEntry]
) -> list[int]:
    """Return replaced entry ids for ``compaction_entry``, deriving legacy gaps."""
    raw = compaction_entry.payload.get("source_entry_ids")
    if isinstance(raw, list):
        return [i for i in raw if isinstance(i, int) and not isinstance(i, bool)]
    keep_from = int(compaction_entry.payload.get("keep_from_id", 0))
    replay = _REPLAY_VALUES - {
        TapeEntryKind.SYSTEM.value,
        TapeEntryKind.COMPACTION.value,
    }
    return [e.id for e in ancestry if e.kind_value in replay and e.id < keep_from]


def _prune_entry(
    entry: TapeEntry, before_id: int, protected: frozenset[str]
) -> TapeEntry:
    if (
        entry.kind_value != TapeEntryKind.TOOL_RESULT
        or entry.id >= before_id
        or entry.payload.get("tool_name") in protected
        or entry.payload.get("content") == PRUNE_PLACEHOLDER
    ):
        return entry
    metadata = {**(entry.payload.get("metadata") or {}), "pruned": True}
    payload = {**entry.payload, "content": PRUNE_PLACEHOLDER, "metadata": metadata}
    return entry.model_copy(update={"payload": payload})


def _repair_compaction_pairing(visible: list[TapeEntry]) -> list[TapeEntry]:
    open_calls: dict[str, int] = {}
    unclosed: dict[int, set[str]] = {}
    kept: list[TapeEntry] = []
    for entry in visible:
        if entry.kind_value == TapeEntryKind.TOOL_RESULT:
            if (cid := _call_id(entry)) and cid in open_calls:
                open_calls.pop(cid)
                kept.append(entry)
            continue
        for cid, pos in open_calls.items():
            unclosed.setdefault(pos, set()).add(cid)
        open_calls.clear()
        pos = len(kept)
        kept.append(entry)
        if entry.kind_value == TapeEntryKind.ASSISTANT:
            for cid in _assistant_call_ids(entry):
                open_calls[cid] = pos
    for pos, drop_ids in unclosed.items():
        msg = kept[pos].payload.get("message")
        calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if isinstance(msg, dict) and isinstance(calls, list):
            rest = [c for c in calls if str((c or {}).get("id", "")) not in drop_ids]
            new_msg = {k: v for k, v in msg.items() if k != "tool_calls"}
            if rest:
                new_msg["tool_calls"] = rest
            payload = {**kept[pos].payload, "message": new_msg}
            kept[pos] = kept[pos].model_copy(update={"payload": payload})
    return kept


def project_provider_entries(
    entries: Sequence[TapeEntry],
    active_leaf_id: int | None,
    *,
    pruned_before_id: int = 0,
    protected_tools: frozenset[str] = frozenset(),
) -> list[TapeEntry]:
    """Project persisted tape entries into provider-visible replay entries."""
    h_before, h_protected = hydrate_prune_state(entries)
    before_id = max(pruned_before_id, h_before)
    protected = protected_tools | h_protected
    ancestry = resolve_lineage(entries, active_leaf_id)
    latest = next(
        (e for e in reversed(ancestry) if e.kind_value == TapeEntryKind.COMPACTION),
        None,
    )
    if latest is None:
        visible = [e for e in ancestry if e.kind_value in _REPLAY_VALUES]
    else:
        keep_from = int(latest.payload.get("keep_from_id", 0))
        tail = [
            e
            for e in ancestry
            if e.kind_value in _REPLAY_VALUES
            and e.kind_value != TapeEntryKind.COMPACTION
            and (e.id >= keep_from or e.id > latest.id)
        ]
        visible = _repair_compaction_pairing([latest, *tail])
    if before_id <= 0:
        return visible
    return [_prune_entry(e, before_id, protected) for e in visible]


def _parse_images(payload: Mapping[str, Any]) -> list[ImageAttachment] | None:
    raw = payload.get("images")
    if not isinstance(raw, list) or not raw:
        return None
    return [ImageAttachment.model_validate(item) for item in raw]


def entries_to_messages(
    entries: Sequence[TapeEntry],
    *,
    memory_attachments: Mapping[int, str] | None = None,
) -> list[Message]:
    """Convert projected replay entries into provider ``Message`` instances."""
    out: list[Message] = []
    for entry in entries:
        kind = entry.kind_value
        if kind in (TapeEntryKind.SYSTEM, TapeEntryKind.USER, TapeEntryKind.COMPACTION):
            role = Role.SYSTEM if kind == TapeEntryKind.SYSTEM else Role.USER
            images = (
                _parse_images(entry.payload) if kind == TapeEntryKind.USER else None
            )
            content = str(entry.payload["content"])
            if (
                kind != TapeEntryKind.SYSTEM
                and memory_attachments
                and (attachment := memory_attachments.get(entry.id))
            ):
                content = f"{attachment}\n\n{content}" if content else attachment
            out.append(Message(role=role, content=content, images=images))
        elif kind == TapeEntryKind.ASSISTANT:
            out.append(Message.model_validate(entry.payload["message"]))
        elif kind == TapeEntryKind.TOOL_RESULT:
            out.append(
                Message(
                    role=Role.TOOL,
                    tool_call_id=_call_id(entry) or None,
                    content=str(entry.payload.get("content", "")),
                    images=_parse_images(entry.payload),
                )
            )
    return out


def project_provider_messages(
    entries: Sequence[TapeEntry],
    active_leaf_id: int | None,
    *,
    pruned_before_id: int = 0,
    protected_tools: frozenset[str] = frozenset(),
    memory_attachments: Mapping[int, str] | None = None,
) -> list[Message]:
    """Deterministically project persisted entries into provider messages."""
    projected = project_provider_entries(
        entries,
        active_leaf_id,
        pruned_before_id=pruned_before_id,
        protected_tools=protected_tools,
    )
    return entries_to_messages(projected, memory_attachments=memory_attachments)


def is_tool_pairing_balanced(entries: Sequence[TapeEntry]) -> bool:
    """Return whether all assistant tool calls and tool results in ``entries`` pair."""
    pending: list[str] = []
    for entry in entries:
        if entry.kind_value not in _REPLAY_VALUES:
            continue
        if entry.kind_value == TapeEntryKind.ASSISTANT:
            if pending:
                return False
            pending.extend(_assistant_call_ids(entry))
        elif entry.kind_value == TapeEntryKind.TOOL_RESULT:
            cid = _call_id(entry)
            if not cid or cid not in pending:
                return False
            pending.remove(cid)
        elif pending:
            return False
    return not pending


def _cut_splits_pair(head: Sequence[TapeEntry], tail: Sequence[TapeEntry]) -> bool:
    pending: list[str] = []
    for entry in head:
        if entry.kind_value == TapeEntryKind.ASSISTANT:
            pending = _assistant_call_ids(entry)
        elif entry.kind_value == TapeEntryKind.TOOL_RESULT:
            if (cid := _call_id(entry)) and cid in pending:
                pending.remove(cid)
        elif entry.kind_value in _REPLAY_VALUES:
            pending.clear()
    if pending:
        return True
    opened: list[str] = []
    for entry in tail:
        if entry.kind_value == TapeEntryKind.ASSISTANT:
            opened.extend(_assistant_call_ids(entry))
        elif entry.kind_value == TapeEntryKind.TOOL_RESULT:
            cid = _call_id(entry)
            if not cid or cid not in opened:
                return True
            opened.remove(cid)
    return False


def find_balanced_cut_index(
    entries: Sequence[TapeEntry], candidate_index: int
) -> int | None:
    """Find a cut index near ``candidate_index`` that never splits a tool pair."""
    if not entries or candidate_index <= 0 or candidate_index >= len(entries):
        return None
    indices = [
        *range(candidate_index, 0, -1),
        *range(candidate_index + 1, len(entries)),
    ]
    for idx in indices:
        if not _cut_splits_pair(entries[:idx], entries[idx:]):
            return idx
    return None


AUTO_INJECTED_SOURCES: frozenset[str] = frozenset({"pre_stop", "loop_redirect"})


def injected_user_sources(
    entries: Sequence[TapeEntry], lineage_ids: set[int]
) -> dict[int, str | None]:
    """Map injected USER entry ids on ``lineage_ids`` to their source."""
    injected: dict[int, str | None] = {}
    for idx, entry in enumerate(entries):
        if (
            entry.kind_value != TapeEntryKind.EVENT
            or entry.payload.get("type") != "steering.injected"
        ):
            continue
        data = entry.payload.get("data")
        raw_count = data.get("count", 0) if isinstance(data, dict) else 0
        count = (
            raw_count
            if isinstance(raw_count, int) and not isinstance(raw_count, bool)
            else 0
        )
        if count <= 0:
            continue
        raw_source = data.get("source") if isinstance(data, dict) else None
        source = raw_source if isinstance(raw_source, str) else None
        matched: list[int] = []
        for prev in reversed(entries[:idx]):
            kind = prev.kind_value
            if kind == TapeEntryKind.USER:
                if prev.id in lineage_ids:
                    matched.append(prev.id)
                    if len(matched) == count:
                        break
            elif kind in (
                TapeEntryKind.ASSISTANT,
                TapeEntryKind.TOOL_RESULT,
                TapeEntryKind.COMPACTION,
            ):
                break
        for uid in matched:
            injected[uid] = source
    return injected
