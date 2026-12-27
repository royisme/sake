"""Render verbatim user messages preserved across compaction."""

from __future__ import annotations

from collections.abc import Sequence

from sake.agent.runtime.compaction.llm import format_entry_images
from sake.agent.runtime.surface import AUTO_INJECTED_SOURCES, injected_user_sources
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.agent.runtime.tokens import estimate_text_tokens

USER_MESSAGES_MAX_TOKENS = 20_000
_HEADER = "[User messages so far, verbatim, oldest first]"
_TRUNCATED = "...[truncated]"


def render_user_messages(
    entries: Sequence[TapeEntry],
    lineage: Sequence[TapeEntry],
    *,
    before_id: int,
    max_tokens: int = USER_MESSAGES_MAX_TOKENS,
    model: str | None = None,
) -> str:
    """Render user messages before ``before_id`` within a token budget."""
    lineage_ids = {entry.id for entry in lineage}
    injected = injected_user_sources(entries, lineage_ids)
    candidates: list[str] = []
    for entry in lineage:
        if (
            entry.kind_value != TapeEntryKind.USER
            or entry.id >= before_id
            or injected.get(entry.id) in AUTO_INJECTED_SOURCES
        ):
            continue
        body = _user_message_body(entry)
        if body:
            candidates.append(body)
    selected: list[str] = []
    remaining = max_tokens
    for body in reversed(candidates):
        cost = estimate_text_tokens(body, model)
        if cost <= remaining:
            selected.append(body)
            remaining -= cost
            continue
        truncated = _truncate_body(body, remaining, model)
        if truncated is not None:
            selected.append(truncated)
        break
    if not selected:
        return ""
    selected.reverse()
    blocks = "\n".join(f"<user-message>\n{body}\n</user-message>" for body in selected)
    return f"{_HEADER}\n{blocks}"


def _user_message_body(entry: TapeEntry) -> str:
    text = str(entry.payload.get("content", ""))
    note = format_entry_images(entry.payload)
    return f"{text} {note}".strip() if note else text


def _truncate_body(body: str, budget: int, model: str | None) -> str | None:
    if estimate_text_tokens(_TRUNCATED, model) > budget:
        return None
    low, high = 0, len(body)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_text_tokens(body[:mid] + _TRUNCATED, model) <= budget:
            low = mid
        else:
            high = mid - 1
    return body[:low] + _TRUNCATED
