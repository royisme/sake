"""Context size accounting for ``AgentSession``.

The harness owns when to compact, but the counting mechanics are independent of
turn orchestration. Keeping them here keeps ``session.py`` focused on session
lifecycle while preserving the existing public ``AgentSession`` methods.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from sake.agent.runtime import RuntimeSession, TapeEntryKind
from sake.agent.runtime.context import AttachmentDigest, attachment_digest
from sake.agent.runtime.tokens import estimate_text_tokens

# Fallback context window when the model is unknown to the registry. Matches the
# TUI status bar's context window so model-aware triggers and on-screen
# percentages agree.
DEFAULT_CONTEXT_WINDOW = 200_000

_CONTEXT_KEYS = (
    "system",
    "tools",
    "memory",
    "goal",
    "user",
    "assistant",
    "tool",
    "compaction",
)

_PROVIDER_CONTEXT_KINDS = {
    TapeEntryKind.SYSTEM,
    TapeEntryKind.USER,
    TapeEntryKind.ASSISTANT,
    TapeEntryKind.TOOL_RESULT,
    TapeEntryKind.COMPACTION,
}


@dataclass(frozen=True)
class _PromptTokenAnchor:
    prompt_tokens: int
    tail_start_id: int | None
    model: str | None
    static_signature: tuple[object, ...]
    sent_attachments: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class ContextWindow:
    """A per-checkpoint snapshot of the provider-context token budget.

    Frozen so a compaction checkpoint can read it without worrying about
    mid-decision mutation. The breakdown is the expensive (tiktoken) part; a
    compaction checkpoint computes it once via :func:`snapshot` and threads the
    same value through every token-based decision (``should_compact``,
    ``projected_context_fits``, …) instead of re-walking the tape per check.

    Internal to the budget/compaction layer — the public ``AgentSession`` face
    still exposes ``estimate_context_tokens() -> int``.
    """

    breakdown: dict[str, int]
    total: int
    model: str | None


def snapshot(session: RuntimeSession, model: str | None) -> ContextWindow:
    """Compute the current ``ContextWindow`` (the single per-checkpoint cost).

    This is the one place a compaction checkpoint should pay for a token
    estimate; consumers pass the result around rather than recomputing.
    """
    breakdown = context_token_breakdown(session, model)
    return ContextWindow(
        breakdown=breakdown,
        total=sum(breakdown.values()),
        model=model,
    )


def estimate_context_tokens(session: RuntimeSession, model: str | None) -> int:
    """Return the estimated provider-context size in tokens."""
    return sum(context_token_breakdown(session, model).values())


def context_token_breakdown(
    session: RuntimeSession,
    model: str | None,
) -> dict[str, int]:
    """Return per-category token counts used by compaction triggers."""
    anchor = _latest_prompt_token_anchor(session, model)
    static_signature = session.context_builder.static_signature()
    attachments = _resolve_attachments(session)
    if (
        anchor is None
        or anchor.model != model
        or anchor.static_signature != static_signature
        or anchor.sent_attachments
        != _sent_digest(attachment_digest(attachments), anchor.tail_start_id)
    ):
        return _estimated_context_token_breakdown(
            session, model, attachments=attachments
        )

    sent = _estimated_context_token_breakdown(
        session,
        model,
        attachments=attachments,
        include_static=True,
        max_entry_id=(
            anchor.tail_start_id - 1 if anchor.tail_start_id is not None else None
        ),
    )
    sent = _scale_counts_to_total(sent, anchor.prompt_tokens)
    tail = _estimated_context_token_breakdown(
        session,
        model,
        attachments=attachments,
        include_static=False,
        min_entry_id=anchor.tail_start_id,
    )
    return {key: sent.get(key, 0) + tail.get(key, 0) for key in _CONTEXT_KEYS}


def context_breakdown(session: RuntimeSession) -> dict[str, int]:
    """Return raw per-category character counts mirroring token accounting."""
    tool_specs = session.tools.model_specs() if session.tools else []
    entries = session.tape.provider_entries()
    attachments = _resolve_attachments(session)
    counts: dict[str, int] = {
        "system": len(session.config.system_prompt),
        "tools": len(json.dumps(tool_specs)) if tool_specs else 0,
        "memory": 0,
        "goal": len(session.config.goal_context),
        "user": 0,
        "assistant": 0,
        "tool": 0,
        "compaction": 0,
    }
    for entry in entries:
        if entry.kind == TapeEntryKind.USER:
            counts["memory"] += len(attachments.get(entry.id, ""))
            counts["user"] += len(str(entry.payload.get("content", "")))
        elif entry.kind == TapeEntryKind.ASSISTANT:
            message = entry.payload.get("message", {})
            if isinstance(message, dict):
                counts["assistant"] += len(str(message.get("content") or ""))
        elif entry.kind == TapeEntryKind.TOOL_RESULT:
            counts["tool"] += len(str(entry.payload.get("content", "")))
        elif entry.kind == TapeEntryKind.COMPACTION:
            counts["memory"] += len(attachments.get(entry.id, ""))
            counts["compaction"] += len(str(entry.payload.get("content", "")))
    return counts


def _latest_prompt_token_anchor(
    session: RuntimeSession,
    model: str | None,
) -> _PromptTokenAnchor | None:
    visible = session.tape.provider_entries()
    visible_ids = {entry.id for entry in visible}
    entries = session.tape.entries
    static_signature = session.context_builder.last_static_signature
    for index in range(len(entries) - 1, -1, -1):
        entry = entries[index]
        if entry.kind in (TapeEntryKind.PRUNE, TapeEntryKind.COMPACTION):
            return None
        if entry.kind != TapeEntryKind.USAGE:
            continue
        payload_model = entry.payload.get("model")
        usage = entry.payload.get("usage")
        if not isinstance(usage, dict):
            continue
        prompt_tokens = usage.get("prompt_tokens")
        if not isinstance(prompt_tokens, int) or prompt_tokens < 0:
            continue
        tail_start_id: int | None = None
        for previous in range(index - 1, -1, -1):
            prev = entries[previous]
            if prev.kind not in _PROVIDER_CONTEXT_KINDS:
                continue
            tail_start_id = prev.id
            break
        if tail_start_id is None:
            # No provider entry precedes this usage (hand-built/restored tape):
            # the first provider entry after it is the unsent tail, so the
            # sent/tail halves still partition the visible entries exactly once.
            for following in range(index + 1, len(entries)):
                nxt = entries[following]
                if nxt.kind not in _PROVIDER_CONTEXT_KINDS:
                    continue
                tail_start_id = nxt.id
                break
        if tail_start_id is not None and tail_start_id not in visible_ids:
            continue
        sent_attachments = session.context_builder.usage_attachments.get(entry.id)
        if sent_attachments is None and not any(
            e.id < entry.id
            and (e.payload.get("memory_refs") or e.payload.get("memory_directory"))
            for e in entries[:index]
        ):
            sent_attachments = ()
        if (
            static_signature is None
            or payload_model is None
            or sent_attachments is None
        ):
            continue
        return _PromptTokenAnchor(
            prompt_tokens=prompt_tokens,
            tail_start_id=tail_start_id,
            model=payload_model if isinstance(payload_model, str) else None,
            static_signature=static_signature,
            sent_attachments=_sent_digest(sent_attachments, tail_start_id),
        )
    return None


def _resolve_attachments(session: RuntimeSession) -> dict[int, str]:
    resolver = session.context_builder.memory_attachment_resolver
    if resolver is None:
        return {}
    return dict(resolver(session.tape.provider_entries()))


def _sent_digest(
    digest: AttachmentDigest, tail_start_id: int | None
) -> AttachmentDigest:
    """Attachment fingerprints of entries already sent when the anchor was recorded."""
    return tuple(
        item for item in digest if tail_start_id is None or item[0] < tail_start_id
    )


_IMAGE_TOKEN_ESTIMATE = 1000


def _entry_image_count(payload: dict[str, object]) -> int:
    raw = payload.get("images")
    return len(raw) if isinstance(raw, list) else 0


def _estimated_context_token_breakdown(
    session: RuntimeSession,
    model: str | None,
    *,
    attachments: dict[int, str],
    include_static: bool = True,
    min_entry_id: int | None = None,
    max_entry_id: int | None = None,
) -> dict[str, int]:
    counts: dict[str, int] = dict.fromkeys(_CONTEXT_KEYS, 0)
    if include_static:
        tool_specs = session.tools.model_specs() if session.tools else []
        system, goal, task = session.context_builder.static_sections()
        counts["system"] = estimate_text_tokens(system, model)
        counts["tools"] = (
            estimate_text_tokens(json.dumps(tool_specs), model) if tool_specs else 0
        )
        counts["goal"] = estimate_text_tokens(goal, model) + estimate_text_tokens(
            task, model
        )

    entries = session.tape.provider_entries()
    for entry in entries:
        if min_entry_id is not None and entry.id < min_entry_id:
            continue
        if max_entry_id is not None and entry.id > max_entry_id:
            continue
        if entry.kind == TapeEntryKind.USER:
            attachment = attachments.get(entry.id, "")
            if attachment:
                counts["memory"] += estimate_text_tokens(attachment, model)
            counts["user"] += estimate_text_tokens(
                str(entry.payload.get("content", "")),
                model,
            ) + (_entry_image_count(entry.payload) * _IMAGE_TOKEN_ESTIMATE)
        elif entry.kind == TapeEntryKind.ASSISTANT:
            message = entry.payload.get("message", {})
            if isinstance(message, dict):
                counts["assistant"] += estimate_text_tokens(
                    json.dumps(message, sort_keys=True, default=str),
                    model,
                )
        elif entry.kind == TapeEntryKind.TOOL_RESULT:
            counts["tool"] += estimate_text_tokens(
                str(entry.payload.get("content", "")),
                model,
            ) + (_entry_image_count(entry.payload) * _IMAGE_TOKEN_ESTIMATE)
        elif entry.kind == TapeEntryKind.COMPACTION:
            counts["memory"] += estimate_text_tokens(
                attachments.get(entry.id, ""), model
            )
            counts["compaction"] += estimate_text_tokens(
                str(entry.payload.get("content", "")),
                model,
            )
    return counts


def _scale_counts_to_total(counts: dict[str, int], target: int) -> dict[str, int]:
    if target <= 0:
        return dict.fromkeys(_CONTEXT_KEYS, 0)
    estimated = sum(counts.values())
    if estimated <= 0:
        scaled: dict[str, int] = dict.fromkeys(_CONTEXT_KEYS, 0)
        scaled["system"] = target
        return scaled

    raw = {key: (counts.get(key, 0) * target) / estimated for key in _CONTEXT_KEYS}
    scaled = {key: math.floor(value) for key, value in raw.items()}
    remainder = target - sum(scaled.values())
    for key, _value in sorted(
        raw.items(),
        key=lambda item: item[1] - math.floor(item[1]),
        reverse=True,
    ):
        if remainder <= 0:
            break
        scaled[key] += 1
        remainder -= 1
    return scaled
