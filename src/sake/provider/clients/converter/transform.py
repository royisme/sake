"""Cross-provider message normalization pipeline."""

from __future__ import annotations

import hashlib
import re
from collections import deque
from dataclasses import dataclass
from typing import Literal

from sake.provider.types.enums import Role
from sake.provider.types.message import ChatCompletionMessageToolCall, Message

ProtocolName = Literal["anthropic", "openai_chat", "openai_responses", "google"]

SYNTHETIC_TOOL_RESULT_CONTENT = "[Tool execution was interrupted or omitted]"
EMPTY_USER_FALLBACK_CONTENT = "(empty)"

_ANTHROPIC_TOOL_ID_RE = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_INVALID_TOOL_ID_CHAR_RE = re.compile(r"[^a-zA-Z0-9_-]")
_ANTHROPIC_TOOL_ID_MAX_LEN = 64


@dataclass(frozen=True)
class TransformPolicy:
    """Protocol constraints applied by ``transform_messages``."""

    protocol: ProtocolName
    include_thinking: bool = False
    normalize_tool_ids: bool = False
    preserve_reasoning_content: bool = True
    repair_tool_pairing: bool = True
    preserve_leading_tool_results: bool = False


def has_meaningful_text(text: str | None) -> bool:
    """Return True if ``text`` contains at least one non-whitespace character."""
    return bool(text and text.strip())


def extract_system_prompt(messages: list[Message]) -> str | None:
    """Join all non-blank system messages with double newlines."""
    parts = [
        msg.content
        for msg in messages
        if msg.role == Role.SYSTEM and has_meaningful_text(msg.content) and msg.content
    ]
    return "\n\n".join(parts) if parts else None


def has_replayable_anthropic_thinking(msg: Message) -> bool:
    """Return True if ``msg`` carries signed or redacted Anthropic thinking blocks."""
    if msg.reasoning_blocks:
        return any(
            block.redacted_data is not None or bool(block.signature)
            for block in msg.reasoning_blocks
        )
    return bool(
        (msg.reasoning_content and msg.reasoning_signature) or msg.redacted_reasoning
    )


def transform_messages(
    messages: list[Message],
    policy: TransformPolicy,
) -> list[Message]:
    """Normalize messages for a target provider protocol without mutating inputs."""
    raw_non_system = [msg for msg in messages if msg.role != Role.SYSTEM]
    had_user = any(msg.role == Role.USER for msg in raw_non_system)
    had_non_system = bool(raw_non_system)
    is_isolated_single_assistant = (
        len(messages) == 1 and messages[0].role == Role.ASSISTANT
    )

    sanitized = _sanitize_messages(messages, policy)
    normalizer = _ToolIdNormalizer(sanitized) if policy.normalize_tool_ids else None

    if policy.repair_tool_pairing:
        transformed = _repair_tool_pairing(
            sanitized,
            normalizer,
            is_isolated_single_assistant=is_isolated_single_assistant,
            preserve_leading_tool_results=policy.preserve_leading_tool_results,
        )
    elif normalizer is not None:
        transformed = _rewrite_tool_ids(sanitized, normalizer)
    else:
        transformed = sanitized

    return _enforce_history_invariants(
        transformed,
        policy=policy,
        had_user=had_user,
        had_non_system=had_non_system,
    )


def _sanitize_messages(
    messages: list[Message],
    policy: TransformPolicy,
) -> list[Message]:
    result: list[Message] = []

    for msg in messages:
        if msg.role == Role.SYSTEM:
            if has_meaningful_text(msg.content):
                result.append(msg.model_copy(deep=True))
            continue

        if msg.role == Role.TOOL:
            result.append(
                msg.model_copy(
                    update={"content": msg.content if msg.content is not None else ""},
                    deep=True,
                )
            )
            continue

        if msg.role == Role.ASSISTANT:
            cleaned = _sanitize_assistant_message(msg, policy)
            if cleaned is not None:
                result.append(cleaned)
            continue

        if has_meaningful_text(msg.content) or msg.images:
            result.append(msg.model_copy(deep=True))

    return result


def _sanitize_assistant_message(
    msg: Message,
    policy: TransformPolicy,
) -> Message | None:
    updates: dict[str, object] = {}
    if policy.protocol != "anthropic":
        updates["reasoning_signature"] = None
        updates["redacted_reasoning"] = None
        updates["reasoning_blocks"] = None
    if not policy.preserve_reasoning_content:
        updates["reasoning_content"] = None

    has_tools = bool(msg.tool_calls)
    has_text = has_meaningful_text(msg.content)
    has_thinking = (
        policy.protocol == "anthropic"
        and policy.include_thinking
        and has_replayable_anthropic_thinking(msg)
    )

    if not has_text and msg.content is not None:
        updates["content"] = None

    if not has_tools and not has_text and not has_thinking:
        if has_meaningful_text(msg.refusal):
            updates["content"] = msg.refusal
        else:
            return None

    return msg.model_copy(update=updates, deep=True)


def _enforce_history_invariants(
    messages: list[Message],
    *,
    policy: TransformPolicy,
    had_user: bool,
    had_non_system: bool,
) -> list[Message]:
    first_non_system_idx = next(
        (idx for idx, msg in enumerate(messages) if msg.role != Role.SYSTEM),
        None,
    )

    if first_non_system_idx is None:
        if had_user or (policy.protocol == "anthropic" and had_non_system):
            return [
                *messages,
                Message(role=Role.USER, content=EMPTY_USER_FALLBACK_CONTENT),
            ]
        return messages

    if (
        policy.protocol == "anthropic"
        and had_user
        and messages[first_non_system_idx].role != Role.USER
    ):
        fallback = Message(role=Role.USER, content=EMPTY_USER_FALLBACK_CONTENT)
        return [
            *messages[:first_non_system_idx],
            fallback,
            *messages[first_non_system_idx:],
        ]

    return messages


class _ToolIdNormalizer:
    def __init__(self, messages: list[Message]) -> None:
        self._mapping: dict[str, str] = {}
        self._used: set[str] = set()
        for msg in messages:
            if msg.role == Role.ASSISTANT and msg.tool_calls:
                for tc in msg.tool_calls:
                    if _ANTHROPIC_TOOL_ID_RE.fullmatch(tc.id):
                        self._used.add(tc.id)
            elif (
                msg.role == Role.TOOL
                and msg.tool_call_id
                and _ANTHROPIC_TOOL_ID_RE.fullmatch(msg.tool_call_id)
            ):
                self._used.add(msg.tool_call_id)

    def normalize(self, raw_id: str) -> str:
        cached = self._mapping.get(raw_id)
        if cached is not None:
            return cached

        if _ANTHROPIC_TOOL_ID_RE.fullmatch(raw_id):
            self._mapping[raw_id] = raw_id
            self._used.add(raw_id)
            return raw_id

        digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:8]
        cleaned = _INVALID_TOOL_ID_CHAR_RE.sub("_", raw_id) or "tool"
        suffix = f"_{digest}"
        prefix_limit = _ANTHROPIC_TOOL_ID_MAX_LEN - len(suffix)
        candidate = f"{cleaned[:prefix_limit]}{suffix}"

        counter = 1
        while candidate in self._used:
            extra_suffix = f"_{digest}_{counter}"
            candidate = (
                f"{cleaned[: _ANTHROPIC_TOOL_ID_MAX_LEN - len(extra_suffix)]}"
                f"{extra_suffix}"
            )
            counter += 1

        self._mapping[raw_id] = candidate
        self._used.add(candidate)
        return candidate

    def allocate_variant(self, base_id: str, blocked: set[str]) -> str:
        counter = 2
        while True:
            suffix = f"__{counter}"
            prefix_limit = _ANTHROPIC_TOOL_ID_MAX_LEN - len(suffix)
            candidate = f"{base_id[:prefix_limit]}{suffix}"
            if candidate not in self._used and candidate not in blocked:
                self._used.add(candidate)
                return candidate
            counter += 1


def _collect_existing_ids(messages: list[Message]) -> set[str]:
    ids: set[str] = set()
    for msg in messages:
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            for tc in msg.tool_calls:
                ids.add(tc.id)
        elif msg.role == Role.TOOL and msg.tool_call_id:
            ids.add(msg.tool_call_id)
    return ids


def _allocate_group_tool_calls(
    tool_calls: list[ChatCompletionMessageToolCall],
    normalizer: _ToolIdNormalizer | None,
    assigned_ids: set[str],
    reserved_ids: set[str],
) -> tuple[list[ChatCompletionMessageToolCall], dict[str, deque[str]]]:
    mapped_calls: list[ChatCompletionMessageToolCall] = []
    pending_by_raw_id: dict[str, deque[str]] = {}

    for tc in tool_calls:
        raw_id = tc.id
        base_id = normalizer.normalize(raw_id) if normalizer is not None else raw_id

        if base_id not in assigned_ids:
            assigned_id = base_id
        elif normalizer is not None:
            assigned_id = normalizer.allocate_variant(
                base_id,
                assigned_ids | reserved_ids,
            )
        else:
            counter = 2
            candidate = f"{base_id}__{counter}"
            while candidate in assigned_ids or candidate in reserved_ids:
                counter += 1
                candidate = f"{base_id}__{counter}"
            assigned_id = candidate

        assigned_ids.add(assigned_id)
        reserved_ids.add(assigned_id)
        mapped_calls.append(tc.model_copy(update={"id": assigned_id}, deep=True))
        pending_by_raw_id.setdefault(raw_id, deque()).append(assigned_id)

    return mapped_calls, pending_by_raw_id


def _repair_tool_pairing(
    messages: list[Message],
    normalizer: _ToolIdNormalizer | None,
    *,
    is_isolated_single_assistant: bool,
    preserve_leading_tool_results: bool,
) -> list[Message]:
    repaired: list[Message] = []
    reserved_ids = _collect_existing_ids(messages)
    assigned_ids: set[str] = set()
    index = 0
    total = len(messages)

    if preserve_leading_tool_results:
        leading_systems: list[Message] = []
        leading_tools: list[Message] = []
        leading_deferred: list[Message] = []
        seen_leading_ids: set[str] = set()
        while index < total and messages[index].role != Role.ASSISTANT:
            candidate = messages[index]
            if candidate.role == Role.SYSTEM:
                leading_systems.append(candidate)
            elif candidate.role == Role.TOOL:
                if candidate.tool_call_id:
                    mapped_tid = (
                        normalizer.normalize(candidate.tool_call_id)
                        if normalizer is not None
                        else candidate.tool_call_id
                    )
                    if mapped_tid not in seen_leading_ids:
                        seen_leading_ids.add(mapped_tid)
                        assigned_ids.add(mapped_tid)
                        leading_tools.append(
                            candidate.model_copy(
                                update={
                                    "tool_call_id": mapped_tid,
                                    "content": candidate.content
                                    if candidate.content is not None
                                    else "",
                                },
                                deep=True,
                            )
                        )
            else:
                leading_deferred.append(candidate)
            index += 1
        repaired.extend(leading_systems)
        repaired.extend(leading_tools)
        repaired.extend(leading_deferred)

    while index < total:
        msg = messages[index]

        if msg.role == Role.SYSTEM:
            repaired.append(msg)
            index += 1
            continue

        if msg.role == Role.TOOL:
            index += 1
            continue

        if msg.role == Role.ASSISTANT and msg.tool_calls:
            mapped_calls, pending_by_raw_id = _allocate_group_tool_calls(
                msg.tool_calls,
                normalizer,
                assigned_ids,
                reserved_ids,
            )
            repaired.append(
                msg.model_copy(update={"tool_calls": mapped_calls}, deep=True)
            )

            expected_ids = [tc.id for tc in mapped_calls]
            matched_by_id: dict[str, Message] = {}
            deferred_non_tools: list[Message] = []

            # Scan through the next assistant boundary so interleaved system or
            # user reminder messages never orphan real tool results.
            scan = index + 1
            while scan < total and messages[scan].role != Role.ASSISTANT:
                candidate = messages[scan]
                if candidate.role == Role.TOOL:
                    raw_tid = candidate.tool_call_id
                    if raw_tid is not None:
                        queue = pending_by_raw_id.get(raw_tid)
                        if queue:
                            assigned_id = queue.popleft()
                            matched_by_id[assigned_id] = candidate.model_copy(
                                update={
                                    "tool_call_id": assigned_id,
                                    "content": candidate.content
                                    if candidate.content is not None
                                    else "",
                                },
                                deep=True,
                            )
                else:
                    deferred_non_tools.append(candidate)
                scan += 1

            should_fill_missing = not is_isolated_single_assistant
            for expected_id in expected_ids:
                matched = matched_by_id.get(expected_id)
                if matched is not None:
                    repaired.append(matched)
                elif should_fill_missing:
                    repaired.append(
                        Message(
                            role=Role.TOOL,
                            tool_call_id=expected_id,
                            content=SYNTHETIC_TOOL_RESULT_CONTENT,
                        )
                    )

            repaired.extend(deferred_non_tools)
            index = scan
            continue

        repaired.append(msg)
        index += 1

    return repaired


def _rewrite_tool_ids(
    messages: list[Message],
    normalizer: _ToolIdNormalizer,
) -> list[Message]:
    rewritten: list[Message] = []
    for msg in messages:
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            mapped_calls = [
                tc.model_copy(
                    update={"id": normalizer.normalize(tc.id)},
                    deep=True,
                )
                for tc in msg.tool_calls
            ]
            rewritten.append(
                msg.model_copy(update={"tool_calls": mapped_calls}, deep=True)
            )
        elif msg.role == Role.TOOL and msg.tool_call_id is not None:
            rewritten.append(
                msg.model_copy(
                    update={"tool_call_id": normalizer.normalize(msg.tool_call_id)},
                    deep=True,
                )
            )
        else:
            rewritten.append(msg)
    return rewritten


__all__ = [
    "EMPTY_USER_FALLBACK_CONTENT",
    "SYNTHETIC_TOOL_RESULT_CONTENT",
    "ProtocolName",
    "TransformPolicy",
    "extract_system_prompt",
    "has_meaningful_text",
    "has_replayable_anthropic_thinking",
    "transform_messages",
]
