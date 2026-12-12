"""Shared assistant-snapshot construction for the stream converters.

``openai_converter`` and ``google_stream`` accumulate text / reasoning /
tool-call parts in a :class:`StreamPartial` and rebuild the same
assistant-message snapshot on every emitted event. ``anthropic_stream`` keeps
its own SSE-indexed block store (each thinking block owns a signature) and
feeds :func:`assistant_snapshot` / :func:`tool_calls_from_acc` from it. All
three share the ``Message`` reconstruction here instead of re-implementing the
list bookkeeping per vendor.

The openai-responses converter has a different (item-based) shape and is
intentionally NOT a consumer — it does not share this accumulation pattern.
"""

from __future__ import annotations

from typing import Any, Literal

from sake.provider.types import Function, Message, ReasoningBlock, Role
from sake.provider.types.message import ChatCompletionMessageToolCall

_TOOL_TYPE_FUNCTION: Literal["function"] = "function"


def tool_calls_from_acc(
    tool_call_acc: dict[int, dict[str, Any]],
    *,
    tool_type: Literal["function"] = _TOOL_TYPE_FUNCTION,
) -> list[ChatCompletionMessageToolCall]:
    """Build tool calls from a per-index accumulator, ascending index order."""
    return [
        ChatCompletionMessageToolCall(
            id=acc["id"],
            type=tool_type,
            function=Function(name=acc["name"], arguments=acc["args"]),
        )
        for acc in (tool_call_acc[i] for i in sorted(tool_call_acc))
    ]


def assistant_snapshot(
    *,
    text: str | None = None,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
    reasoning_content: str | None = None,
    reasoning_signature: str | None = None,
    redacted_reasoning: str | None = None,
    reasoning_blocks: list[ReasoningBlock] | None = None,
) -> Message:
    """Assistant message for the stream state a converter has accumulated."""
    return Message(
        role=Role.ASSISTANT,
        content=text,
        reasoning_content=reasoning_content,
        reasoning_signature=reasoning_signature,
        redacted_reasoning=redacted_reasoning,
        reasoning_blocks=reasoning_blocks,
        tool_calls=tool_calls,
    )


class StreamPartial:
    """Accumulate streaming content parts and rebuild the assistant snapshot.

    Owned by one stream. Each converter calls ``append_text`` /
    ``append_reasoning`` / ``append_tool_call`` as it parses vendor deltas, then
    reads ``snapshot()`` for the ``partial`` field of every emitted
    ``StreamEvent``. The lists and tool-call dict are the converter's source of
    truth — this object only centralizes their shape and the snapshot rebuild.

    Index allocation, the start/delta/end tri-state, and which events to emit
    stay per-converter (those diverge by vendor: anthropic reuses the SSE index,
    openai/google allocate their own; signed thinking blocks are anthropic-only).
    """

    __slots__ = ("reasoning_parts", "text_parts", "tool_call_acc")

    def __init__(self) -> None:
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_call_acc: dict[int, dict[str, Any]] = {}

    def append_text(self, delta: str) -> None:
        self.text_parts.append(delta)

    def append_reasoning(self, delta: str) -> None:
        self.reasoning_parts.append(delta)

    def append_tool_call(self, idx: int, *, id: str = "", name: str = "") -> None:
        """Start tracking a tool-call index if not already tracked.

        Tool-call args are appended separately via append_tool_call_args.
        """
        if idx not in self.tool_call_acc:
            self.tool_call_acc[idx] = {"id": id, "name": name, "args": ""}

    def append_tool_call_args(self, idx: int, args: str) -> None:
        acc = self.tool_call_acc.setdefault(idx, {"id": "", "name": "", "args": ""})
        acc["args"] += args

    def snapshot(self) -> Message:
        """Rebuild the assistant message for the current accumulator state."""
        return assistant_snapshot(
            text="".join(self.text_parts) if self.text_parts else None,
            reasoning_content=(
                "".join(self.reasoning_parts) if self.reasoning_parts else None
            ),
            tool_calls=(
                tool_calls_from_acc(self.tool_call_acc) if self.tool_call_acc else None
            ),
        )
