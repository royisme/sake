"""Anthropic content-block and stop-reason wire constants."""

from __future__ import annotations

from enum import StrEnum

from sake.provider.types.completion_response import FinishReason


class AnthropicBlock(StrEnum):
    """Anthropic content-block wire constants."""

    TEXT = "text"
    THINKING = "thinking"
    REDACTED_THINKING = "redacted_thinking"
    TOOL_USE = "tool_use"
    TOOL_RESULT = "tool_result"


class AnthropicStopReason(StrEnum):
    """Anthropic stop-reason wire constants."""

    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    PAUSE_TURN = "pause_turn"
    REFUSAL = "refusal"
    STOP_SEQUENCE = "stop_sequence"
    TOOL_USE = "tool_use"


FINISH_REASON_MAPPING: dict[str, FinishReason] = {
    AnthropicStopReason.END_TURN: FinishReason.STOP,
    AnthropicStopReason.MAX_TOKENS: FinishReason.LENGTH,
    AnthropicStopReason.PAUSE_TURN: FinishReason.STOP,
    AnthropicStopReason.REFUSAL: FinishReason.CONTENT_FILTER,
    AnthropicStopReason.STOP_SEQUENCE: FinishReason.STOP,
    AnthropicStopReason.TOOL_USE: FinishReason.TOOL_CALLS,
}
