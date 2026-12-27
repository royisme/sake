# Tool calling docs - https://docs.anthropic.com/en/docs/build-with-claude/tool-use

import json
from collections.abc import AsyncIterator
from typing import Any

from sake.provider.clients.converter.anthropic_blocks import (
    FINISH_REASON_MAPPING as ANTHROPIC_FINISH_REASON_MAPPING,
)
from sake.provider.clients.converter.anthropic_blocks import (
    AnthropicBlock,
)
from sake.provider.clients.converter.anthropic_stream import AnthropicStreamAccumulator
from sake.provider.clients.converter.base import BaseMessageConverter
from sake.provider.clients.converter.media_parts import anthropic_content_blocks
from sake.provider.clients.converter.transform import (
    TransformPolicy,
    extract_system_prompt,
    has_meaningful_text,
    has_replayable_anthropic_thinking,
    transform_messages,
)
from sake.provider.types.completion_response import (
    CompletionResponse,
    FinishReason,
)
from sake.provider.types.enums import Role
from sake.provider.types.message import (
    ChatCompletionMessageToolCall,
    CompletionUsage,
    Function,
    Message,
    MessageInput,
    PromptTokensDetails,
    ReasoningBlock,
)
from sake.provider.types.stream import StreamEvent
from sake.provider.types.tool import ToolInput, normalize_tool_specs


class AnthropicConverter(BaseMessageConverter):
    FINISH_REASON_MAPPING = ANTHROPIC_FINISH_REASON_MAPPING

    def convert_request(
        self, messages: list[MessageInput], *, include_thinking: bool = False
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Convert framework messages to Anthropic format."""
        normalized = self._normalize(messages)
        transformed = transform_messages(
            normalized,
            TransformPolicy(
                protocol="anthropic",
                include_thinking=include_thinking,
                normalize_tool_ids=True,
            ),
        )
        system_message = extract_system_prompt(transformed)
        converted_messages: list[dict[str, Any]] = []
        for msg in transformed:
            if msg.role == Role.SYSTEM:
                continue
            converted = self._convert_single_message(
                msg, include_thinking=include_thinking
            )
            if converted is not None:
                converted_messages.append(converted)
        return system_message, _merge_adjacent_messages(converted_messages)

    def _convert_single_message(
        self, msg: Message, *, include_thinking: bool = False
    ) -> dict[str, Any] | None:
        if msg.role == Role.TOOL:
            return self._create_tool_result_message(
                msg.tool_call_id, msg.content, msg.images
            )
        if msg.role == Role.ASSISTANT:
            if msg.tool_calls or self._has_thinking_block(msg, include_thinking):
                return self._create_assistant_message(
                    msg,
                    include_thinking=include_thinking,
                )
            if not has_meaningful_text(msg.content):
                return None
            return {"role": Role.ASSISTANT, "content": msg.content}
        if msg.images:
            return {
                "role": msg.role or Role.USER,
                "content": anthropic_content_blocks(msg.content, msg.images),
            }
        if not has_meaningful_text(msg.content):
            return None
        return {"role": msg.role or Role.USER, "content": msg.content}

    def _create_tool_result_message(
        self,
        tool_call_id: str | None,
        content: str | None,
        images: list[Any] | None = None,
    ) -> dict[str, Any]:
        payload_content: str | list[dict[str, Any]] = (
            anthropic_content_blocks(content, images)
            if images
            else (content if content is not None else "")
        )
        return {
            "role": Role.USER,
            "content": [
                {
                    "type": AnthropicBlock.TOOL_RESULT,
                    "tool_use_id": tool_call_id,
                    "content": payload_content,
                }
            ],
        }

    def _create_assistant_message(
        self, msg: Message, *, include_thinking: bool = False
    ) -> dict[str, Any] | None:
        message_content: list[dict[str, Any]] = []
        if include_thinking:
            message_content.extend(self._reasoning_parts(msg))
        if has_meaningful_text(msg.content):
            message_content.append({"type": AnthropicBlock.TEXT, "text": msg.content})
        if msg.tool_calls:
            message_content.extend(self._tool_call_parts(msg.tool_calls))
        if not message_content:
            return None
        return {"role": Role.ASSISTANT, "content": message_content}

    def _reasoning_parts(self, msg: Message) -> list[dict[str, Any]]:
        """Thinking / redacted blocks to replay, in their original order.

        ``reasoning_blocks`` carries every block with its own signature; a
        message built before it existed replays from the flat fields.
        """
        if msg.reasoning_blocks:
            parts: list[dict[str, Any]] = []
            for block in msg.reasoning_blocks:
                if block.redacted_data is not None:
                    parts.append(
                        {
                            "type": AnthropicBlock.REDACTED_THINKING,
                            "data": block.redacted_data,
                        }
                    )
                elif block.signature:
                    parts.append(
                        {
                            "type": AnthropicBlock.THINKING,
                            "thinking": block.thinking or "",
                            "signature": block.signature,
                        }
                    )
            return parts

        parts = []
        if msg.reasoning_content and msg.reasoning_signature:
            parts.append(
                {
                    "type": AnthropicBlock.THINKING,
                    "thinking": msg.reasoning_content,
                    "signature": msg.reasoning_signature,
                }
            )
        if msg.redacted_reasoning:
            parts.append(
                {
                    "type": AnthropicBlock.REDACTED_THINKING,
                    "data": msg.redacted_reasoning,
                }
            )
        return parts

    def _has_thinking_block(self, msg: Message, include_thinking: bool) -> bool:
        return include_thinking and has_replayable_anthropic_thinking(msg)

    def _tool_call_parts(
        self, tool_calls: list[ChatCompletionMessageToolCall]
    ) -> list[dict[str, Any]]:
        """Convert OpenAI-style tool calls into Anthropic tool_use blocks."""
        parts: list[dict[str, Any]] = []
        for tool_call in tool_calls:
            parts.append(
                {
                    "type": AnthropicBlock.TOOL_USE,
                    "id": tool_call.id,
                    "name": tool_call.function.name,
                    "input": _tool_input(tool_call.function.arguments),
                }
            )
        return parts

    def _extract_system_message(self, messages: list[Message]) -> str | None:
        return extract_system_prompt(messages)

    def convert_response(self, response: Any) -> CompletionResponse:
        """Normalize the Anthropic API response to the framework format."""
        normalized = CompletionResponse()
        normalized.served_model = (
            getattr(response, "model", None)
            or (response.get("model") if isinstance(response, dict) else None)
            or None
        )
        normalized.choices[0].finish_reason = self._get_finish_reason(response)
        normalized.choices[0].message = self._build_message(response)
        normalized.usage = self._get_completion_usage(response)
        return normalized

    def _get_finish_reason(self, response: Any) -> FinishReason:
        """Get the normalized finish reason."""
        return self.FINISH_REASON_MAPPING.get(response.stop_reason, FinishReason.ERROR)

    def _build_message(self, response: Any) -> Message:
        """Build a framework message from Anthropic content blocks."""
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        reasoning_signature: str | None = None
        redacted_reasoning_parts: list[str] = []
        reasoning_blocks: list[ReasoningBlock] = []
        tool_calls: list[ChatCompletionMessageToolCall] = []

        for content in response.content:
            if content.type == AnthropicBlock.TEXT:
                text_parts.append(content.text)
            elif content.type == AnthropicBlock.THINKING:
                thinking_parts.append(content.thinking)
                reasoning_signature = getattr(content, "signature", None)
                reasoning_blocks.append(
                    ReasoningBlock(
                        thinking=content.thinking,
                        signature=reasoning_signature,
                    )
                )
            elif content.type == AnthropicBlock.REDACTED_THINKING:
                data = getattr(content, "data", None)
                if data:
                    redacted_reasoning_parts.append(data)
                    reasoning_blocks.append(ReasoningBlock(redacted_data=data))
            elif content.type == AnthropicBlock.TOOL_USE:
                tool_calls.append(
                    ChatCompletionMessageToolCall(
                        id=content.id,
                        type=self.TOOL_TYPE_FUNCTION,
                        function=Function(
                            # input is a dict for complete tool calls; the streaming
                            # path passes a raw JSON string through unparsed when a
                            # truncated stream left it un-parseable (don't re-dump it).
                            name=content.name,
                            arguments=content.input
                            if isinstance(content.input, str)
                            else json.dumps(content.input),
                        ),
                    )
                )

        text_content = "".join(text_parts) if text_parts else None
        reasoning_content = "".join(thinking_parts) if thinking_parts else None
        redacted_reasoning = (
            "".join(redacted_reasoning_parts) if redacted_reasoning_parts else None
        )

        return Message(
            content=text_content,
            reasoning_content=reasoning_content,
            reasoning_signature=reasoning_signature,
            redacted_reasoning=redacted_reasoning,
            reasoning_blocks=reasoning_blocks or None,
            tool_calls=tool_calls or None,
            role=Role.ASSISTANT,
        )

    def _get_completion_usage(self, response: Any) -> CompletionUsage:
        """Get the usage statistics."""
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        cached_tokens = getattr(usage, "cache_read_input_tokens", None)
        write_tokens = getattr(usage, "cache_creation_input_tokens", None)
        # Anthropic's input_tokens excludes cache reads/writes; normalize to
        # total prompt input like OpenAI so pricing sees the full prompt.
        prompt_tokens = (
            None
            if input_tokens is None
            else input_tokens + (cached_tokens or 0) + (write_tokens or 0)
        )
        has_details = cached_tokens is not None or write_tokens is not None
        total_tokens = (
            None
            if prompt_tokens is None or output_tokens is None
            else prompt_tokens + output_tokens
        )
        return CompletionUsage(
            completion_tokens=output_tokens,
            prompt_tokens=prompt_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=PromptTokensDetails(
                cached_tokens=cached_tokens,
                cache_write_tokens=write_tokens,
            )
            if has_details
            else None,
        )

    async def convert_stream(self, vendor_stream: Any) -> AsyncIterator[StreamEvent]:
        """Accumulate an Anthropic SSE event stream into normalized StreamEvents.

        The accumulator owns Anthropic SSE chunk ordering and partial tool-call
        reconstruction; this converter stays the public provider-facing adapter.
        """
        accumulator = AnthropicStreamAccumulator(
            self.convert_response,
            tool_type_function=self.TOOL_TYPE_FUNCTION,
        )
        async for event in accumulator.convert(vendor_stream):
            yield event

    def convert_tool_spec(self, openai_tools: list[ToolInput]) -> list[dict[str, Any]]:
        """Convert OpenAI tool specification to Anthropic format."""
        anthropic_tools: list[dict[str, Any]] = []

        for tool in normalize_tool_specs(openai_tools):
            if tool.get("type") != self.TOOL_TYPE_FUNCTION:
                continue

            function = tool["function"]
            anthropic_tools.append(
                {
                    "name": function["name"],
                    "description": function["description"],
                    "input_schema": {"type": "object", **function["parameters"]},
                }
            )

        return anthropic_tools


def _tool_input(arguments: str | dict[str, Any]) -> dict[str, Any]:
    """Parse replayed tool-call arguments, tolerating truncated JSON.

    A stream cut off by ``max_tokens`` tapes raw partial JSON as the tool
    call's arguments; the next request must still convert, so unparseable
    arguments degrade to an empty object.
    """
    if not isinstance(arguments, str):
        return arguments or {}
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


_THINKING_BLOCK_TYPES = frozenset(
    {AnthropicBlock.THINKING, AnthropicBlock.REDACTED_THINKING}
)


def _content_blocks(content: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return (
            [{"type": AnthropicBlock.TEXT, "text": content}]
            if has_meaningful_text(content)
            else []
        )
    return list(content)


def _merge_adjacent_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for msg in messages:
        if merged and merged[-1]["role"] == msg["role"]:
            prev_blocks = _content_blocks(merged[-1]["content"])
            next_blocks = _content_blocks(msg["content"])
            if (
                msg["role"] == Role.ASSISTANT
                and any(b.get("type") in _THINKING_BLOCK_TYPES for b in next_blocks)
                and any(b.get("type") not in _THINKING_BLOCK_TYPES for b in prev_blocks)
            ):
                # Anthropic requires thinking blocks to precede non-thinking blocks;
                # bridge consecutive assistant turns instead of merging across them.
                merged.append(
                    {
                        "role": Role.USER,
                        "content": [
                            {"type": AnthropicBlock.TEXT, "text": "(continue)"}
                        ],
                    }
                )
                merged.append(msg)
            else:
                merged[-1] = {
                    "role": msg["role"],
                    "content": prev_blocks + next_blocks,
                }
        else:
            merged.append(msg)
    return merged
