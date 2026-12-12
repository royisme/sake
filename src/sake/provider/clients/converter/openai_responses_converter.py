"""Converter for OpenAI's Responses API.

Responses is item-based: messages, reasoning, and function calls are separate
output items. This converter keeps that item boundary visible through
``StreamEvent.content_index`` while still returning the framework's existing
OpenAI-shaped ``CompletionResponse``.
"""

from collections.abc import AsyncIterator
from typing import Any

from sake.provider.clients.converter.base import BaseMessageConverter
from sake.provider.clients.converter.openai_responses_items import (
    completion_response_from_responses,
    responses_request_from_messages,
)
from sake.provider.clients.converter.openai_responses_stream import (
    OpenAIResponsesStreamAccumulator,
)
from sake.provider.clients.converter.transform import (
    TransformPolicy,
    transform_messages,
)
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import MessageInput
from sake.provider.types.stream import StreamEvent
from sake.provider.types.tool import ToolInput, normalize_tool_specs


class OpenAIResponsesConverter(BaseMessageConverter):
    """Translate between framework messages and OpenAI Responses items."""

    def convert_request(
        self,
        messages: list[MessageInput],
        *,
        preserve_leading_tool_results: bool = False,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Convert messages into ``(instructions, input_items)`` for Responses.

        ponytail: item dicts are cast to the SDK ``ResponseInputParam`` but only
        validated against fakes, not the live API — verify the function_call
        replay shape (call_id vs item id) and reasoning replay before making this
        the default OpenAI path. Assistant ``reasoning_content`` is intentionally
        dropped here; add reasoning items if o-series continuity needs it.
        """
        transformed = transform_messages(
            self._normalize(messages),
            TransformPolicy(
                protocol="openai_responses",
                repair_tool_pairing=True,
                preserve_leading_tool_results=preserve_leading_tool_results,
            ),
        )
        return responses_request_from_messages(transformed)

    def convert_response(self, response: Any) -> CompletionResponse:
        """Normalize a Responses API response object."""
        return completion_response_from_responses(
            response,
            tool_type_function=self.TOOL_TYPE_FUNCTION,
        )

    async def convert_stream(self, vendor_stream: Any) -> AsyncIterator[StreamEvent]:
        """Convert Responses streaming events to normalized StreamEvents."""
        accumulator = OpenAIResponsesStreamAccumulator(
            self.convert_response,
            tool_type_function=self.TOOL_TYPE_FUNCTION,
        )
        async for event in accumulator.convert(vendor_stream):
            yield event

    def convert_tool_spec(self, openai_tools: list[ToolInput]) -> list[dict[str, Any]]:
        """Convert OpenAI Chat-Completions tool specs to Responses function tools."""
        tools: list[dict[str, Any]] = []
        for tool in normalize_tool_specs(openai_tools):
            if tool.get("type") != self.TOOL_TYPE_FUNCTION:
                continue
            function = tool["function"]
            tools.append(
                {
                    "type": "function",
                    "name": function["name"],
                    "description": function.get("description"),
                    "parameters": function.get("parameters"),
                    "strict": function.get("strict"),
                }
            )
        return tools


__all__ = ["OpenAIResponsesConverter"]
