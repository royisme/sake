from collections.abc import AsyncIterator
from typing import Any, cast

import openai
from openai.types.responses.response_input_param import ResponseInputParam

from sake.provider.client import ProviderClient
from sake.provider.clients.converter.openai_responses_converter import (
    OpenAIResponsesConverter,
)
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import Provider, ReasoningLevel
from sake.provider.types.message import MessageInput
from sake.provider.types.provider import ProviderMetadata
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamEvent


class OpenAIResponsesProvider(ProviderClient):
    """OpenAI provider implementation using the Responses API."""

    METADATA = ProviderMetadata(
        name=Provider.OPENAI_RESPONSES,
        env_key="OPENAI_API_KEY",
        env_api_base="OPENAI_BASE_URL",
    )

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.client = openai.AsyncOpenAI(**self._client_kwargs(config))
        self.converter = OpenAIResponsesConverter()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create a normalized completion through OpenAI Responses."""
        instructions, input_items = self.converter.convert_request(
            messages,
            preserve_leading_tool_results=bool(
                kwargs.get("previous_response_id") or kwargs.get("conversation")
            ),
        )
        if "tools" in kwargs:
            kwargs["tools"] = self.converter.convert_tool_spec(kwargs["tools"])
        resolved_model = self.resolve_model(model)
        response = await self._create(
            self.client.responses.create(
                model=resolved_model,
                input=cast("ResponseInputParam", input_items),
                instructions=instructions,
                **kwargs,
            )
        )
        normalized = self.converter.convert_response(response)
        return normalized

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a normalized completion through OpenAI Responses."""
        instructions, input_items = self.converter.convert_request(
            messages,
            preserve_leading_tool_results=bool(
                kwargs.get("previous_response_id") or kwargs.get("conversation")
            ),
        )
        kwargs.pop("stream", None)
        if "tools" in kwargs:
            kwargs["tools"] = self.converter.convert_tool_spec(kwargs["tools"])
        resolved_model = self.resolve_model(model)
        vendor_stream = await self._create(
            self.client.responses.create(
                model=resolved_model,
                input=cast("ResponseInputParam", input_items),
                instructions=instructions,
                stream=True,
                **kwargs,
            )
        )
        async for event in self._relay_stream(vendor_stream, resolved_model):
            yield event

    async def list_models(self) -> list[str]:
        """List model ids from the OpenAI-compatible ``/models`` endpoint."""
        return await self._list_openai_models()

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        if reasoning == ReasoningLevel.NONE:
            return {}
        return {"reasoning": {"effort": reasoning.value}}
