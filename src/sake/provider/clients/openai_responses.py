import asyncio
import copy
from collections.abc import AsyncIterator
from typing import Any, cast

import openai
from openai.types.responses.response_input_param import ResponseInputParam

from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.clients.converter.openai_responses_converter import (
    OpenAIResponsesConverter,
)
from sake.provider.streaming import closing_stream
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

    def with_no_sdk_retries(self) -> "OpenAIResponsesProvider":
        view = copy.copy(self)
        view.client = self.client.with_options(max_retries=0)
        return view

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
        self._map_output_cap(kwargs)
        self._clamp_reasoning(kwargs, resolved_model)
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
        self._map_output_cap(kwargs)
        self._clamp_reasoning(kwargs, resolved_model)
        first_deadline = (
            asyncio.get_running_loop().time() + self.config.stream_first_timeout
        )
        vendor_stream = await self._create(
            self.client.responses.create(
                model=resolved_model,
                input=cast("ResponseInputParam", input_items),
                instructions=instructions,
                stream=True,
                **kwargs,
            ),
            deadline=first_deadline,
            timeout_seconds=self.config.stream_first_timeout,
        )
        async with closing_stream(
            self._relay_stream(
                vendor_stream, resolved_model, first_deadline=first_deadline
            )
        ) as events:
            async for event in events:
                yield event

    async def list_models(self) -> list[str]:
        """List model ids from the OpenAI-compatible ``/models`` endpoint."""
        return await self._list_openai_models()

    @staticmethod
    def _map_output_cap(kwargs: dict[str, Any]) -> None:
        if (max_tokens := kwargs.pop("max_tokens", None)) is not None:
            kwargs["max_output_tokens"] = max(16, max_tokens)

    @staticmethod
    def _clamp_reasoning(kwargs: dict[str, Any], model: str) -> None:
        reasoning = kwargs.get("reasoning")
        if not isinstance(reasoning, dict):
            return
        effort = reasoning.get("effort")
        if not isinstance(effort, str):
            return
        if effort == "none":
            if "none" not in (model_registry.lookup(model).reasoning_efforts or ()):
                rest = {k: v for k, v in reasoning.items() if k != "effort"}
                if rest:
                    kwargs["reasoning"] = rest
                else:
                    kwargs.pop("reasoning")
            return
        clamped = model_registry.clamp_reasoning(model, effort)
        if clamped == "max" and model_registry.lookup(model).reasoning_efforts is None:
            clamped = "xhigh"
        merged = {**reasoning, "effort": clamped}
        if not merged.get("summary"):
            merged["summary"] = "auto"
        kwargs["reasoning"] = merged

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        if reasoning == ReasoningLevel.NONE:
            return {"reasoning": {"effort": "none"}}
        return {"reasoning": {"effort": reasoning.value}}
