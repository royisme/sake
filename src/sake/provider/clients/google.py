"""Google GenAI (Gemini / Vertex AI) provider client."""

from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import types as gtypes

from sake.provider.client import ProviderClient
from sake.provider.clients.converter.google_converter import GoogleConverter
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import Provider, ReasoningLevel
from sake.provider.types.message import MessageInput
from sake.provider.types.provider import ProviderMetadata
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamEvent


class GoogleProvider(ProviderClient):
    """Google GenAI provider."""

    METADATA = ProviderMetadata(
        name=Provider.GOOGLE,
        env_key="GOOGLE_API_KEY",
    )

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.client = genai.Client(**self._build_client_kwargs(config))
        self.converter = GoogleConverter()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create a chat completion using the Google GenAI API."""
        system_message, contents = self.converter.convert_request(messages)
        config = self._build_config(kwargs, system_message)
        resolved_model = self.resolve_model(model)
        response = await self._create(
            self.client.aio.models.generate_content(
                model=resolved_model,
                contents=contents,
                config=config,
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
        """Stream a chat completion using the Google GenAI API."""
        kwargs.pop("stream", None)
        system_message, contents = self.converter.convert_request(messages)
        config = self._build_config(kwargs, system_message)
        resolved_model = self.resolve_model(model)
        vendor_stream = await self._create(
            self.client.aio.models.generate_content_stream(
                model=resolved_model,
                contents=contents,
                config=config,
            )
        )
        async for event in self._relay_stream(vendor_stream, resolved_model):
            yield event

    async def list_models(self) -> list[str]:
        """List model ids from the Google GenAI ``models`` endpoint.

        Unlike the OpenAI-shaped clients, Google's endpoint is an async pager
        with a ``models/`` name prefix, so it keeps its own override.
        """
        pager = await self._create(self.client.aio.models.list())
        models: list[str] = []
        async for model in pager:
            name = (model.name or "").removeprefix("models/")
            if name:
                models.append(name)
        return sorted(models)

    def _build_config(
        self,
        kwargs: dict[str, Any],
        system_message: str | None,
    ) -> gtypes.GenerateContentConfig:
        """Assemble a ``GenerateContentConfig`` for the SDK call.

        ``kwargs`` may carry a ready-made ``config`` plus loose overrides; both
        are merged before constructing the dataclass so the system instruction
        and tools can be layered in without mutating the caller's object.
        """
        merged: dict[str, Any] = {}
        raw_config = kwargs.pop("config", None)
        if isinstance(raw_config, dict):
            merged.update(raw_config)
        elif raw_config is not None:
            merged.update(raw_config.model_dump(exclude_none=True))
        merged.update(kwargs)

        if system_message is not None:
            merged.setdefault("system_instruction", system_message)

        if "tools" in merged:
            merged["tools"] = self.converter.convert_tool_spec(merged["tools"])

        return gtypes.GenerateContentConfig(**merged)

    @staticmethod
    def _build_client_kwargs(config: ProviderConfig) -> dict[str, Any]:
        client_kwargs: dict[str, Any] = {}
        if config.api_key:
            client_kwargs["api_key"] = config.api_key
        if config.timeout:
            client_kwargs["http_options"] = {"timeout": config.timeout}
        return client_kwargs

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        if reasoning == ReasoningLevel.NONE:
            return {}
        budgets = {
            ReasoningLevel.LOW: 1024,
            ReasoningLevel.MEDIUM: 2048,
            ReasoningLevel.HIGH: 4096,
        }
        return {"thinking_config": {"thinking_budget": budgets[reasoning]}}
