"""Google GenAI (Gemini / Vertex AI) provider client."""

import asyncio
import math
import re
from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import Any

from google import genai
from google.genai import types as gtypes

from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.clients.converter.google_converter import GoogleConverter
from sake.provider.exceptions import LlmError, normalize_api_error
from sake.provider.streaming import close_stream, closing_stream
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import Provider, ReasoningLevel
from sake.provider.types.message import MessageInput
from sake.provider.types.provider import ProviderMetadata
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamEvent

_opened_responses: ContextVar[list[Any] | None] = ContextVar(
    "google_opened_responses", default=None
)


async def _track_response(response: Any) -> None:
    opened = _opened_responses.get()
    if opened is not None:
        opened.append(response)


_THINKING_LEVEL_MODEL = re.compile(
    r"gemini-(?:3(?:\.\d+)?-(?:pro|flash)\b|[4-9]\d*(?:\.|-)|flash(?:-lite)?-latest\b)"
)
_NEUTRAL_LEVELS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})
_LEVEL_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")


def _thinking_config(model: str, level: str) -> dict[str, Any]:
    if level == "none":
        info = model_registry.lookup(model)
        if _THINKING_LEVEL_MODEL.search(model):
            supported = [e for e in _LEVEL_ORDER if e in (info.reasoning_efforts or ())]
            return {"thinking_level": supported[0].upper()} if supported else {}
        return {"thinking_budget": 0} if info.supports_reasoning else {}
    clamped = model_registry.clamp_reasoning(model, level)
    if _THINKING_LEVEL_MODEL.search(model):
        if clamped in ("xhigh", "max") and (
            model_registry.lookup(model).reasoning_efforts is None
        ):
            clamped = "high"
        return {"thinking_level": clamped.upper(), "include_thoughts": True}
    effective = "high" if clamped in ("xhigh", "max") else clamped
    if "gemini-2.5-pro" in model:
        budgets = {"low": 2048, "medium": 8192, "high": 32768}
    elif "gemini-2.5-flash" in model:
        budgets = {"low": 2048, "medium": 8192, "high": 24576}
    else:
        return {"thinking_budget": -1, "include_thoughts": True}
    return {
        "thinking_budget": budgets.get(effective, budgets["low"]),
        "include_thoughts": True,
    }


class _OwnedStream:
    """SDK stream that closes its own HTTP responses.

    The SDK holds each response in a reference cycle, so closing its generator
    alone leaves the connection open until cyclic garbage collection.
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._chunks = aiter(stream)
        self._responses: list[Any] = []

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        token = _opened_responses.set(self._responses)
        try:
            return await anext(self._chunks)
        finally:
            _opened_responses.reset(token)

    async def aclose(self) -> None:
        for response in self._responses:
            await close_stream(response)
        await close_stream(self._stream)


class GoogleProvider(ProviderClient):
    """Google GenAI provider."""

    METADATA = ProviderMetadata(
        name=Provider.GOOGLE,
        env_key="GOOGLE_API_KEY",
    )

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        client_kwargs = self._build_client_kwargs(config)
        client_kwargs.setdefault("http_options", {})["async_client_args"] = {
            "event_hooks": {"response": [_track_response]}
        }
        self.client = genai.Client(**client_kwargs)
        self.converter = GoogleConverter()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create a chat completion using the Google GenAI API."""
        system_message, contents = self.converter.convert_request(messages)
        resolved_model = self.resolve_model(model)
        config = self._build_config(kwargs, system_message, resolved_model)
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
        resolved_model = self.resolve_model(model)
        config = self._build_config(kwargs, system_message, resolved_model)
        first_deadline = (
            asyncio.get_running_loop().time() + self.config.stream_first_timeout
        )
        vendor_stream = await self._create(
            self.client.aio.models.generate_content_stream(
                model=resolved_model,
                contents=contents,
                config=config,
            ),
            deadline=first_deadline,
            timeout_seconds=self.config.stream_first_timeout,
        )
        async with closing_stream(
            self._relay_stream(
                _OwnedStream(vendor_stream),
                resolved_model,
                first_deadline=first_deadline,
            )
        ) as events:
            async for event in events:
                yield event

    async def list_models(self) -> list[str]:
        """List model ids from the Google GenAI ``models`` endpoint.

        Unlike the OpenAI-shaped clients, Google's endpoint is an async pager
        with a ``models/`` name prefix, so it keeps its own override.
        """
        pager = await self._create(self.client.aio.models.list())
        models: list[str] = []
        try:
            async for model in pager:
                name = (model.name or "").removeprefix("models/")
                if name:
                    models.append(name)
        except LlmError:
            raise
        except Exception as exc:
            raise normalize_api_error(exc) from exc
        return sorted(models)

    def _build_config(
        self,
        kwargs: dict[str, Any],
        system_message: str | None,
        model: str,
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
        if "max_tokens" in merged:
            merged["max_output_tokens"] = merged.pop("max_tokens")

        if system_message is not None:
            merged.setdefault("system_instruction", system_message)

        if "tools" in merged:
            merged["tools"] = self.converter.convert_tool_spec(merged["tools"])

        thinking_config = merged.get("thinking_config")
        if isinstance(thinking_config, dict):
            level = thinking_config.get("thinking_level")
            if isinstance(level, str) and (level in _NEUTRAL_LEVELS or level == "none"):
                rest = {
                    key: value
                    for key, value in thinking_config.items()
                    if key != "thinking_level"
                }
                converted = _thinking_config(model, level)
                if converted:
                    merged["thinking_config"] = {**rest, **converted}
                else:
                    merged.pop("thinking_config")
            elif thinking_config.get("thinking_budget") != 0 and (
                "thinking_level" in thinking_config
                or "thinking_budget" in thinking_config
            ):
                merged["thinking_config"] = {
                    **thinking_config,
                    "include_thoughts": thinking_config.get("include_thoughts", True),
                }

        return gtypes.GenerateContentConfig(**merged)

    @staticmethod
    def _build_client_kwargs(config: ProviderConfig) -> dict[str, Any]:
        client_kwargs: dict[str, Any] = {}
        if config.api_key:
            client_kwargs["api_key"] = config.api_key
        http_options: dict[str, Any] = {}
        if config.timeout is not None:
            http_options["timeout"] = max(1, math.ceil(config.timeout * 1000))
        if config.base_url:
            http_options["base_url"] = config.base_url
        if http_options:
            client_kwargs["http_options"] = http_options
        return client_kwargs

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        if reasoning == ReasoningLevel.NONE:
            return {"thinking_config": {"thinking_level": "none"}}
        return {"thinking_config": {"thinking_level": reasoning.value}}
