import asyncio
import copy
from collections.abc import AsyncIterator
from typing import Any, cast
from urllib.parse import urlparse

import openai
from openai.types.chat import ChatCompletionMessageParam

from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.exceptions import ContextLengthError, LlmError
from sake.provider.streaming import closing_stream
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import Provider, ReasoningLevel
from sake.provider.types.message import MessageInput
from sake.provider.types.provider import ProviderMetadata
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamEvent
from sake.provider.types.tool import normalize_tool_specs


class OpenAIProvider(ProviderClient):
    METADATA = ProviderMetadata(
        name=Provider.OPENAI,
        env_key="OPENAI_API_KEY",
        env_api_base="OPENAI_BASE_URL",
    )

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.client = openai.AsyncOpenAI(**self._client_kwargs(config))
        self.converter = OpenAICompliantMessageConverter()
        # Tri-state shared with cached no-retry views: None = untried,
        # True = accepted stream_options, False = rejected it.
        self._stream_usage_state: dict[str, bool | None] = {"value": None}
        self._no_sdk_retries_view = None

    @property
    def _stream_usage(self) -> bool | None:
        return self._stream_usage_state["value"]

    @_stream_usage.setter
    def _stream_usage(self, value: bool | None) -> None:
        self._stream_usage_state["value"] = value

    def with_no_sdk_retries(self) -> "OpenAIProvider":
        if self._no_sdk_retries_view is not None:
            return self._no_sdk_retries_view
        view = copy.copy(self)
        view.client = self.client.with_options(max_retries=0)
        view._no_sdk_retries_view = view
        self._no_sdk_retries_view = view
        return view

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create a chat completion using the OpenAI API."""
        converted_messages = self.converter.convert_request(messages)
        if "tools" in kwargs:
            kwargs["tools"] = normalize_tool_specs(kwargs["tools"])
        resolved_model = self.resolve_model(model)
        self._map_output_cap(kwargs)
        self._clamp_reasoning(kwargs, resolved_model)
        response = await self._create(
            self.client.chat.completions.create(
                model=resolved_model,
                # Our converter emits OpenAI-shaped dicts; the SDK types them as a
                # TypedDict union the static checker can't infer from `dict[str, Any]`.
                messages=cast("list[ChatCompletionMessageParam]", converted_messages),
                **kwargs,
            )
        )
        normalized = self.converter.convert_response(response.model_dump(mode="json"))
        return normalized

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a chat completion using the OpenAI API.

        Yields normalized :class:`StreamEvent` objects.  Text deltas arrive as
        ``type="text"`` events; reasoning deltas as ``type="reasoning"``; a
        single ``type="done"`` event with the assembled response terminates the
        stream.  Vendor errors surfacing mid-iteration are normalized to the
        :class:`~sake.provider.exceptions.LlmError` hierarchy.
        """
        converted_messages = self.converter.convert_request(messages)
        kwargs.pop("stream", None)  # we set stream=True; avoid a duplicate-kwarg error
        if "tools" in kwargs:
            kwargs["tools"] = normalize_tool_specs(kwargs["tools"])
        resolved_model = self.resolve_model(model)
        self._map_output_cap(kwargs)
        self._clamp_reasoning(kwargs, resolved_model)
        request_kwargs: dict[str, Any] = {
            **kwargs,
            "model": resolved_model,
            # Our converter emits OpenAI-shaped dicts; the SDK types them as a
            # TypedDict union the static checker can't infer from `dict[str, Any]`.
            "messages": cast("list[ChatCompletionMessageParam]", converted_messages),
            "stream": True,
        }
        if self._stream_usage is not False:
            # Without this the terminal usage chunk never arrives and the
            # assembled stream response always reports ``usage=None``.
            request_kwargs.setdefault("stream_options", {"include_usage": True})
        first_deadline = (
            asyncio.get_running_loop().time() + self.config.stream_first_timeout
        )
        vendor_stream = await self._create_stream(request_kwargs, first_deadline)
        async with closing_stream(
            self._relay_stream(
                vendor_stream, resolved_model, first_deadline=first_deadline
            )
        ) as events:
            async for event in events:
                yield event

    async def _create_stream(
        self, request_kwargs: dict[str, Any], first_deadline: float
    ) -> Any:
        """Create the vendor stream, dropping an unsupported ``stream_options``.

        ``stream_options.include_usage`` is an OpenAI-specific request field.
        OpenAI-compatible gateways that reject unknown fields answer 400/422;
        retry once without it so usage reporting degrades to ``None`` instead
        of breaking the turn, and remember that answer for this client. Both
        attempts share ``first_deadline``.
        """
        try:
            stream = await self._create(
                self.client.chat.completions.create(**request_kwargs),
                deadline=first_deadline,
                timeout_seconds=self.config.stream_first_timeout,
            )
        except LlmError as exc:
            message = str(exc).lower()
            mentions_stream_usage = any(
                marker in message
                for marker in (
                    "stream_options",
                    "include_usage",
                    "unknown parameter",
                    "extra_forbidden",
                )
            )
            if (
                not request_kwargs.get("stream_options")
                or exc.status_code not in (400, 422)
                or isinstance(exc, ContextLengthError)
                or not mentions_stream_usage
            ):
                raise
            request_kwargs.pop("stream_options")
            stream = await self._create(
                self.client.chat.completions.create(**request_kwargs),
                deadline=first_deadline,
                timeout_seconds=self.config.stream_first_timeout,
            )
            self._stream_usage = False
            return stream
        if request_kwargs.get("stream_options"):
            self._stream_usage = True
        return stream

    async def list_models(self) -> list[str]:
        """List model ids from the OpenAI-compatible ``/models`` endpoint."""
        return await self._list_openai_models()

    def _map_output_cap(self, kwargs: dict[str, Any]) -> None:
        if "max_tokens" not in kwargs or not self._is_official_openai():
            return
        kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")

    def _clamp_reasoning(self, kwargs: dict[str, Any], model: str) -> None:
        effort = kwargs.get("reasoning_effort")
        if not isinstance(effort, str):
            return
        if effort == "none":
            if "none" not in (model_registry.lookup(model).reasoning_efforts or ()):
                kwargs.pop("reasoning_effort")
            return
        if (
            not self._is_official_openai()
            and model_registry.lookup(model).reasoning_efforts is None
        ):
            kwargs.pop("reasoning_effort")
            return
        clamped = model_registry.clamp_reasoning(model, effort)
        if clamped == "max" and model_registry.lookup(model).reasoning_efforts is None:
            clamped = "xhigh"
        kwargs["reasoning_effort"] = clamped

    def _is_official_openai(self) -> bool:
        if not self.config.base_url:
            return True
        host = urlparse(self.config.base_url).hostname
        if host is None:
            host = urlparse(f"//{self.config.base_url}").hostname
        return host == "api.openai.com"

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        if reasoning == ReasoningLevel.NONE:
            return {"reasoning_effort": "none"}
        return {"reasoning_effort": reasoning.value}
