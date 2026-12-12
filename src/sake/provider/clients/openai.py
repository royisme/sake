from collections.abc import AsyncIterator
from typing import Any, cast

import openai
from openai.types.chat import ChatCompletionMessageParam

from sake.provider.client import ProviderClient
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.exceptions import ContextLengthError, LlmError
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
        # Tri-state: None = untried, True = the endpoint accepted
        # ``stream_options``, False = it rejected it (stop asking for usage).
        self._stream_usage: bool | None = None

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
        vendor_stream = await self._create_stream(request_kwargs)
        async for event in self._relay_stream(vendor_stream, resolved_model):
            yield event

    async def _create_stream(self, request_kwargs: dict[str, Any]) -> Any:
        """Create the vendor stream, dropping an unsupported ``stream_options``.

        ``stream_options.include_usage`` is an OpenAI-specific request field.
        OpenAI-compatible gateways that reject unknown fields answer 400/422;
        retry once without it so usage reporting degrades to ``None`` instead
        of breaking the turn, and remember that answer for this client.
        """
        try:
            stream = await self._create(
                self.client.chat.completions.create(**request_kwargs)
            )
        except LlmError as exc:
            if (
                not request_kwargs.get("stream_options")
                or exc.status_code not in (400, 422)
                or isinstance(exc, ContextLengthError)
            ):
                raise
            request_kwargs.pop("stream_options")
            stream = await self._create(
                self.client.chat.completions.create(**request_kwargs)
            )
            self._stream_usage = False
            return stream
        if request_kwargs.get("stream_options"):
            self._stream_usage = True
        return stream

    async def list_models(self) -> list[str]:
        """List model ids from the OpenAI-compatible ``/models`` endpoint."""
        return await self._list_openai_models()

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        if reasoning == ReasoningLevel.NONE:
            return {}
        return {"reasoning_effort": reasoning.value}
