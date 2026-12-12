# Tool calling docs - https://docs.anthropic.com/en/docs/build-with-claude/tool-use

from collections.abc import AsyncIterator
from typing import Any

import anthropic

from sake.provider.client import ProviderClient
from sake.provider.clients.converter.anthropic_blocks import AnthropicBlock
from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.provider.clients.converter.transform import (
    EMPTY_USER_FALLBACK_CONTENT,
    has_meaningful_text,
)
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import Provider, ReasoningLevel, Role
from sake.provider.types.message import MessageInput
from sake.provider.types.provider import ProviderMetadata
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamEvent

DEFAULT_MAX_TOKENS = 4096


class AnthropicProvider(ProviderClient):
    METADATA = ProviderMetadata(
        name=Provider.ANTHROPIC,
        env_key="ANTHROPIC_API_KEY",
        env_api_base="ANTHROPIC_BASE_URL",
    )

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.client = anthropic.AsyncAnthropic(**self._client_kwargs(config))
        self.converter = AnthropicConverter()

    @staticmethod
    def _client_kwargs(config: ProviderConfig) -> dict[str, Any]:
        # Anthropic SDK 2.x forbids passing both api_key and auth_token; send
        # Bearer via default_headers so third-party Anthropic gateways work too.
        kwargs: dict[str, Any] = {}
        if config.api_key:
            kwargs["api_key"] = config.api_key
            kwargs["default_headers"] = {"Authorization": f"Bearer {config.api_key}"}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return kwargs

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create a chat completion using the Anthropic API."""
        kwargs = self._prepare_kwargs(kwargs)
        system_message, converted_messages = self.converter.convert_request(
            messages,
            include_thinking=self._thinking_enabled(kwargs),
        )
        converted_messages = _ensure_leading_user_message(converted_messages)
        converted_messages = self._mark_message_cache_breakpoint(converted_messages)
        resolved_model = self.resolve_model(model)

        request_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": converted_messages,
            **kwargs,
        }
        if has_meaningful_text(system_message) and system_message:
            request_kwargs["system"] = self._cached_system(system_message)

        response = await self._create(self.client.messages.create(**request_kwargs))
        normalized = self.converter.convert_response(response)
        return normalized

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a chat completion using the Anthropic API.

        Yields normalized :class:`StreamEvent` objects.  Text deltas arrive as
        ``type="text"`` events; thinking/reasoning deltas as
        ``type="reasoning"``; a single ``type="done"`` event with the assembled
        response terminates the stream.  Vendor errors surfacing mid-iteration
        are normalized to the :class:`~sake.provider.exceptions.LlmError`
        hierarchy.
        """
        kwargs.pop("stream", None)  # we set stream=True; avoid a duplicate-kwarg error
        kwargs = self._prepare_kwargs(kwargs)
        system_message, converted_messages = self.converter.convert_request(
            messages,
            include_thinking=self._thinking_enabled(kwargs),
        )
        converted_messages = _ensure_leading_user_message(converted_messages)
        converted_messages = self._mark_message_cache_breakpoint(converted_messages)
        resolved_model = self.resolve_model(model)

        request_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": converted_messages,
            **kwargs,
        }
        if has_meaningful_text(system_message) and system_message:
            request_kwargs["system"] = self._cached_system(system_message)

        vendor_stream = await self._create(
            self.client.messages.create(**request_kwargs, stream=True)
        )
        async for event in self._relay_stream(vendor_stream, resolved_model):
            yield event

    async def list_models(self) -> list[str]:
        """List model ids from the Anthropic ``/models`` endpoint."""
        return await self._list_openai_models()

    def _prepare_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Prepare kwargs for the API call."""
        prepared = kwargs.copy()
        prepared.setdefault("max_tokens", DEFAULT_MAX_TOKENS)

        if "tools" in prepared:
            tools = self.converter.convert_tool_spec(prepared["tools"])
            if tools:
                tools[-1] = {
                    **tools[-1],
                    "cache_control": {"type": "ephemeral"},
                }
            prepared["tools"] = tools

        return prepared

    def _cached_system(self, system_message: str) -> list[dict[str, Any]]:
        """Return Anthropic's cacheable block form for the static system prefix."""
        return [
            {
                "type": "text",
                "text": system_message,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def _thinking_enabled(self, kwargs: dict[str, Any]) -> bool:
        thinking = kwargs.get("thinking")
        return isinstance(thinking, dict) and thinking.get("type") == "enabled"

    def _mark_message_cache_breakpoint(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not messages:
            return messages

        marked = [*messages]
        last = dict(marked[-1])
        content = last.get("content")

        if isinstance(content, str):
            if not has_meaningful_text(content):
                return marked
            last["content"] = [
                {
                    "type": AnthropicBlock.TEXT,
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            marked[-1] = last
            return marked

        if isinstance(content, list) and content:
            for idx in range(len(content) - 1, -1, -1):
                block = content[idx]
                if _is_cacheable_block(block):
                    blocks = [*content]
                    blocks[idx] = {
                        **block,
                        "cache_control": {"type": "ephemeral"},
                    }
                    last["content"] = blocks
                    marked[-1] = last
                    break

        return marked

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        if reasoning == ReasoningLevel.NONE:
            return {}
        budgets = {
            ReasoningLevel.LOW: 1024,
            ReasoningLevel.MEDIUM: 2048,
            ReasoningLevel.HIGH: 4096,
        }
        return {
            "thinking": {
                "type": "enabled",
                "budget_tokens": budgets[reasoning],
            }
        }


def _ensure_leading_user_message(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if messages and messages[0].get("role") == Role.USER:
        return messages
    return [{"role": Role.USER, "content": EMPTY_USER_FALLBACK_CONTENT}, *messages]


def _is_cacheable_block(block: Any) -> bool:
    if not isinstance(block, dict):
        return False
    block_type = block.get("type")
    if block_type in (AnthropicBlock.THINKING, AnthropicBlock.REDACTED_THINKING):
        return False
    if block_type == AnthropicBlock.TEXT:
        text = block.get("text")
        return isinstance(text, str) and has_meaningful_text(text)
    return True
