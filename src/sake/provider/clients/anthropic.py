# Tool calling docs - https://docs.anthropic.com/en/docs/build-with-claude/tool-use

import asyncio
import copy
import re
from collections.abc import AsyncIterator
from typing import Any

import anthropic
from anthropic._constants import MODEL_NONSTREAMING_TOKENS

from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.clients.converter.anthropic_blocks import AnthropicBlock
from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.provider.clients.converter.transform import (
    EMPTY_USER_FALLBACK_CONTENT,
    has_meaningful_text,
)
from sake.provider.exceptions import BadRequestError
from sake.provider.streaming import closing_stream
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import Provider, ReasoningLevel, Role
from sake.provider.types.message import MessageInput
from sake.provider.types.provider import ProviderMetadata
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamEvent

DEFAULT_MAX_TOKENS = 4096
DEFAULT_STREAM_MAX_TOKENS = 16384
MIN_THINKING_BUDGET = 1024
MIN_ANSWER_TOKENS = 1024
# Opus 4.6+, Sonnet 4.6 and the 5.x models take adaptive thinking (4.7 and later
# reject budget_tokens); older ids and Anthropic-compatible gateways need a budget.
_ADAPTIVE_THINKING_MODEL = re.compile(
    r"claude-(opus-4-[678]|sonnet-4-6|(opus|sonnet|haiku)-5|fable|mythos)"
)
_LEGACY_THINKING_BUDGETS = {
    "low": 1024,
    "medium": 2048,
    "high": 4096,
    "xhigh": 4096,
    "max": 4096,
}
# SDK 2.x rejects non-streaming requests above 600s (~21,333 tokens at standard rate).
NONSTREAMING_MAX_TOKENS = 21_333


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

    def with_no_sdk_retries(self) -> "AnthropicProvider":
        view = copy.copy(self)
        view.client = self.client.with_options(max_retries=0)
        return view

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
        if config.timeout is not None:
            kwargs["timeout"] = config.timeout
        return kwargs

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create a chat completion using the Anthropic API."""
        resolved_model = self.resolve_model(model)
        kwargs = self._prepare_kwargs(kwargs, model=resolved_model, stream=False)
        system_message, converted_messages = self.converter.convert_request(
            messages,
            include_thinking=self._thinking_enabled(kwargs),
        )
        converted_messages = _ensure_leading_user_message(converted_messages)
        converted_messages = self._mark_message_cache_breakpoint(converted_messages)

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
        resolved_model = self.resolve_model(model)
        kwargs = self._prepare_kwargs(kwargs, model=resolved_model, stream=True)
        system_message, converted_messages = self.converter.convert_request(
            messages,
            include_thinking=self._thinking_enabled(kwargs),
        )
        converted_messages = _ensure_leading_user_message(converted_messages)
        converted_messages = self._mark_message_cache_breakpoint(converted_messages)

        request_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": converted_messages,
            **kwargs,
        }
        if has_meaningful_text(system_message) and system_message:
            request_kwargs["system"] = self._cached_system(system_message)

        first_deadline = (
            asyncio.get_running_loop().time() + self.config.stream_first_timeout
        )
        vendor_stream = await self._create(
            self.client.messages.create(**request_kwargs, stream=True),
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
        """List model ids from the Anthropic ``/models`` endpoint."""
        return await self._list_openai_models()

    def _prepare_kwargs(
        self, kwargs: dict[str, Any], *, model: str, stream: bool
    ) -> dict[str, Any]:
        prepared = kwargs.copy()
        # API version 2026-10-21 (anthropic SDK 2.x) rejects sampling parameters
        # on every model; the goal judge still sends them for other providers.
        for name in ("temperature", "top_p", "top_k"):
            prepared.pop(name, None)
        max_tokens = prepared.pop("max_tokens", None)
        if max_tokens is None:
            max_tokens = self.config.max_tokens
        if max_tokens is None:
            max_tokens = DEFAULT_STREAM_MAX_TOKENS if stream else DEFAULT_MAX_TOKENS
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens < 1
        ):
            raise BadRequestError("Anthropic max_tokens must be a positive integer.")
        model_cap = model_registry.lookup(model).max_tokens
        if model_cap is not None:
            max_tokens = min(max_tokens, model_cap)
        if not stream:
            max_tokens = min(max_tokens, NONSTREAMING_MAX_TOKENS)
            if (sdk_cap := MODEL_NONSTREAMING_TOKENS.get(model)) is not None:
                max_tokens = min(max_tokens, sdk_cap)
        prepared["max_tokens"] = max_tokens
        thinking = prepared.get("thinking")
        if (
            isinstance(thinking, dict)
            and thinking.get("type") == "disabled"
            and not model_registry.lookup(model).supports_reasoning
        ):
            prepared.pop("thinking")
        thinking = prepared.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") == "adaptive":
            if _ADAPTIVE_THINKING_MODEL.search(model):
                output_config = prepared.get("output_config")
                if isinstance(output_config, dict) and isinstance(
                    output_config.get("effort"), str
                ):
                    prepared["output_config"] = {
                        **output_config,
                        "effort": model_registry.clamp_reasoning(
                            model, output_config["effort"]
                        ),
                    }
            else:
                effort = prepared.pop("output_config")["effort"]
                prepared["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": _LEGACY_THINKING_BUDGETS[effort],
                }
        thinking = prepared.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") in (
            "enabled",
            "adaptive",
        ):
            prepared["thinking"] = {
                **thinking,
                "display": thinking.get("display") or "summarized",
            }
        if self._thinking_enabled(prepared):
            thinking = prepared["thinking"]
            budget = thinking.get("budget_tokens")
            if isinstance(budget, int):
                clamped = min(budget, max_tokens - MIN_ANSWER_TOKENS)
                if clamped < MIN_THINKING_BUDGET:
                    msg = (
                        f"Anthropic max_tokens ({max_tokens}) cannot fit the minimum "
                        f"thinking budget ({MIN_THINKING_BUDGET}) plus "
                        f"{MIN_ANSWER_TOKENS} answer tokens for {model}. "
                        "Increase the output cap if the model allows it, "
                        "or disable thinking."
                    )
                    raise BadRequestError(msg)
                if clamped != budget:
                    prepared["thinking"] = {**thinking, "budget_tokens": clamped}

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
        return isinstance(thinking, dict) and thinking.get("type") in (
            "enabled",
            "adaptive",
        )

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
            return {"thinking": {"type": "disabled"}}
        return {
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": reasoning.value},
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
