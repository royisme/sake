"""Auto-selecting OpenAI client: Responses API first, Chat Completions on fallback.

A ``provider: "openai"`` profile may point at a real OpenAI endpoint (which
serves the newer ``/responses`` route) OR at an OpenAI-compatible endpoint
(OpenRouter, local vLLM, a GLM-style proxy) that only implements Chat
Completions. Rather than guess from ``base_url``, this wrapper probes at the
first real call: try Responses, and if the endpoint has no ``/responses`` route
(HTTP 404) fall back to Chat Completions on that same call. The decision is
cached in-process for the client's lifetime; ``auth`` persists it to the
per-profile cache so later clients skip the probe entirely.

The probe is lazy and free — it rides the user's first actual completion call,
so there is no separate synthetic request. A non-404 error (auth, rate limit,
…) is NOT a route signal, so it re-raises without caching a decision.
"""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from sake.provider.client import ProviderClient
from sake.provider.clients.openai import OpenAIProvider
from sake.provider.clients.openai_responses import OpenAIResponsesProvider
from sake.provider.exceptions import APIStatusError
from sake.provider.streaming import COMMITTED_STREAM_EVENTS, closing_stream
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import MessageInput
from sake.provider.types.provider import ProviderMetadata
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamEvent

# ponytail: detection keys on a normalized APIStatusError with status_code 404.
# Because the wrapper only calls the Responses client before falling back, any
# 404 here is unambiguously the missing /responses route — no URL inspection.
# Known ceiling: a model-name typo on a real OpenAI /responses (also 404) would
# wrongly cache supports_responses=False for ~1 week. Self-heals via the TTL or
# cache invalidation; add request-URL disambiguation if it ever bites.
_ROUTE_NOT_FOUND = 404


class OpenAIAutoClient(ProviderClient):
    """Route ``provider: "openai"`` between Responses and Chat Completions.

    Wraps one Responses client and one Chat Completions client built from the
    same config. The first completion call decides the route (try Responses,
    fall back to Chat on a 404); ``on_route_decided`` persists it so the next
    client build goes straight to the right concrete client.
    """

    METADATA = ProviderMetadata(
        name="openai",  # mirrors OpenAIProvider.METADATA.name
        env_key="OPENAI_API_KEY",
        env_api_base="OPENAI_BASE_URL",
    )

    def __init__(
        self,
        provider_config: ProviderConfig,
        *,
        on_route_decided: Callable[[bool], Awaitable[None]] | None = None,
        clients: tuple[ProviderClient, ProviderClient] | None = None,
    ) -> None:
        super().__init__(provider_config)
        if clients is not None:
            # Test seam: inject pre-built (responses, chat) clients to avoid the
            # real SDK construction in __init__. Production passes None.
            self._responses, self._chat = clients
        else:
            self._responses = OpenAIResponsesProvider(provider_config)
            self._chat = OpenAIProvider(provider_config)
        # None = unprobed; True = use Responses; False = use Chat.
        self._route_state: dict[str, bool | None] = {"use_responses": None}
        self._on_route_decided = on_route_decided

    @property
    def _use_responses(self) -> bool | None:
        return self._route_state["use_responses"]

    @_use_responses.setter
    def _use_responses(self, value: bool | None) -> None:
        self._route_state["use_responses"] = value

    @property
    def converter(self) -> Any:
        """Expose the active converter (tests/runtime read it off the client)."""
        return self._responses.converter

    def with_no_sdk_retries(self) -> OpenAIAutoClient:
        view = copy.copy(self)
        view._responses = self._responses.with_no_sdk_retries()
        view._chat = self._chat.with_no_sdk_retries()
        return view

    async def _decide(self, supports: bool) -> None:
        self._use_responses = supports
        if self._on_route_decided is not None:
            # Awaits the persist (a tiny JSON write) rather than fire-and-forget:
            # the decision must land before the call returns, so a fast-follow
            # client build sees it. Negligible cost vs. the completion it follows.
            await self._on_route_decided(supports)

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        if self._use_responses is None:
            try:
                result = await self._responses.create_chat_completion(
                    messages, model, **kwargs
                )
            except APIStatusError as exc:
                if exc.status_code == _ROUTE_NOT_FOUND:
                    await self._decide(False)
                    return await self._chat.create_chat_completion(
                        messages, model, **kwargs
                    )
                raise  # non-404: not a route signal — don't cache a decision
            await self._decide(True)
            return result
        client = self._responses if self._use_responses else self._chat
        return await client.create_chat_completion(messages, model, **kwargs)

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        if self._use_responses is None:
            saw_error = False
            saw_done = False
            committed = False
            try:
                # A missing route raises when the stream opens, on the first pull.
                async with closing_stream(
                    self._responses.stream_chat_completion(messages, model, **kwargs)
                ) as stream:
                    async for event in stream:
                        if event.type == "error":
                            saw_error = True
                        saw_done = saw_done or event.type == "done"
                        committed = committed or event.type in COMMITTED_STREAM_EVENTS
                        yield event
            except APIStatusError as exc:
                if exc.status_code == _ROUTE_NOT_FOUND and not committed:
                    await self._decide(False)
                    async with closing_stream(
                        self._chat.stream_chat_completion(messages, model, **kwargs)
                    ) as stream:
                        async for event in stream:
                            yield event
                    return
                raise
            if saw_done and not saw_error:
                await self._decide(True)
            return
        client = self._responses if self._use_responses else self._chat
        async with closing_stream(
            client.stream_chat_completion(messages, model, **kwargs)
        ) as stream:
            async for event in stream:
                yield event

    async def list_models(self) -> list[str]:
        # Both API paths share the same /models endpoint; never probe Responses here.
        return await self._chat.list_models()
