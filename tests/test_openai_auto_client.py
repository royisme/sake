"""OpenAIAutoClient: Responses-first → Chat-fallback routing on a 404.

The wrapper probes at the first call: Responses success caches True; a 404 on
the Responses route falls back to Chat on the same call and caches False; a
non-404 error re-raises without caching (ambiguous, don't decide).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from sake.provider.clients.openai_auto import OpenAIAutoClient
from sake.provider.exceptions import APIStatusError
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamError, StreamEvent


class _FakeClient:
    """Minimal stand-in for a concrete provider client."""

    def __init__(
        self,
        *,
        create_raises: BaseException | None = None,
        stream_raises: BaseException | None = None,
        models: list[str] | None = None,
        stream_events: list[StreamEvent] | None = None,
    ) -> None:
        self.create_raises = create_raises
        self.stream_raises = stream_raises
        self._models = models or []
        self.stream_events = stream_events
        self.create_calls = 0
        self.stream_calls = 0
        self.list_calls = 0

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        self.create_calls += 1
        if self.create_raises is not None:
            raise self.create_raises
        return CompletionResponse.model_validate(
            {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        )

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.stream_calls += 1
        for event in self.stream_events or []:
            yield event
        if self.stream_raises is not None:
            raise self.stream_raises
        if self.stream_events is not None:
            return
        yield StreamEvent(type="text", delta="hi")
        yield StreamEvent(type="done")

    async def list_models(self) -> list[str]:
        self.list_calls += 1
        return list(self._models)


def _build(
    responses: _FakeClient,
    chat: _FakeClient,
    *,
    on_decided: Any = None,
) -> OpenAIAutoClient:
    cfg = ProviderConfig(provider="openai")
    # Inject the fakes via the test seam so __init__ never builds real SDK clients.
    client = OpenAIAutoClient(
        cfg, on_route_decided=on_decided, clients=(responses, chat)
    )
    return client


def _err(status: int) -> APIStatusError:
    return APIStatusError(f"status {status}", status_code=status)


# ---------------------------------------------------------------------------
# create_chat_completion routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_first_call_responses_success_caches_true():
    responses = _FakeClient()
    chat = _FakeClient()
    decided: list[bool] = []

    async def _on(supports: bool) -> None:
        decided.append(supports)

    client = _build(responses, chat, on_decided=_on)
    await client.create_chat_completion([], model="gpt-4o")

    assert responses.create_calls == 1
    assert chat.create_calls == 0
    assert client._use_responses is True
    assert decided == [True]

    # Subsequent call routes straight to Responses (no re-probe).
    await client.create_chat_completion([], model="gpt-4o")
    assert responses.create_calls == 2
    assert chat.create_calls == 0


@pytest.mark.asyncio
async def test_first_call_404_falls_back_to_chat_caches_false():
    responses = _FakeClient(create_raises=_err(404))
    chat = _FakeClient()
    decided: list[bool] = []

    async def _on(supports: bool) -> None:
        decided.append(supports)

    client = _build(responses, chat, on_decided=_on)
    # The same call that hit the 404 must complete via Chat (no user-visible failure).
    await client.create_chat_completion([], model="gpt-4o")

    assert responses.create_calls == 1
    assert chat.create_calls == 1
    assert client._use_responses is False
    assert decided == [False]

    # Subsequent call routes straight to Chat.
    await client.create_chat_completion([], model="gpt-4o")
    assert responses.create_calls == 1
    assert chat.create_calls == 2


@pytest.mark.asyncio
async def test_first_call_non_404_reraises_does_not_cache():
    responses = _FakeClient(create_raises=_err(401))
    chat = _FakeClient()
    decided: list[bool] = []

    async def _on(supports: bool) -> None:
        decided.append(supports)

    client = _build(responses, chat, on_decided=_on)
    with pytest.raises(APIStatusError):
        await client.create_chat_completion([], model="gpt-4o")

    # A non-404 is NOT a route signal — state stays unprobed, nothing cached.
    assert client._use_responses is None
    assert decided == []
    assert chat.create_calls == 0


# ---------------------------------------------------------------------------
# stream_chat_completion routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_first_call_404_falls_back_to_chat():
    responses = _FakeClient(stream_raises=_err(404))
    chat = _FakeClient()
    decided: list[bool] = []

    async def _on(supports: bool) -> None:
        decided.append(supports)

    client = _build(responses, chat, on_decided=_on)
    events = [e.type async for e in client.stream_chat_completion([], model="gpt-4o")]

    assert "done" in events
    assert responses.stream_calls == 1
    assert chat.stream_calls == 1
    assert client._use_responses is False
    assert decided == [False]


@pytest.mark.asyncio
async def test_stream_first_call_success_caches_true():
    responses = _FakeClient()
    chat = _FakeClient()
    client = _build(responses, chat)
    events = [e.type async for e in client.stream_chat_completion([], model="gpt-4o")]

    assert "done" in events
    assert responses.stream_calls == 1
    assert chat.stream_calls == 0
    assert client._use_responses is True


# ---------------------------------------------------------------------------
# list_models always delegates to Chat (shared /models endpoint)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_models_uses_chat_regardless_of_route():
    responses = _FakeClient(models=["r1"])
    chat = _FakeClient(models=["c1"])
    client = _build(responses, chat)
    models = await client.list_models()
    assert models == ["c1"]
    assert responses.list_calls == 0
    assert chat.list_calls == 1


@pytest.mark.asyncio
async def test_stream_first_call_error_event_does_not_cache_true():
    error = StreamEvent(
        type="error",
        error=StreamError(error_type="APIStatusError", message="boom"),
    )
    responses = _FakeClient(stream_events=[error])
    chat = _FakeClient()
    decided: list[bool] = []

    async def _on(supports: bool) -> None:
        decided.append(supports)

    client = _build(responses, chat, on_decided=_on)
    events = [e.type async for e in client.stream_chat_completion([], model="gpt-4o")]

    assert events == ["error"]
    assert client._use_responses is None
    assert decided == []
    assert chat.stream_calls == 0


@pytest.mark.asyncio
async def test_stream_first_call_error_event_then_done_does_not_cache_true():
    error = StreamEvent(
        type="error",
        error=StreamError(error_type="APIStatusError", message="boom"),
    )
    responses = _FakeClient(stream_events=[error, StreamEvent(type="done")])
    chat = _FakeClient()
    decided: list[bool] = []

    async def _on(supports: bool) -> None:
        decided.append(supports)

    client = _build(responses, chat, on_decided=_on)
    _ = [e.type async for e in client.stream_chat_completion([], model="gpt-4o")]

    assert client._use_responses is None
    assert decided == []


@pytest.mark.asyncio
async def test_stream_first_call_empty_stream_does_not_cache_true():
    responses = _FakeClient(stream_events=[])
    chat = _FakeClient()
    decided: list[bool] = []

    async def _on(supports: bool) -> None:
        decided.append(supports)

    client = _build(responses, chat, on_decided=_on)
    events = [e.type async for e in client.stream_chat_completion([], model="gpt-4o")]

    assert events == []
    assert client._use_responses is None
    assert decided == []


@pytest.mark.asyncio
async def test_stream_first_call_without_done_does_not_cache_true():
    responses = _FakeClient(stream_events=[StreamEvent(type="text", delta="partial")])
    chat = _FakeClient()
    decided: list[bool] = []

    async def _on(supports: bool) -> None:
        decided.append(supports)

    client = _build(responses, chat, on_decided=_on)
    events = [e.type async for e in client.stream_chat_completion([], model="gpt-4o")]

    assert events == ["text"]
    assert client._use_responses is None
    assert decided == []


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", ["text_delta", "tool_call_start", "done"])
async def test_stream_404_after_committed_output_does_not_fall_back(committed: str):
    responses = _FakeClient(
        stream_events=[StreamEvent(type=committed)], stream_raises=_err(404)
    )
    chat = _FakeClient()
    client = _build(responses, chat)
    events: list[str] = []

    with pytest.raises(APIStatusError):
        async for event in client.stream_chat_completion([], model="gpt-4o"):
            events.append(event.type)

    assert events == [committed]
    assert chat.stream_calls == 0
    assert client._use_responses is None
