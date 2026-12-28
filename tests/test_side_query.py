"""Tests for side_query, PromptSuggestion.anchor_of, and EventBus.has_listener."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake.agent.harness.run_state import RunState
from sake.agent.harness.side_query import SideQueryHost, side_query
from sake.agent.runtime import (
    EventBus,
    InMemoryTape,
    PromptSuggestion,
    RuntimeEvent,
    TapeEntryKind,
)
from sake.app.build import build_app_runtime
from sake.provider.client import ProviderClient
from sake.provider.exceptions import LlmError
from sake.provider.types import (
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Message,
    MessageInput,
    PromptTokensDetails,
    ReasoningLevel,
    Role,
    StreamEvent,
)
from sake.session import FileTapeStore


class _FakeProvider(ProviderClient):
    def __init__(
        self,
        response_text: str = "next step",
        *,
        delay_s: float = 0.0,
        error: BaseException | None = None,
        usage: CompletionUsage | None = None,
        finish_reason: FinishReason = FinishReason.STOP,
    ) -> None:
        self.finish_reason = finish_reason
        super().__init__({"provider": "openai", "model": "main-model"})
        self.response_text = response_text
        self.delay_s = delay_s
        self.error = error
        self.usage = usage
        self.calls: list[tuple[str | None, dict[str, Any]]] = []

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        return {"reasoning_level": reasoning}

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append((model, kwargs))
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return CompletionResponse(
            choices=[
                Choice(
                    message=Message(role=Role.ASSISTANT, content=self.response_text),
                    finish_reason=self.finish_reason,
                )
            ],
            usage=self.usage,
        )

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        if False:
            yield None


class _FakeHost:
    def __init__(
        self,
        provider: ProviderClient | None,
        *,
        profile: str | None = "main",
        model: str | None = "main-model",
        role_models: dict[str, str] | None = None,
        client_for_profile_fn: Any | None = None,
    ) -> None:
        self.provider = provider
        self.profile = profile
        self.model = model
        self.role_models = role_models or {}
        self.client_for_profile_fn = client_for_profile_fn
        self.run_state = RunState()

    def _provider_request_kwargs(self) -> dict[str, Any]:
        return {"max_tokens": 4096, "reasoning": {"effort": "high"}}


@pytest.mark.asyncio
async def test_side_query_returns_none_when_provider_missing() -> None:
    host: SideQueryHost = _FakeHost(None, role_models={"fast": "fast-model"})
    assert await side_query(host, "hello") is None


@pytest.mark.asyncio
async def test_side_query_can_refuse_a_cut_off_answer() -> None:
    provider = _FakeProvider("half an ans", finish_reason=FinishReason.LENGTH)
    host = _FakeHost(provider)
    ask = {"slot": "default", "allow_default_fallback": True}
    assert await side_query(host, "write", **ask) == "half an ans"
    assert await side_query(host, "write", **ask, complete_only=True) is None


@pytest.mark.asyncio
async def test_side_query_skips_unconfigured_fast_without_calling_provider() -> None:
    provider = _FakeProvider(error=AssertionError("provider must not be called"))
    host = _FakeHost(provider, role_models={})

    result = await side_query(host, "suggest next")

    assert result is None
    assert provider.calls == []


@pytest.mark.asyncio
async def test_side_query_uses_fast_slot_and_discards_main_kwargs() -> None:
    main_provider = _FakeProvider(error=AssertionError("main provider must not run"))
    fast_provider = _FakeProvider("  try running tests  ")

    def client_for_profile(profile: str, model: str | None) -> ProviderClient:
        assert profile == "fastprof"
        assert model == "mini-1"
        return fast_provider

    host = _FakeHost(
        main_provider,
        role_models={"fast": "fastprof@mini-1"},
        client_for_profile_fn=client_for_profile,
    )

    result = await side_query(host, "suggest next", max_tokens=32)

    assert result == "try running tests"
    assert len(fast_provider.calls) == 1
    called_model, called_kwargs = fast_provider.calls[0]
    assert called_model == "mini-1"
    assert called_kwargs["max_tokens"] == 32
    assert called_kwargs["reasoning_level"] is ReasoningLevel.NONE


@pytest.mark.asyncio
async def test_side_query_allows_default_fallback_when_enabled() -> None:
    provider = _FakeProvider("fallback answer")
    host = _FakeHost(provider, role_models={})

    result = await side_query(
        host,
        "suggest next",
        allow_default_fallback=True,
        max_tokens=24,
    )

    assert result == "fallback answer"
    assert len(provider.calls) == 1
    called_model, called_kwargs = provider.calls[0]
    assert called_model == "main-model"
    assert called_kwargs["max_tokens"] == 24


@pytest.mark.asyncio
async def test_side_query_returns_none_on_blank_output_timeout_and_narrow_errors() -> (
    None
):
    blank_host = _FakeHost(_FakeProvider("   \n  "), role_models={"fast": "m"})
    assert await side_query(blank_host, "p") is None

    slow_host = _FakeHost(_FakeProvider("ok", delay_s=0.2), role_models={"fast": "m"})
    assert await side_query(slow_host, "p", timeout_s=0.01) is None

    for err in (LlmError("net"), RuntimeError("no factory"), KeyError("auth")):
        err_host = _FakeHost(_FakeProvider(error=err), role_models={"fast": "m"})
        assert await side_query(err_host, "p") is None


@pytest.mark.asyncio
async def test_side_query_propagates_cancellation() -> None:
    provider = _FakeProvider("ok", delay_s=1.0)
    host = _FakeHost(provider, role_models={"fast": "m"})
    task = asyncio.create_task(side_query(host, "p", timeout_s=5.0))
    await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_session_side_query_only_traces_usage_and_emits_no_bus_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = _FakeProvider(
        "run pytest",
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=10,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=25),
        ),
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=False,
    )
    runtime.model = "main-model"
    runtime.role_models["fast"] = "fast-model"
    runtime.session.tape.append(TapeEntryKind.USER, {"content": "hi"})
    before_count = len(runtime.session.tape.entries)
    before_projection = runtime.session.tape.provider_entries()
    bus_events: list[Any] = []
    runtime.session.bus.subscribe(bus_events.append)

    result = await runtime.side_query("next prompt?", caller="prompt_suggest")

    assert result == "run pytest"
    added = runtime.session.tape.entries[before_count:]
    assert [e.payload.get("type") for e in added] == ["trace.aux_llm_call"]
    assert runtime.session.tape.provider_entries() == before_projection
    assert bus_events == []
    ledger = runtime.run_state.side_query_ledger
    stats = ledger.snapshot()["prompt_suggest"]
    assert (stats.calls, stats.failed) == (1, 0)
    assert (stats.prompt_tokens, stats.completion_tokens, stats.cached_tokens) == (
        100,
        10,
        25,
    )
    assert ledger.cache_hit_pct() == 25


@pytest.mark.asyncio
async def test_side_query_records_failed_and_timed_out_calls() -> None:
    slow_host: SideQueryHost = _FakeHost(
        _FakeProvider("ok", delay_s=0.2), role_models={"fast": "m"}
    )
    assert (
        await side_query(slow_host, "p", timeout_s=0.01, caller="memory_selector")
        is None
    )
    err_host: SideQueryHost = _FakeHost(
        _FakeProvider(error=LlmError("net")), role_models={"fast": "m"}
    )
    assert await side_query(err_host, "p", caller="memory_selector") is None
    for host in (slow_host, err_host):
        stats = host.run_state.side_query_ledger.snapshot()["memory_selector"]
        assert (stats.calls, stats.failed) == (1, 1)


@pytest.mark.asyncio
async def test_side_query_skipped_fast_slot_records_no_calls() -> None:
    host: SideQueryHost = _FakeHost(_FakeProvider("ok"), role_models={})
    assert await side_query(host, "p", caller="memory_dream") is None
    assert host.run_state.side_query_ledger.total().calls == 0


@pytest.mark.asyncio
async def test_side_query_records_exact_usage_without_tape_writes() -> None:
    provider = _FakeProvider(
        " answer ",
        usage=CompletionUsage(
            prompt_tokens=200,
            completion_tokens=20,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=50),
        ),
    )
    host: SideQueryHost = _FakeHost(provider, role_models={"fast": "m"})
    assert await side_query(host, "p", caller="memory_dream") == "answer"
    ledger = host.run_state.side_query_ledger
    stats = ledger.snapshot()["memory_dream"]
    assert (stats.calls, stats.failed, stats.prompt_tokens) == (1, 0, 200)
    assert (stats.completion_tokens, stats.cached_tokens) == (20, 50)
    assert ledger.cache_hit_pct() == 25


def test_prompt_suggestion_anchor_of_respects_active_lineage() -> None:
    assert PromptSuggestion.anchor_of(None) is None

    tape = InMemoryTape()
    assert PromptSuggestion.anchor_of(tape) is None

    tape.append(TapeEntryKind.SYSTEM, {"content": "sys"})
    assert PromptSuggestion.anchor_of(tape) is None

    u1 = tape.append(TapeEntryKind.USER, {"content": "first"})
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"role": "assistant", "content": "a1"}},
    )
    assert PromptSuggestion.anchor_of(tape) == u1.id

    u2 = tape.append(TapeEntryKind.USER, {"content": "second"})
    assert PromptSuggestion.anchor_of(tape) == u2.id

    # Rewind to u1: u2 is off the active lineage, and a new user turn gets a larger id.
    tape.rewind(u1.id)
    assert PromptSuggestion.anchor_of(tape) == u1.id

    u3 = tape.append(TapeEntryKind.USER, {"content": "third"})
    assert u3.id > u2.id
    assert PromptSuggestion.anchor_of(tape) == u3.id


def test_event_bus_has_listener_ignores_wildcard_subscribers() -> None:
    bus = EventBus()
    assert not bus.has_listener(PromptSuggestion)

    unsub_wildcard = bus.subscribe(lambda _ev: None)
    assert not bus.has_listener(PromptSuggestion)
    assert not bus.has_listener(RuntimeEvent)

    unsub_typed = bus.subscribe(lambda _ev: None, event_type=PromptSuggestion)
    assert bus.has_listener(PromptSuggestion)
    assert not bus.has_listener(RuntimeEvent)

    unsub_typed()
    assert not bus.has_listener(PromptSuggestion)
    unsub_wildcard()
