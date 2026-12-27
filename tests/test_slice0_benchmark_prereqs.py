"""Loop gate, settlement, pricing, auxiliary LLM metering and eval cost accounting."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from sake.agent.harness import Goal
from sake.agent.judge import JudgeService
from sake.agent.loop import AgentLoop, LoopConfig, LoopStatus
from sake.agent.loop.loop_gate import update_failure_streaks
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime import InMemoryTape, RuntimeSession, TapeEntryKind
from sake.agent.runtime.compaction import LLMCompactor
from sake.agent.runtime.tape import TapeEntry
from sake.agent.runtime.telemetry import attach_telemetry, estimate_call_cost
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolRegistry, ToolResult
from sake.app.build import build_app_runtime
from sake.config import Prefs
from sake.eval.stats import collect_usage, sum_usage
from sake.provider.client import ProviderClient
from sake.provider.clients.openai import OpenAIProvider
from sake.provider.exceptions import ContextLengthError, RateLimitError
from sake.provider.pricing import compute_usage_cost
from sake.provider.types import (
    ChatCompletionMessageToolCall,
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
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore

_USAGE = CompletionUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110)


def _reply(
    content: str = "ok", *, usage: CompletionUsage | None = _USAGE
) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                message=Message(role=Role.ASSISTANT, content=content),
                finish_reason=FinishReason.STOP,
            )
        ],
        usage=usage,
    )


def _delegate() -> CompletionResponse:
    call = ChatCompletionMessageToolCall.model_validate(
        {
            "id": "child",
            "type": "function",
            "function": {
                "name": "subagent",
                "arguments": json.dumps({"task": "look", "agent": "general"}),
            },
        }
    )
    return CompletionResponse(
        choices=[
            Choice(
                message=Message(role=Role.ASSISTANT, tool_calls=[call]),
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        usage=_USAGE,
    )


class CountingProvider(ProviderClient):
    """Scripted provider that counts every completion request it receives."""

    def __init__(self, *script: CompletionResponse | BaseException | None) -> None:
        super().__init__({"provider": "openai", "model": "gpt-4o"})
        self.script = list(script)
        self.call_count = 0
        self.no_retry_views = 0

    def with_no_sdk_retries(self) -> CountingProvider:
        self.no_retry_views += 1
        return self

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.call_count += 1
        item = self.script.pop(0)
        if item is None:
            await asyncio.Event().wait()
        if isinstance(item, BaseException):
            raise item
        assert item is not None
        return item

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        response = await self.create_chat_completion(messages, model)
        yield StreamEvent(type="done", response=response)


def _events(tape: InMemoryTape, event_type: str) -> list[dict[str, Any]]:
    return [
        entry.payload.get("data") or {}
        for entry in tape.entries
        if entry.kind is TapeEntryKind.EVENT and entry.payload["type"] == event_type
    ]


async def _approve(question: Any) -> str:
    return "once"


def _app(tmp_path: Path, provider: ProviderClient, *, stream: bool = False) -> Any:
    app = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        model="gpt-4o",
        ask_user=_approve,
    )
    app.loop_config = LoopConfig(stream=stream)
    return app


def _bash(**metadata: Any) -> ToolResult:
    return ToolResult(
        tool_call_id="c",
        tool_name="bash",
        status="error",
        content="boom",
        metadata=metadata,
    )


@pytest.mark.parametrize("batched", [True, False])
def test_nonzero_bash_exits_never_trip_the_loop_gate(batched: bool) -> None:
    streaks: dict[str, int] = {"bash": 2}
    results = [_bash(exit_code=1) for _ in range(3)]
    batches = [results] if batched else [[result] for result in results]

    assert [update_failure_streaks(b, streaks, 3) for b in batches] == [None] * len(
        batches
    )
    assert "bash" not in streaks


def test_bash_without_exit_code_still_trips_the_loop_gate() -> None:
    trip = update_failure_streaks([_bash(), _bash(), _bash()], {}, 3)

    assert trip is not None
    assert trip[1] == 3


async def test_stream_without_done_settles_with_one_terminal_event(
    tmp_path: Path,
) -> None:
    class NoDone(CountingProvider):
        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(type="text_delta", delta="partial")

    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), ToolRegistry([]))
    runtime.tape.append_user("hi")

    result = await AgentLoop(NoDone(), runtime, model="gpt-4o").run()

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.stop_reason == "stream_state_error"
    assert result.error_type == "LoopStateError"
    assert _events(runtime.tape, "loop.finish") == [
        {"status": "provider_error", "stop_reason": "stream_state_error"}
    ]


@pytest.mark.parametrize(
    ("model", "premium"), [("claude-sonnet-4-5", 1.25), ("gpt-4o", 1.0)]
)
def test_cache_writes_carry_the_provider_premium(model: str, premium: float) -> None:
    usage = {"prompt_tokens": 1000, "cache_write_tokens": 1000}
    cost = compute_usage_cost(model, usage)
    base = compute_usage_cost(model, {"prompt_tokens": 1000})

    assert cost.total_cost_usd == pytest.approx(base.total_cost_usd * premium)
    assert estimate_call_cost(model, 1000, 0, 0, None, 1000) == pytest.approx(
        cost.total_cost_usd
    )


async def test_llm_call_without_usage_reports_unknown_cost(tmp_path: Path) -> None:
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), ToolRegistry([]))
    attach_telemetry(runtime, model_getter=lambda: "gpt-4o")
    runtime.tape.append_user("hi")

    await AgentLoop(
        CountingProvider(_reply(usage=None)), runtime, LoopConfig(stream=False)
    ).run()

    assert [t["cost_unknown"] for t in _events(runtime.tape, "trace.llm_call")] == [
        True
    ]


@pytest.mark.parametrize("stream", [False, True])
async def test_every_provider_call_is_metered_exactly_once(
    tmp_path: Path, stream: bool
) -> None:
    provider = CountingProvider(
        _delegate(),
        _reply("child done"),
        _reply("main done"),
        _reply("a title"),
        _reply("UNSURE"),
        _reply("judged turn"),
        _reply('{"ok": true, "reason": "seen"}'),
        _reply("summary"),
    )
    app = _app(tmp_path, provider, stream=stream)

    await app.submit_user("delegate this")
    assert await app.side_query("title?", allow_default_fallback=True) == "a title"
    assert await app.propose_gate("ship") is None
    app.goal = Goal(objective="ship", gate_kind="judge")
    await app.submit_user("finish")
    await app.compact(force=True, keep_recent=1)

    main = _events(app.session.tape, "trace.llm_call")
    aux = _events(app.session.tape, "trace.aux_llm_call")
    assert provider.script == []
    assert provider.call_count == len(main) + len(aux)
    assert [a["source"] for a in aux] == [
        "subagent",
        "side_query",
        "goal_gate",
        "judge",
        "compaction",
    ]
    assert not any(a["is_error"] for a in aux)
    assert set(aux[0]) == {
        "source",
        "caller",
        "model",
        "provider",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "cache_write_tokens",
        "cost_usd",
        "cost_unknown",
        "is_error",
        "duration_ms",
    }
    assert aux[0]["prompt_tokens"] == 100
    assert aux[0]["cached_tokens"] is None
    assert aux[0]["cost_usd"] > 0
    assert aux[0]["cost_unknown"] is False


async def test_session_compaction_is_metered_including_halving_retries(
    tmp_path: Path,
) -> None:
    provider = CountingProvider(
        *[_reply(f"turn {i}") for i in range(6)],
        ContextLengthError("too big"),
        ContextLengthError("still too big"),
        _reply("summary"),
    )
    app = _app(tmp_path, provider)
    for i in range(6):
        await app.submit_user(f"ask {i} " + "x" * 200)

    await app.compact(force=True, keep_recent=1)

    main = _events(app.session.tape, "trace.llm_call")
    aux = _events(app.session.tape, "trace.aux_llm_call")
    assert {a["source"] for a in aux} == {"compaction"}
    assert [a["is_error"] for a in aux][-3:] == [True, True, False]
    assert provider.call_count == len(main) + len(aux)


async def test_side_query_disables_sdk_retries_and_meters_timeouts(
    tmp_path: Path,
) -> None:
    provider = CountingProvider(None)
    app = _app(tmp_path, provider)

    assert (
        await app.side_query(
            "slow?", allow_default_fallback=True, timeout_s=0.05, caller="t"
        )
        is None
    )

    (record,) = _events(app.session.tape, "trace.aux_llm_call")
    assert provider.no_retry_views == 1
    assert (record["caller"], record["is_error"]) == ("t", True)
    assert (record["cost_usd"], record["cost_unknown"]) == (None, True)


async def test_streaming_subagent_call_is_metered_with_cached_tokens(
    tmp_path: Path,
) -> None:
    usage = _USAGE.model_copy(
        update={"prompt_tokens_details": PromptTokensDetails(cached_tokens=40)}
    )
    provider = CountingProvider(_reply("child", usage=usage))
    app = _app(tmp_path, provider, stream=True)

    assert await app.spawn_subagent("look") == "child"

    (record,) = _events(app.session.tape, "trace.aux_llm_call")
    assert (record["source"], record["cached_tokens"]) == ("subagent", 40)


@pytest.mark.parametrize("stream", [True, False])
async def test_cancelling_a_subagent_propagates_and_meters_the_call(
    tmp_path: Path, stream: bool
) -> None:
    provider = CountingProvider(None)
    app = _app(tmp_path, provider, stream=stream)
    task = asyncio.create_task(app.spawn_subagent("block"))
    while not provider.call_count:
        await asyncio.sleep(0.01)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    (record,) = _events(app.session.tape, "trace.aux_llm_call")
    assert record["is_error"] is True
    assert _events(app.session.tape, "subagent.cancelled")
    assert app.subagents_in_flight == 0


async def _cancel_when(task: asyncio.Task[Any], ready: Callable[[], object]) -> None:
    async with asyncio.timeout(5):
        while not ready():
            await asyncio.sleep(0.01)
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("stream", [False, True])
async def test_timed_out_main_request_is_one_unknown_cost_error(
    tmp_path: Path, stream: bool
) -> None:
    provider = CountingProvider(None)
    app = _app(tmp_path, provider, stream=stream)

    with suppress(TimeoutError):
        await asyncio.wait_for(app.submit_user("x"), timeout=0.2)

    (record,) = _events(app.session.tape, "trace.llm_call")
    totals, cost = collect_usage(app.session.tape.entries)
    assert provider.call_count == 1
    assert (record["is_error"], record["cost_unknown"]) == (True, True)
    assert record["error_code"] == "CancelledError"
    assert (cost, totals.cost_complete) == (0.0, False)


@pytest.mark.parametrize("stream", [False, True])
async def test_cancelling_a_retry_sleep_adds_no_phantom_call(
    tmp_path: Path, stream: bool
) -> None:
    provider = CountingProvider(RateLimitError("slow down"))
    app = _app(tmp_path, provider)
    app.loop_config = LoopConfig(
        stream=stream,
        provider_retry=RetryConfig(base_delay_seconds=30, jitter_seconds=0),
    )
    tape = app.session.tape

    await _cancel_when(
        asyncio.create_task(app.submit_user("x")),
        lambda: _events(tape, "loop.provider_retry"),
    )

    (record,) = _events(tape, "trace.llm_call")
    assert provider.call_count == 1
    assert record["error_code"] == "RateLimitError"


@pytest.mark.parametrize("stream", [False, True])
async def test_cancelling_a_tool_adds_no_phantom_main_call(
    tmp_path: Path, stream: bool
) -> None:
    provider = CountingProvider(_delegate(), None)
    app = _app(tmp_path, provider, stream=stream)

    await _cancel_when(
        asyncio.create_task(app.submit_user("x")), lambda: provider.call_count == 2
    )

    (main,) = _events(app.session.tape, "trace.llm_call")
    (aux,) = _events(app.session.tape, "trace.aux_llm_call")
    assert (main["is_error"], aux["is_error"]) == (False, True)


async def test_cancelling_context_build_adds_no_phantom_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = CountingProvider()
    app = _app(tmp_path, provider)
    building = asyncio.Event()

    async def block() -> None:
        building.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(app.session, "build_context", block)

    await _cancel_when(asyncio.create_task(app.submit_user("x")), building.is_set)

    assert _events(app.session.tape, "trace.llm_call") == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("usage", "complete"),
    [
        (CompletionUsage(prompt_tokens=100), False),
        (CompletionUsage(completion_tokens=10), False),
        (CompletionUsage(prompt_tokens=100, cost=0.5), True),
        (CompletionUsage(prompt_tokens=0, completion_tokens=0), True),
    ],
)
async def test_an_estimate_needs_both_token_counts(
    tmp_path: Path, usage: CompletionUsage, complete: bool, stream: bool
) -> None:
    provider = CountingProvider(_reply(usage=usage), _reply(usage=usage))
    app = _app(tmp_path, provider, stream=stream)

    await app.submit_user("x")
    await app.side_query("title?", allow_default_fallback=True)

    (main,) = _events(app.session.tape, "trace.llm_call")
    (aux,) = _events(app.session.tape, "trace.aux_llm_call")
    totals, _ = collect_usage(app.session.tape.entries)
    assert main["cost_unknown"] is aux["cost_unknown"] is not complete
    assert totals.cost_complete is complete


async def test_sdk_retries_cannot_bypass_the_meter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests % 2:
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={})
        return httpx.Response(200, json=_reply().model_dump(mode="json"))

    monkeypatch.setattr(
        "sake.agent.runtime.aux_metering.retry_delay_seconds", lambda *_: 0.0
    )
    provider = OpenAIProvider(
        ProviderConfig(provider="openai", model="gpt-4o", api_key="k")
    )
    provider.client = openai.AsyncOpenAI(
        api_key="k",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    app = _app(tmp_path, provider)
    tape = app.session.tape
    judge = JudgeService(provider=provider, model="gpt-4o")
    judge.tape = tape

    await app.propose_gate("ship")
    await judge.evaluate(condition="done", transcript=[])
    await LLMCompactor(provider, "gpt-4o", "summary", tape=tape).summarize(
        [TapeEntry(id=1, kind="user", payload={"content": "hi"})],
        previous_summary=None,
    )

    records = _events(tape, "trace.aux_llm_call")
    assert requests == len(records) == 6
    assert [r["is_error"] for r in records] == [True, False] * 3
    assert collect_usage(tape.entries)[0].cost_complete is False


async def test_injected_llm_compactor_is_metered_on_the_root_tape(
    tmp_path: Path,
) -> None:
    provider = CountingProvider(_reply("one"), _reply("two"), _reply("summary"))
    app = _app(tmp_path, provider)
    app.compactor = LLMCompactor(provider, "gpt-4o", "summary")

    await app.submit_user("first")
    await app.submit_user("second")
    await app.compact(force=True, keep_recent=1)

    (record,) = _events(app.session.tape, "trace.aux_llm_call")
    main = _events(app.session.tape, "trace.llm_call")
    assert record["source"] == "compaction"
    assert provider.call_count == len(main) + 1 == 3


@pytest.mark.parametrize("events", [[StreamEvent(type="done")], []])
async def test_child_stream_without_a_response_is_metered_as_an_error(
    tmp_path: Path, events: list[StreamEvent]
) -> None:
    class Malformed(CountingProvider):
        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            for event in events:
                yield event

    app = _app(tmp_path, Malformed(), stream=True)

    await app.spawn_subagent("look")

    (record,) = _events(app.session.tape, "trace.aux_llm_call")
    (finish,) = _events(app.session.tape, "subagent.finish")
    assert (record["is_error"], record["cost_unknown"]) == (True, True)
    assert finish["error_type"] == "LoopStateError"


def _tape(*items: tuple[str, dict[str, Any]]) -> list[TapeEntry]:
    return [TapeEntry(id=i, kind=k, payload=p) for i, (k, p) in enumerate(items)]


def _trace(event_type: str, **data: Any) -> tuple[str, dict[str, Any]]:
    return "event", {"type": event_type, "data": data}


_BARE_USAGE = ("usage", {"usage": {"prompt_tokens": 100, "completion_tokens": 10}})


def test_provider_shaped_usage_takes_cost_from_the_trace() -> None:
    totals, cost = collect_usage(
        _tape(_BARE_USAGE, _trace("trace.llm_call", cost_usd=0.25, cost_unknown=False))
    )

    assert cost == 0.25
    assert totals.cost_complete is True
    assert totals.aux_cost_usd is None


def test_auxiliary_cost_is_included_in_the_total() -> None:
    totals, cost = collect_usage(
        _tape(
            _trace("trace.llm_call", cost_usd=0.25, cost_unknown=False),
            _trace("trace.aux_llm_call", cost_usd=0.5, cost_unknown=False),
        )
    )

    assert (cost, totals.aux_cost_usd, totals.cost_complete) == (0.75, 0.5, True)


@pytest.mark.parametrize("event_type", ["trace.llm_call", "trace.aux_llm_call"])
def test_unknown_cost_marks_the_total_incomplete(event_type: str) -> None:
    priced, _ = collect_usage(_tape(_trace("trace.llm_call", cost_usd=0.25)))
    unknown, _ = collect_usage(
        _tape(_trace(event_type, cost_usd=None, cost_unknown=True))
    )

    assert unknown.cost_complete is False
    assert sum_usage([priced, unknown]).cost_complete is False
    assert sum_usage([priced, priced]).cost_complete is True


def test_usage_without_cost_or_trace_is_incomplete() -> None:
    totals, cost = collect_usage(_tape(_BARE_USAGE))

    assert (cost, totals.cost_complete) == (0.0, False)


def test_explicit_model_works_without_profile_or_prefs(tmp_path: Path) -> None:
    app = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=CountingProvider(),
        model="gpt-4o-mini",
    )

    assert app.model == "gpt-4o-mini"
    assert app.record.meta.model == "gpt-4o-mini"


def test_explicit_model_on_resume_updates_the_session_record(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    session_id = _app(tmp_path, CountingProvider()).record.meta.id

    def resume(model: str | None) -> Any:
        return build_app_runtime(
            tmp_path,
            store=store,
            session_id=session_id,
            provider=CountingProvider(),
            model=model,
        )

    for _ in range(2):
        assert resume("gpt-4o-mini").model == "gpt-4o-mini"

    record = store.load(session_id)
    changes = [e for e in record.tape.entries if e.kind is TapeEntryKind.MODEL_CHANGE]
    assert record.meta.model == "gpt-4o-mini"
    assert [e.payload["model"] for e in changes] == ["gpt-4o-mini"]

    resume(None)
    assert store.load(session_id).meta.model == "gpt-4o-mini"


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_model_override_means_no_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank: str
) -> None:
    monkeypatch.setattr(
        "sake.config.effective_prefs", lambda _root: Prefs(model="gpt-4o")
    )

    app = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=CountingProvider(),
        model=blank,
    )

    assert app.model == app.record.meta.model == "gpt-4o"
