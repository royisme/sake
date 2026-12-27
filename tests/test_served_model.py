"""Tests for upstream served_model observability passthrough."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types as google_types

from sake.agent.loop import AgentLoop, LoopConfig, LoopStatus
from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.events import RuntimeEvent
from sake.agent.runtime.surface import (
    is_tool_pairing_balanced,
    project_provider_messages,
)
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.telemetry import TelemetryObserver, estimate_call_cost
from sake.agent.runtime.types import RuntimeConfig
from sake.eval.models import (
    EvalCase,
    ReplayExpectation,
    ReplayScenario,
    recorded_served_models,
)
from sake.eval.replay import run_replay_scenario
from sake.eval.runner import EvalRunner
from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.provider.clients.converter.google_converter import GoogleConverter
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.clients.converter.openai_responses_converter import (
    OpenAIResponsesConverter,
)
from sake.provider.types.completion_response import (
    Choice,
    CompletionResponse,
    FinishReason,
)
from sake.provider.types.message import (
    ChatCompletionMessageToolCall,
    CompletionUsage,
    Function,
    Message,
)


async def _aiter(items: list[Any]):
    for item in items:
        yield item


def _openai_chunk(content: str | None = None, *, model: str | None = None):
    delta = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None)
    choice = SimpleNamespace(
        delta=delta, finish_reason="stop" if content is None else None
    )
    return SimpleNamespace(choices=[choice], usage=None, model=model)


def _response(*, served_model: str | None = None) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role="assistant", content="hi"),
            )
        ],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        served_model=served_model,
    )


def test_completion_response_defaults_served_model_none() -> None:
    assert CompletionResponse().served_model is None
    dumped = CompletionResponse().model_dump(mode="json")
    assert dumped["served_model"] is None


def test_openai_chat_non_streaming_extracts_model() -> None:
    converter = OpenAICompliantMessageConverter()
    data = {
        "model": "gpt-5.5-2026",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Done"},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    assert converter.convert_response(data).served_model == "gpt-5.5-2026"
    del data["model"]
    assert converter.convert_response(data).served_model is None


@pytest.mark.asyncio
async def test_openai_chat_streaming_captures_first_model() -> None:
    converter = OpenAICompliantMessageConverter()
    events = [
        e
        async for e in converter.convert_stream(
            _aiter(
                [
                    _openai_chunk("Hello", model="gpt-5.5-2026"),
                    _openai_chunk(model="ignored-later"),
                ]
            )
        )
    ]
    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.served_model == "gpt-5.5-2026"


@pytest.mark.asyncio
async def test_openai_chat_streaming_missing_model_is_none() -> None:
    converter = OpenAICompliantMessageConverter()
    events = [
        e
        async for e in converter.convert_stream(
            _aiter([_openai_chunk("hi"), _openai_chunk()])
        )
    ]
    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.served_model is None


def _responses_obj(*, model: str | None = None):
    return SimpleNamespace(
        model=model,
        status="completed",
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="Done")],
            )
        ],
        usage=None,
    )


def test_openai_responses_non_streaming_extracts_model() -> None:
    converter = OpenAIResponsesConverter()
    assert (
        converter.convert_response(_responses_obj(model="gpt-5.5")).served_model
        == "gpt-5.5"
    )
    assert converter.convert_response(_responses_obj()).served_model is None


@pytest.mark.asyncio
async def test_openai_responses_streaming_extracts_model() -> None:
    converter = OpenAIResponsesConverter()
    resp = _responses_obj(model="gpt-5.5-2026")
    events = [
        e
        async for e in converter.convert_stream(
            _aiter(
                [
                    SimpleNamespace(
                        type="response.created",
                        response=SimpleNamespace(model="gpt-5.5-2026"),
                    ),
                    SimpleNamespace(type="response.completed", response=resp),
                ]
            )
        )
    ]
    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.served_model == "gpt-5.5-2026"


@pytest.mark.asyncio
async def test_openai_responses_streaming_fallback_keeps_created_model() -> None:
    converter = OpenAIResponsesConverter()
    events = [
        e
        async for e in converter.convert_stream(
            _aiter(
                [
                    SimpleNamespace(
                        type="response.created",
                        response=SimpleNamespace(model="gpt-5.5-2026"),
                    ),
                    SimpleNamespace(
                        type="response.output_text.delta", output_index=0, delta="hi"
                    ),
                    SimpleNamespace(
                        type="response.completed", response=_responses_obj()
                    ),
                ]
            )
        )
    ]
    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.served_model == "gpt-5.5-2026"


def _anthropic_response(*, model: str | None = None):
    return SimpleNamespace(
        model=model,
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        content=[SimpleNamespace(type="text", text="hi")],
    )


def test_anthropic_non_streaming_extracts_model() -> None:
    converter = AnthropicConverter()
    assert (
        converter.convert_response(_anthropic_response(model="claude-x")).served_model
        == "claude-x"
    )
    assert converter.convert_response(_anthropic_response()).served_model is None


@pytest.mark.asyncio
async def test_anthropic_streaming_extracts_message_start_model() -> None:
    converter = AnthropicConverter()

    async def _events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                model="claude-x-2026",
                usage=SimpleNamespace(input_tokens=1),
            ),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text"),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="hi"),
        )
        yield SimpleNamespace(type="content_block_stop", index=0)
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=1),
        )

    events = [e async for e in converter.convert_stream(_events())]
    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.served_model == "claude-x-2026"


def _google_response(*, model_version: str | None = None):
    candidate = SimpleNamespace(
        content=SimpleNamespace(parts=[google_types.Part.from_text(text="hi")]),
        finish_reason=google_types.FinishReason.STOP,
    )
    return SimpleNamespace(
        model_version=model_version,
        candidates=[candidate],
        usage_metadata=SimpleNamespace(
            prompt_token_count=1, candidates_token_count=1, total_token_count=2
        ),
    )


def test_google_non_streaming_extracts_model_version() -> None:
    converter = GoogleConverter()
    got = converter.convert_response(_google_response(model_version="gemini-x-1"))
    assert got.served_model == "gemini-x-1"
    assert converter.convert_response(_google_response()).served_model is None


@pytest.mark.asyncio
async def test_google_streaming_extracts_first_model_version() -> None:
    converter = GoogleConverter()

    def _chunk(text: str, *, mv: str | None, finish_reason: Any = None):
        cand = SimpleNamespace(
            content=SimpleNamespace(
                parts=[SimpleNamespace(text=text, thought=False, function_call=None)]
            ),
            finish_reason=finish_reason,
        )
        return SimpleNamespace(
            model_version=mv,
            candidates=[cand],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1, candidates_token_count=1, total_token_count=2
            ),
        )

    events = [
        e
        async for e in converter.convert_stream(
            _aiter(
                [
                    _chunk("hi", mv="gemini-x-1"),
                    _chunk(
                        "!",
                        mv="ignored",
                        finish_reason=google_types.FinishReason.STOP,
                    ),
                ]
            )
        )
    ]
    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.served_model == "gemini-x-1"


def _usage_payload(tape: InMemoryTape) -> dict[str, Any]:
    entry = next(e for e in tape.entries if e.kind_value == TapeEntryKind.USAGE)
    return entry.payload


def test_tape_writes_served_model_only_when_differs() -> None:
    tape = InMemoryTape()
    tape.append_assistant_response(
        _response(served_model="b"), model="a", served_model="b"
    )
    assert _usage_payload(tape)["served_model"] == "b"

    tape2 = InMemoryTape()
    tape2.append_assistant_response(_response(served_model="a"), model="a")
    assert "served_model" not in _usage_payload(tape2)

    tape3 = InMemoryTape()
    tape3.append_assistant_response(_response(), model="a")
    payload = _usage_payload(tape3)
    assert "served_model" not in payload
    assert payload["model"] == "a"


def test_tape_falls_back_to_response_served_model() -> None:
    tape = InMemoryTape()
    tape.append_assistant_response(_response(served_model="b"), model="a")
    assert _usage_payload(tape)["served_model"] == "b"


def test_telemetry_records_served_model_and_unknown_pricing(tmp_path: Any) -> None:
    from sake.agent.runtime.engine import RuntimeSession
    from sake.agent.runtime.types import RuntimeConfig

    session = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=InMemoryTape())
    obs = TelemetryObserver(session, model_getter=lambda: "unknown-model-xyz")
    obs._record_llm_success(_response(served_model="served-x"), "unknown-model-xyz")
    events = [
        e for e in session.tape.entries if e.payload.get("type") == "trace.llm_call"
    ]
    assert len(events) == 1
    data = events[0].payload["data"]
    assert data["served_model"] == "served-x"
    assert data["cost_usd"] == estimate_call_cost("unknown-model-xyz", 1, 0, 1)
    assert data["cost_unknown"] is True


def test_telemetry_known_pricing_marks_cost_known(tmp_path: Any) -> None:
    from sake.agent.runtime.engine import RuntimeSession
    from sake.agent.runtime.types import RuntimeConfig

    session = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=InMemoryTape())
    obs = TelemetryObserver(session, model_getter=lambda: "gpt-4o")
    resp = _response()
    assert resp.usage is not None
    resp.usage.cost = None
    obs._record_llm_success(resp, "gpt-4o")
    data = next(
        e.payload["data"]
        for e in session.tape.entries
        if e.payload.get("type") == "trace.llm_call"
    )
    assert data["served_model"] is None
    assert data["cost_unknown"] is False


def _replay_scenario(
    expected: str | None, usage_payload: dict[str, Any]
) -> ReplayScenario:
    return ReplayScenario(
        id="s1",
        entries=[
            {"id": 1, "kind": "usage", "payload": usage_payload},
        ],
        expectation=ReplayExpectation(expected_canonical_model=expected),
    )


def test_eval_replay_expected_canonical_model_match_and_drift() -> None:
    ok = run_replay_scenario(
        _replay_scenario("gpt-5.5", {"model": "gpt-5.5", "served_model": "gpt-5.5"})
    )
    assert ok.passed

    drift = run_replay_scenario(
        _replay_scenario("gpt-5.5", {"model": "gpt-5.5", "served_model": "gpt-5.4"})
    )
    assert not drift.passed
    assert any("expected_canonical_model" in f for f in drift.failures)

    missing = run_replay_scenario(_replay_scenario("gpt-5.5", {}))
    assert not missing.passed
    assert any(
        "served_model" in f or "expected_canonical_model" in f for f in missing.failures
    )

    unset = run_replay_scenario(_replay_scenario(None, {"served_model": "gpt-5.4"}))
    assert unset.passed


class _SeqProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        self._responses: deque[CompletionResponse] = deque(responses)

    async def create_chat_completion(
        self, messages: Any, model: Any = None, **kw: Any
    ) -> CompletionResponse:
        return self._responses.popleft()

    async def stream_chat_completion(
        self, messages: Any, model: Any = None, **kw: Any
    ) -> Any:
        if False:
            yield None


def _loop_response(text: str, served_model: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role="assistant", content=text),
            )
        ],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        served_model=served_model,
    )


@pytest.mark.asyncio
async def test_loop_records_served_model_drift_once_per_change(
    tmp_path: Any, caplog: Any
) -> None:
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=InMemoryTape())
    await runtime.append_user("hi")
    provider = _SeqProvider(
        [
            _loop_response("r1", "deepseek-v4.1-flash-1214"),
            _loop_response("r2", "deepseek-v4.1-flash-1214"),
            _loop_response("r3", "deepseek-v4.1-flash-1220"),
        ]
    )
    batches: deque[list[str]] = deque([[], ["again"], ["again"], []])

    async def get_steering() -> list[str]:
        return batches.popleft() if batches else []

    with caplog.at_level(logging.INFO, logger="sake.agent.loop.runner"):
        await AgentLoop(
            provider,
            runtime,
            LoopConfig(stream=False),
            model="deepseek-v4.1-flash",
            get_steering=get_steering,
        ).run()

    usages = [
        e.payload for e in runtime.tape.entries if e.kind_value == TapeEntryKind.USAGE
    ]
    assert [u["served_model"] for u in usages] == [
        "deepseek-v4.1-flash-1214",
        "deepseek-v4.1-flash-1214",
        "deepseek-v4.1-flash-1220",
    ]
    assert all(u["model"] == "deepseek-v4.1-flash" for u in usages)
    events = [
        e.payload["data"]
        for e in runtime.tape.entries
        if e.kind_value == TapeEntryKind.EVENT
        and e.payload.get("type") == "provider.served_model"
    ]
    assert events == [
        {
            "requested_model": "deepseek-v4.1-flash",
            "served_model": "deepseek-v4.1-flash-1214",
            "previous_served_model": None,
        },
        {
            "requested_model": "deepseek-v4.1-flash",
            "served_model": "deepseek-v4.1-flash-1220",
            "previous_served_model": "deepseek-v4.1-flash-1214",
        },
    ]
    assert sum("served_model" in r.getMessage() for r in caplog.records) == 2
    messages = project_provider_messages(
        runtime.tape.entries, runtime.tape.active_leaf_id
    )
    assert [m.content for m in messages if m.role.value == "assistant"] == [
        "r1",
        "r2",
        "r3",
    ]
    assert "deepseek" not in str([m.model_dump(mode="json") for m in messages])


def test_eval_runner_expected_canonical_model_drift(tmp_path: Any) -> None:
    runner = EvalRunner(project_root=tmp_path)
    case = EvalCase(
        id="case1",
        prompt="hi",
        expected_canonical_model="gpt-5.5",
    )
    ok_entries = [
        SimpleNamespace(
            kind_value="usage",
            payload={"model": "gpt-5.5", "served_model": "gpt-5.5", "usage": {}},
        )
    ]
    import time

    result = runner._finish_trial(
        case, 0, time.perf_counter(), ok_entries, None, {}, None, None, False
    )
    assert result.error is None
    drift_entries = [
        SimpleNamespace(
            kind_value="usage",
            payload={"model": "gpt-5.5", "served_model": "gpt-5.4", "usage": {}},
        )
    ]
    drift = runner._finish_trial(
        case, 0, time.perf_counter(), drift_entries, None, {}, None, None, False
    )
    assert not drift.passed
    assert drift.error is not None and "model" in drift.error.lower()


@pytest.mark.asyncio
async def test_openai_responses_completed_without_model_keeps_stream_model() -> None:
    converter = OpenAIResponsesConverter()
    events = [
        e
        async for e in converter.convert_stream(
            _aiter(
                [
                    SimpleNamespace(
                        type="response.created",
                        response=SimpleNamespace(model="gpt-5.5-2026"),
                    ),
                    SimpleNamespace(
                        type="response.completed",
                        response=_responses_obj(),
                    ),
                ]
            )
        )
    ]
    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.served_model == "gpt-5.5-2026"


@pytest.mark.asyncio
async def test_openai_responses_incomplete_without_model_keeps_stream_model() -> None:
    converter = OpenAIResponsesConverter()
    incomplete = _responses_obj()
    incomplete.status = "incomplete"
    incomplete.incomplete_details = SimpleNamespace(reason="max_output_tokens")
    events = [
        e
        async for e in converter.convert_stream(
            _aiter(
                [
                    SimpleNamespace(
                        type="response.created",
                        response=SimpleNamespace(model="gpt-5.5-2026"),
                    ),
                    SimpleNamespace(
                        type="response.incomplete",
                        response=incomplete,
                    ),
                ]
            )
        )
    ]
    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.served_model == "gpt-5.5-2026"
    assert done.response.choices[0].finish_reason is FinishReason.LENGTH


@pytest.mark.asyncio
async def test_loop_persists_served_model_across_runs_on_runtime(
    tmp_path: Any,
) -> None:
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=InMemoryTape())
    await runtime.append_user("hi")
    provider = _SeqProvider(
        [
            _loop_response("r1", "canonical-model"),
            _loop_response("r2", "canonical-model"),
            _loop_response("r3", "alias-model"),
        ]
    )

    for _ in range(3):
        result = await AgentLoop(
            provider,
            runtime,
            LoopConfig(stream=False),
            model="alias-model",
        ).run()
        assert result.status is LoopStatus.COMPLETED

    events = [
        e.payload["data"]
        for e in runtime.tape.entries
        if e.kind_value == TapeEntryKind.EVENT
        and e.payload.get("type") == "provider.served_model"
    ]
    assert events == [
        {
            "requested_model": "alias-model",
            "served_model": "canonical-model",
            "previous_served_model": None,
        },
        {
            "requested_model": "alias-model",
            "served_model": "alias-model",
            "previous_served_model": "canonical-model",
        },
    ]


@pytest.mark.asyncio
async def test_cancel_while_served_model_subscriber_hangs_keeps_pairing(
    tmp_path: Any,
) -> None:
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=InMemoryTape())
    await runtime.append_user("hi")
    tool_call = ChatCompletionMessageToolCall(
        id="call_1",
        type="function",
        function=Function(name="read", arguments='{"path": "file.txt"}'),
    )

    class _ToolProvider:
        async def create_chat_completion(
            self, messages: Any, model: Any = None, **kwargs: Any
        ) -> CompletionResponse:
            return CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.TOOL_CALLS,
                        message=Message(
                            role="assistant",
                            content=None,
                            tool_calls=[tool_call],
                        ),
                    )
                ],
                served_model="canonical-model",
            )

        async def stream_chat_completion(
            self, messages: Any, model: Any = None, **kwargs: Any
        ) -> Any:
            if False:
                yield None

    entered = asyncio.Event()

    async def _block_on_served_model(event: RuntimeEvent) -> None:
        if event.type == "provider.served_model":
            entered.set()
            await asyncio.Event().wait()

    runtime.bus.subscribe(_block_on_served_model, event_type=RuntimeEvent)
    task = asyncio.create_task(
        AgentLoop(
            _ToolProvider(),
            runtime,
            LoopConfig(stream=False),
            model="alias-model",
        ).run()
    )
    await asyncio.wait_for(entered.wait(), timeout=5.0)
    task.cancel()
    result = await asyncio.wait_for(task, timeout=5.0)

    assert result.status is LoopStatus.CANCELLED
    assert is_tool_pairing_balanced(runtime.tape.entries) is True


def test_recorded_served_models_ignores_request_side_and_non_llm_entries() -> None:
    entries = [
        SimpleNamespace(
            kind_value="event",
            payload={
                "type": "subagent.start",
                "model": "cheap-subagent",
                "data": {"model": "cheap-subagent"},
            },
        ),
        SimpleNamespace(
            kind_value="model_change",
            payload={"model": "cheap-model", "served_model": "cheap-model"},
        ),
        SimpleNamespace(
            kind_value="event",
            payload={
                "type": "trace.llm_call",
                "data": {
                    "model": "request-alias",
                    "is_error": True,
                    "error_code": "APIStatusError",
                    "retry_attempt": 1,
                },
            },
        ),
        SimpleNamespace(
            kind_value="event",
            payload={
                "type": "trace.llm_call",
                "data": {
                    "model": "request-alias",
                    "served_model": "gpt-5.5",
                    "is_error": False,
                    "retry_attempt": 1,
                },
            },
        ),
        SimpleNamespace(
            kind_value="usage",
            payload={"model": "request-alias", "served_model": "gpt-5.5", "usage": {}},
        ),
    ]

    assert recorded_served_models(entries) == ["gpt-5.5", "gpt-5.5"]


def test_eval_canonical_model_ignores_subagent_and_failed_retry_events() -> None:
    scenario = ReplayScenario(
        id="retry-and-subagent",
        entries=[
            {
                "id": 1,
                "kind": "event",
                "payload": {
                    "type": "subagent.start",
                    "model": "cheap-subagent",
                    "data": {"model": "cheap-subagent"},
                },
            },
            {
                "id": 2,
                "kind": "event",
                "payload": {
                    "type": "trace.llm_call",
                    "data": {
                        "model": "request-alias",
                        "is_error": True,
                        "error_code": "APIStatusError",
                    },
                },
            },
            {
                "id": 3,
                "kind": "event",
                "payload": {
                    "type": "trace.llm_call",
                    "data": {
                        "model": "request-alias",
                        "served_model": "gpt-5.5",
                        "is_error": False,
                        "retry_attempt": 1,
                    },
                },
            },
            {
                "id": 4,
                "kind": "usage",
                "payload": {
                    "model": "request-alias",
                    "served_model": "gpt-5.5",
                    "usage": {},
                },
            },
        ],
        expectation=ReplayExpectation(expected_canonical_model="gpt-5.5"),
    )

    result = run_replay_scenario(scenario)
    assert result.passed, result.failures


def test_eval_canonical_model_not_passed_without_explicit_served_model() -> None:
    scenario = ReplayScenario(
        id="missing-served-model",
        entries=[
            {
                "id": 1,
                "kind": "event",
                "payload": {
                    "type": "trace.llm_call",
                    "data": {
                        "model": "gpt-5.5",
                        "is_error": False,
                    },
                },
            },
            {
                "id": 2,
                "kind": "usage",
                "payload": {"model": "gpt-5.5", "usage": {}},
            },
        ],
        expectation=ReplayExpectation(expected_canonical_model="gpt-5.5"),
    )

    result = run_replay_scenario(scenario)
    assert not result.passed
    assert any("expected_canonical_model" in failure for failure in result.failures)
