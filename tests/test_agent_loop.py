import asyncio
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sake.agent.loop import (
    AgentLoop,
    LoopConfig,
    LoopStatus,
    RetryConfig,
    RuntimeContext,
    ToolExecutionBatch,
    TurnSnapshot,
    run_agent_loop,
)
from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolResult
from sake.provider import create_client
from sake.provider.exceptions import (
    APIStatusError,
    BadRequestError,
    ContextLengthError,
    RateLimitError,
)
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
    StreamError,
    StreamEvent,
)


class FakeProvider:
    def __init__(
        self,
        responses: list[CompletionResponse] | None = None,
        *,
        error: Exception | None = None,
        stream_batches: list[list[StreamEvent]] | None = None,
    ) -> None:
        from sake.provider.types.provider_config import ProviderConfig

        self.responses = responses or []
        self.error = error
        self.stream_batches = stream_batches or []
        self.calls: list[dict[str, Any]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        if self.error is not None:
            raise self.error
        for event in self.stream_batches.pop(0):
            yield event

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


class FakeRuntime:
    def __init__(
        self,
        *,
        batches: list[ToolExecutionBatch] | None = None,
        tool_specs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.batches = batches or []
        self.tool_specs = tool_specs or []
        self.assistant_responses: list[CompletionResponse] = []
        self.served_models: list[str | None] = []
        self.executed_calls: list[list[ChatCompletionMessageToolCall]] = []
        self.events: list[tuple[str, Mapping[str, object]]] = []
        self.stream_events: list[StreamEvent] = []
        self.injected_users: list[str] = []

    async def build_context(self) -> RuntimeContext:
        return RuntimeContext(
            messages=[{"role": "user", "content": "goal"}],
            tool_specs=self.tool_specs,
        )

    async def append_assistant_response(
        self,
        response: CompletionResponse,
        *,
        model: str | None = None,
        served_model: str | None = None,
    ) -> None:
        self.assistant_responses.append(response)
        self.served_models.append(served_model)

    async def execute_tool_calls(
        self,
        tool_calls: list[ChatCompletionMessageToolCall],
    ) -> ToolExecutionBatch:
        self.executed_calls.append(tool_calls)
        return self.batches.pop(0)

    async def emit_stream_event(self, event: StreamEvent) -> None:
        self.stream_events.append(event)

    async def append_event(self, event_type: str, data: Mapping[str, object]) -> None:
        self.events.append((event_type, data))

    async def append_user(self, content: str) -> None:
        self.injected_users.append(content)


class _Schedule:
    """Async drain callable returning a scripted list per invocation."""

    def __init__(self, batches: list[list[str]]) -> None:
        self.batches = batches

    async def __call__(self) -> list[str]:
        return self.batches.pop(0) if self.batches else []


@pytest.mark.asyncio
async def test_loop_stops_without_tool_calls() -> None:
    provider = FakeProvider([_response("done")])
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(stream=False),
    ).run()

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    assert result.steps[0].tool_call_count == 0
    assert len(runtime.assistant_responses) == 1


@pytest.mark.asyncio
async def test_loop_empty_length_response_fails_without_pre_stop() -> None:
    truncated = CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.LENGTH,
                message=Message(role=Role.ASSISTANT, content="  \n"),
            )
        ]
    )
    provider = FakeProvider([truncated, _response("should not be called")])
    runtime = FakeRuntime()
    pre_stop_calls = 0

    async def pre_stop() -> str | None:
        nonlocal pre_stop_calls
        pre_stop_calls += 1
        return "auto nudge"

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(stream=False),
        pre_stop=pre_stop,
    ).run()

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.stop_reason == "output_truncated_empty"
    assert result.error == (
        "Response truncated at max_tokens (finish_reason=length) with empty "
        "output; increase max_tokens or reduce reasoning effort."
    )
    assert result.error_type == "OutputTruncatedEmpty"
    assert pre_stop_calls == 0
    assert len(provider.calls) == 1
    assert [payload for name, payload in runtime.events if name == "loop.error"] == [
        {
            "status": "provider_error",
            "error_type": "OutputTruncatedEmpty",
            "message": result.error,
            "status_code": None,
        }
    ]
    assert runtime.events[-2][0] == "loop.error"
    assert runtime.events[-1] == (
        "loop.finish",
        {"status": "provider_error", "stop_reason": "output_truncated_empty"},
    )
    assert runtime.assistant_responses == [truncated]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("reason", ["content_filter", "steered", "max_output_tokens"])
async def test_loop_responses_incomplete_reports_reason_without_nudging(
    stream: bool, reason: str
) -> None:
    response = {
        "status": "incomplete",
        "incomplete_details": {"reason": reason},
        "output": [],
    }

    async def stream_events() -> AsyncIterator[dict[str, Any]]:
        yield {"type": "response.incomplete", "response": response}

    async def create(**_kwargs: Any) -> Any:
        return stream_events() if stream else response

    async def pre_stop() -> str | None:
        pytest.fail("Incomplete responses must stop before pre_stop")

    provider = create_client("openai-responses@gpt-5.5", api_key="test-key")
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    client.with_options = lambda **_kwargs: client
    provider.client = client
    result = await AgentLoop(
        provider, FakeRuntime(), LoopConfig(stream=stream), pre_stop=pre_stop
    ).run()

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.error is not None
    if reason == "max_output_tokens":
        assert result.stop_reason == "output_truncated_empty"
        assert "increase max_tokens" in result.error
    else:
        assert result.stop_reason == "response_incomplete"
        assert result.error_type == "IncompleteResponse"
        assert reason in result.error
        assert "max_tokens" not in result.error


@pytest.mark.asyncio
async def test_loop_nonempty_length_response_completes_normally() -> None:
    truncated_with_text = CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.LENGTH,
                message=Message(role=Role.ASSISTANT, content="partial answer"),
            )
        ]
    )
    provider = FakeProvider([truncated_with_text])
    runtime = FakeRuntime()

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status is LoopStatus.COMPLETED
    assert result.stop_reason == "assistant_completed"
    assert result.assistant_text == "partial answer"


@pytest.mark.asyncio
async def test_loop_records_model_with_usage() -> None:
    provider = FakeProvider(
        [
            CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.STOP,
                        message=Message(role=Role.ASSISTANT, content="done"),
                    )
                ],
                usage=CompletionUsage(
                    prompt_tokens=1, completion_tokens=1, total_tokens=2
                ),
            ),
        ]
    )
    runtime = RuntimeSession(RuntimeConfig(workspace=Path(".")))

    await AgentLoop(provider, runtime, LoopConfig(stream=False), model="model-a").run()

    usage_entries = [
        entry for entry in runtime.tape.entries if entry.kind == TapeEntryKind.USAGE
    ]
    assert usage_entries[-1].payload["model"] == "model-a"


@pytest.mark.asyncio
async def test_loop_executes_tools_then_continues() -> None:
    tool_call = _tool_call("call_1", "read", '{"path": "file.txt"}')
    provider = FakeProvider(
        [
            _response("need tool", tool_calls=[tool_call]),
            _response("final"),
        ],
    )
    runtime = FakeRuntime(
        batches=[
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id="call_1",
                        tool_name="read",
                        status="ok",
                        content="contents",
                    ),
                ],
            ),
        ],
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "need toolfinal"
    assert runtime.executed_calls == [[tool_call]]


@pytest.mark.asyncio
async def test_loop_returns_max_steps_when_bound_is_reached() -> None:
    provider = FakeProvider([_response("again", tool_calls=[_tool_call()])])
    runtime = FakeRuntime(
        batches=[
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id="call_1",
                        tool_name="read",
                        status="ok",
                        content="contents",
                    ),
                ],
            ),
        ],
    )

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(max_steps=1, stream=False),
    ).run()

    assert result.status == LoopStatus.MAX_STEPS
    assert result.stop_reason == "max_steps_reached"


@pytest.mark.asyncio
async def test_loop_copies_config_for_one_run() -> None:
    config = LoopConfig(max_steps=2, stream=False)
    provider = FakeProvider(
        [
            _response("tool", tool_calls=[_tool_call()]),
            _response("done"),
        ],
    )

    class MutatingRuntime(FakeRuntime):
        async def execute_tool_calls(
            self,
            tool_calls: list[ChatCompletionMessageToolCall],
        ) -> ToolExecutionBatch:
            config.max_steps = 1
            return await super().execute_tool_calls(tool_calls)

    runtime = MutatingRuntime(
        batches=[
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id="call_1",
                        tool_name="read",
                        status="ok",
                        content="contents",
                    ),
                ],
            ),
        ],
    )

    result = await AgentLoop(provider, runtime, config).run()

    assert result.status == LoopStatus.COMPLETED
    assert len(provider.calls) == 2
    assert config.max_steps == 1


@pytest.mark.asyncio
async def test_loop_provider_rate_limit_surfaces() -> None:
    provider = FakeProvider(error=RateLimitError("slow down", status_code=429))
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(
            stream=False,
            provider_retry=RetryConfig(max_attempts=1),
        ),
    ).run()

    assert result.status == LoopStatus.PROVIDER_ERROR
    assert result.error_type == "RateLimitError"
    assert [event_type for event_type, _ in runtime.events][-2] == "loop.error"


@pytest.mark.asyncio
async def test_loop_context_length_surfaces() -> None:
    provider = FakeProvider(error=ContextLengthError("too long", status_code=413))
    runtime = FakeRuntime()

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.PROVIDER_ERROR
    assert result.error_type == "ContextLengthError"
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_loop_retries_transient_non_stream_error_then_succeeds() -> None:
    attempts = 0
    runtime = FakeRuntime()

    async def create_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RateLimitError("slow down", status_code=429)
        return _response("done")

    async def stream_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="done", response=_response("unused"))

    result = await run_agent_loop(
        runtime,
        TurnSnapshot(
            model=None,
            stream=False,
            create_completion=create_completion,
            stream_completion=stream_completion,
        ),
        LoopConfig(
            stream=False,
            provider_retry=RetryConfig(
                max_attempts=3,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    )

    assert result.status == LoopStatus.COMPLETED
    assert attempts == 3
    retry_events = [
        event for event in runtime.events if event[0] == "loop.provider_retry"
    ]
    assert len(retry_events) == 2


@pytest.mark.asyncio
async def test_loop_caps_transient_non_stream_retries() -> None:
    provider = FakeProvider(error=RateLimitError("slow down", status_code=429))
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(
            stream=False,
            provider_retry=RetryConfig(
                max_attempts=2,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    ).run()

    assert result.status == LoopStatus.PROVIDER_ERROR
    assert result.error_type == "RateLimitError"
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_loop_retries_transient_api_status_error() -> None:
    # APIStatusError (e.g. 408 Request Timeout) is transient; the loop retry
    # predicate must agree with StreamError.retryable — both go through
    # is_retryable_error, so this case must NOT regress to "not retried".
    attempts = 0
    runtime = FakeRuntime()

    async def create_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise APIStatusError("request timeout", status_code=408)
        return _response("done")

    async def stream_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="done", response=_response("unused"))

    result = await run_agent_loop(
        runtime,
        TurnSnapshot(
            model=None,
            stream=False,
            create_completion=create_completion,
            stream_completion=stream_completion,
        ),
        LoopConfig(
            stream=False,
            provider_retry=RetryConfig(
                max_attempts=2,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    )

    assert result.status == LoopStatus.COMPLETED
    assert attempts == 2


@pytest.mark.asyncio
async def test_loop_does_not_retry_non_transient_error() -> None:
    provider = FakeProvider(error=BadRequestError("bad input", status_code=400))
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(
            stream=False,
            provider_retry=RetryConfig(
                max_attempts=3,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    ).run()

    assert result.status == LoopStatus.PROVIDER_ERROR
    assert result.error_type == "BadRequestError"
    assert len(provider.calls) == 1


def test_retry_delay_cap_holds_with_jitter() -> None:
    # R8: jitter must never push the computed delay past max_delay_seconds.
    from sake.agent.loop.retry import retry_delay_seconds
    from sake.provider.exceptions import LlmError

    config = RetryConfig(
        max_attempts=6,
        base_delay_seconds=10.0,
        max_delay_seconds=10.0,
        jitter_seconds=5.0,
    )
    exc = LlmError("boom")  # no retry_after_seconds -> exercises backoff+jitter
    for attempt in range(1, config.max_attempts + 1):
        for _ in range(50):  # jitter is random; sample enough to catch overflow
            assert retry_delay_seconds(config, attempt, exc) <= config.max_delay_seconds


def test_retry_delay_zero_cap_applies_to_both_paths() -> None:
    """max_delay_seconds=0 is a literal hard ceiling, not "no cap"."""
    from sake.agent.loop.retry import retry_delay_seconds
    from sake.provider.exceptions import LlmError

    config = RetryConfig(
        max_attempts=3,
        base_delay_seconds=10.0,
        max_delay_seconds=0.0,
        jitter_seconds=5.0,
    )
    backoff = LlmError("boom")  # exercises backoff+jitter
    retry_after = LlmError("slow down", retry_after_seconds=120.0)

    assert retry_delay_seconds(config, 3, backoff) == 0.0
    assert retry_delay_seconds(config, 3, retry_after) == 0.0


@pytest.mark.asyncio
async def test_loop_stops_on_fatal_tool_error() -> None:
    provider = FakeProvider([_response("tool", tool_calls=[_tool_call()])])
    runtime = FakeRuntime(
        batches=[
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id="call_1",
                        tool_name="read",
                        status="error",
                        content="fatal read",
                        fatal=True,
                    ),
                ],
            ),
        ],
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.TOOL_ERROR
    assert result.error == "fatal read"


@pytest.mark.asyncio
async def test_loop_streaming_uses_done_response_tool_calls() -> None:
    tool_call = _tool_call("call_1", "read", '{"path": "file.txt"}')
    done = _response("streamed", tool_calls=[tool_call])
    provider = FakeProvider(
        stream_batches=[
            [
                StreamEvent(type="text", delta="streamed"),
                StreamEvent(type="done", response=done),
            ],
            [
                StreamEvent(type="done", response=_response("final")),
            ],
        ],
    )
    runtime = FakeRuntime(
        batches=[
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id="call_1",
                        tool_name="read",
                        status="ok",
                        content="contents",
                    ),
                ],
            ),
        ],
    )
    result = await AgentLoop(provider, runtime, LoopConfig(stream=True)).run()

    assert result.status == LoopStatus.COMPLETED
    assert runtime.stream_events[0].type == "text"
    assert runtime.executed_calls == [[tool_call]]


@pytest.mark.asyncio
async def test_loop_retries_stream_error_before_first_event() -> None:
    attempts = 0
    runtime = FakeRuntime()

    async def create_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return _response("unused")

    async def stream_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RateLimitError("slow down", status_code=429)
        yield StreamEvent(type="done", response=_response("streamed"))

    result = await run_agent_loop(
        runtime,
        TurnSnapshot(
            model=None,
            stream=True,
            create_completion=create_completion,
            stream_completion=stream_completion,
        ),
        LoopConfig(
            stream=True,
            provider_retry=RetryConfig(
                max_attempts=2,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    )

    assert result.status == LoopStatus.COMPLETED
    assert attempts == 2
    assert [event.type for event in runtime.stream_events] == ["done"]


@pytest.mark.asyncio
async def test_loop_does_not_retry_stream_after_done_then_error() -> None:
    attempts = 0
    runtime = FakeRuntime()

    async def create_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return _response("unused")

    async def stream_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal attempts
        attempts += 1
        yield StreamEvent(type="done", response=_response("first"))
        yield StreamEvent(
            type="error",
            error=StreamError.from_exception(
                APIStatusError("unavailable", status_code=503)
            ),
        )

    result = await run_agent_loop(
        runtime,
        TurnSnapshot(
            model=None,
            stream=True,
            create_completion=create_completion,
            stream_completion=stream_completion,
        ),
        LoopConfig(
            stream=True,
            provider_retry=RetryConfig(
                max_attempts=3,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    )

    assert attempts == 1
    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.error_type == "APIStatusError"
    assert [event.type for event in runtime.stream_events] == ["done", "error"]


@pytest.mark.asyncio
async def test_loop_streaming_error_event_surfaces_provider_error() -> None:
    provider = FakeProvider(
        stream_batches=[
            [
                StreamEvent(
                    type="error",
                    error=StreamError.from_exception(
                        RateLimitError("slow down", status_code=429)
                    ),
                ),
            ],
        ],
    )
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(
            stream=True,
            provider_retry=RetryConfig(
                max_attempts=1,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    ).run()

    assert result.status == LoopStatus.PROVIDER_ERROR
    assert result.error_type == "RateLimitError"
    assert runtime.stream_events[0].type == "error"
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_loop_retries_raised_connection_error_after_visible_text() -> None:
    from sake.provider.exceptions import APIConnectionError

    attempts = 0
    runtime = FakeRuntime()

    async def create_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return _response("unused")

    async def stream_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal attempts
        attempts += 1
        yield StreamEvent(type="stream_start")
        if attempts == 1:
            yield StreamEvent(type="text", delta="abc")
            raise APIConnectionError("connection lost")
        yield StreamEvent(type="text", delta="ok")
        yield StreamEvent(type="done", response=_response("ok"))

    result = await run_agent_loop(
        runtime,
        TurnSnapshot(
            model=None,
            stream=True,
            create_completion=create_completion,
            stream_completion=stream_completion,
        ),
        LoopConfig(
            stream=True,
            provider_retry=RetryConfig(
                max_attempts=3,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    )

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text == "ok"
    assert attempts == 2
    assert [e.delta for e in runtime.stream_events if e.type == "text"] == ["abc", "ok"]
    [retry] = [data for kind, data in runtime.events if kind == "loop.provider_retry"]
    assert retry["error_type"] == "APIConnectionError"


_RETRY_NOW = LoopConfig(
    stream=True,
    provider_retry=RetryConfig(max_attempts=2, base_delay_seconds=0, jitter_seconds=0),
)


def _stall_event() -> StreamEvent:
    from sake.provider.exceptions import TimeoutError as ProviderTimeoutError

    return StreamEvent(
        type="error",
        error=StreamError.from_exception(ProviderTimeoutError("stream idle " * 40)),
    )


@pytest.mark.asyncio
async def test_loop_retries_stall_after_thinking_only() -> None:
    thinking = [
        StreamEvent(type="stream_start"),
        StreamEvent(type="thinking_start"),
        StreamEvent(type="thinking_delta", delta="hm"),
        StreamEvent(type="thinking_end"),
    ]
    provider = FakeProvider(
        stream_batches=[
            [*thinking, _stall_event()],
            [
                StreamEvent(type="stream_start"),
                StreamEvent(type="done", response=_response("ok")),
            ],
        ]
    )
    runtime = FakeRuntime()

    result = await AgentLoop(provider, runtime, _RETRY_NOW).run()

    assert result.status is LoopStatus.COMPLETED
    assert [e.type for e in runtime.stream_events] == [
        *(e.type for e in thinking),
        "stream_start",
        "done",
    ]
    [retry] = [data for kind, data in runtime.events if kind == "loop.provider_retry"]
    assert retry["error_type"] == "TimeoutError"
    assert retry["message"] == ("stream idle " * 40)[:200]


@pytest.mark.asyncio
async def test_loop_stops_on_final_stall_after_partial_deltas() -> None:
    partial = [
        StreamEvent(type="thinking_delta", delta="hm"),
        StreamEvent(type="text_delta", delta="abc"),
        StreamEvent(type="tool_call_start", tool_call_id="call_1"),
        _stall_event(),
    ]
    provider = FakeProvider(stream_batches=[partial, partial])
    runtime = FakeRuntime()

    result = await AgentLoop(provider, runtime, _RETRY_NOW).run()

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert len(provider.calls) == 2
    assert not runtime.executed_calls
    assert [event.type for event in runtime.stream_events].count("error") == 1


@pytest.mark.asyncio
async def test_loop_retries_stream_start_then_retryable_error_event() -> None:
    attempts = 0
    runtime = FakeRuntime()

    async def create_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return _response("unused")

    async def stream_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal attempts
        attempts += 1
        yield StreamEvent(type="stream_start")
        if attempts == 1:
            yield StreamEvent(
                type="error",
                error=StreamError.from_exception(
                    RateLimitError(
                        "slow down",
                        status_code=429,
                        retry_after_seconds=0,
                    )
                ),
            )
            return
        yield StreamEvent(type="text", delta="ok")
        yield StreamEvent(type="done", response=_response("ok"))

    result = await run_agent_loop(
        runtime,
        TurnSnapshot(
            model=None,
            stream=True,
            create_completion=create_completion,
            stream_completion=stream_completion,
        ),
        LoopConfig(
            stream=True,
            provider_retry=RetryConfig(
                max_attempts=2,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    )

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text == "ok"
    assert attempts == 2
    assert [e.type for e in runtime.stream_events] == ["stream_start", "text", "done"]


@pytest.mark.asyncio
async def test_run_agent_loop_accepts_injected_provider_functions() -> None:
    calls: list[dict[str, Any]] = []
    runtime = FakeRuntime()

    async def create_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        return _response("done")

    async def stream_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        yield StreamEvent(type="done", response=_response("unused"))

    result = await run_agent_loop(
        runtime,
        TurnSnapshot(
            model="model-a",
            stream=False,
            create_completion=create_completion,
            stream_completion=stream_completion,
        ),
        LoopConfig(stream=False),
    )

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    assert calls[0]["model"] == "model-a"


@pytest.mark.asyncio
async def test_prepare_next_turn_can_swap_model_before_context_build() -> None:
    calls: list[str | None] = []
    runtime = FakeRuntime()

    async def create_a(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        calls.append(model)
        return _response("first")

    async def create_b(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        calls.append(model)
        return _response("second")

    async def stream_completion(
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="done", response=_response("unused"))

    initial = TurnSnapshot(
        model="model-a",
        stream=False,
        create_completion=create_a,
        stream_completion=stream_completion,
    )

    async def prepare_next_turn(
        turn: int,
        snapshot: TurnSnapshot,
    ) -> TurnSnapshot | None:
        if turn == 2:
            return TurnSnapshot(
                model="model-b",
                stream=False,
                create_completion=create_b,
                stream_completion=snapshot.stream_completion,
            )
        return None

    result = await run_agent_loop(
        runtime,
        initial,
        LoopConfig(stream=False),
        get_steering=_Schedule([[], ["continue"], []]),
        prepare_next_turn=prepare_next_turn,
    )

    assert result.status == LoopStatus.COMPLETED
    assert calls == ["model-a", "model-b"]
    assert ("loop.model_change", {"turn": 2, "from": "model-a", "to": "model-b"}) in (
        runtime.events
    )


@pytest.mark.asyncio
async def test_tool_terminate_stops_loop_gracefully_after_batch() -> None:
    provider = FakeProvider(
        [
            _response("tool", tool_calls=[_tool_call()]),
            _response("should not run"),
        ],
    )
    runtime = FakeRuntime(
        batches=[
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id="call_1",
                        tool_name="read",
                        status="ok",
                        content="contents",
                        terminate=True,
                    ),
                ],
            ),
        ],
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert result.stop_reason == "tool_terminate"
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_steering_drained_at_turn_boundary_keeps_loop_alive() -> None:
    # Turn 1 has no tool calls (model would stop), but a steering message
    # arrives at the turn boundary → loop runs a second turn with it injected.
    provider = FakeProvider([_response("done"), _response("acknowledged")])
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(stream=False),
        get_steering=_Schedule([[], ["focus on X"], []]),
    ).run()

    assert result.status == LoopStatus.COMPLETED
    assert runtime.injected_users == ["focus on X"]
    assert len(runtime.assistant_responses) == 2
    assert (
        "steering.injected",
        {"turn": 2, "count": 1, "source": "steering"},
    ) in runtime.events


@pytest.mark.asyncio
async def test_follow_up_drained_only_when_agent_would_stop() -> None:
    # No steering; turn 1 stops. The follow-up queue then restarts the loop.
    provider = FakeProvider([_response("done"), _response("and then")])
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(stream=False),
        get_follow_up=_Schedule([["and then?"], []]),
    ).run()

    assert result.status == LoopStatus.COMPLETED
    assert runtime.injected_users == ["and then?"]
    assert len(runtime.assistant_responses) == 2
    assert (
        "steering.injected",
        {"turn": 2, "count": 1, "source": "follow_up"},
    ) in runtime.events


@pytest.mark.asyncio
async def test_no_queues_behaves_like_single_level_loop() -> None:
    # Default (no drain hooks): stop at the first turn without tool calls.
    provider = FakeProvider([_response("done")])
    runtime = FakeRuntime()

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert runtime.injected_users == []
    assert len(runtime.assistant_responses) == 1


@pytest.mark.asyncio
async def test_steering_at_boundary_does_not_exceed_max_steps() -> None:
    # max_steps=1, and steering arrives at the turn-1 boundary. The bound
    # wins: the loop returns MAX_STEPS rather than running an injected turn
    # past the limit. Locks the steering-vs-MAX_STEPS contract.
    provider = FakeProvider([_response("done"), _response("acknowledged")])
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(max_steps=1, stream=False),
        get_steering=_Schedule([[], ["focus on X"]]),
    ).run()

    assert result.status == LoopStatus.MAX_STEPS
    assert result.stop_reason == "max_steps_reached"
    # No turn ran past the bound, so the queued steering was not injected.
    assert runtime.injected_users == []
    assert len(runtime.assistant_responses) == 1
    assert any(et == "loop.max_steps" for et, _ in runtime.events)


@pytest.mark.asyncio
async def test_steering_all_mode_drains_whole_queue_in_one_turn() -> None:
    # queue_mode is a property of the live drain source, not the loop. We model
    # it directly: the drain callable returns the whole queue in one batch, and
    # the loop injects every item as its own user message before the next turn.
    provider = FakeProvider([_response("done"), _response("ack")])
    runtime = FakeRuntime()

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(stream=False),
        get_steering=_Schedule([[], ["alpha", "beta"], []]),
    ).run()

    assert result.status == LoopStatus.COMPLETED
    # Both messages injected in turn 2, in order, as separate user turns.
    assert runtime.injected_users == ["alpha", "beta"]
    assert (
        "steering.injected",
        {"turn": 2, "count": 2, "source": "steering"},
    ) in runtime.events
    assert len(runtime.assistant_responses) == 2


@pytest.mark.asyncio
async def test_loop_gate_trips_after_three_identical_failures() -> None:
    calls = [
        _tool_call("call_1", arguments='{"path": "file.txt", "line": 1}'),
        _tool_call("call_2", arguments='{"line": 1, "path": "file.txt"}'),
        _tool_call("call_3", arguments='{"path":"file.txt","line":1}'),
        _tool_call("call_4", arguments='{"path":"file.txt","line":1}'),
    ]
    provider = FakeProvider([_response("retry", tool_calls=[call]) for call in calls])
    runtime = FakeRuntime(
        batches=[
            _tool_batch(call, status="error", content="read failed") for call in calls
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.TOOL_ERROR
    assert result.stop_reason == "loop_gate"
    assert result.error is not None
    assert "loop_gate: tool 'read' failed 4 times in a row (error)" in result.error
    assert "read failed" in result.error
    assert result.error_type == "error"
    assert len(provider.calls) == 4
    assert (
        "loop.gate.redirect",
        {"turn": 3, "tool": "read", "status": "error", "count": 3, "redirect": 1},
    ) in runtime.events
    assert ("loop.gate.tripped", {"turn": 4, "tool": "read", "count": 4}) in (
        runtime.events
    )


@pytest.mark.asyncio
async def test_loop_gate_trips_on_varying_arguments_of_one_tool() -> None:
    """A model fighting a schema varies its arguments every retry; keying the
    streak on (tool, status) catches it after redirect budget is exhausted."""
    calls = [
        _tool_call(f"call_{index}", arguments=f'{{"path": "file-{index}.txt"}}')
        for index in range(1, 6)
    ]
    provider = FakeProvider(
        [*[_response("retry", tool_calls=[call]) for call in calls], _response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            _tool_batch(call, status="error", content="read failed") for call in calls
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.TOOL_ERROR
    assert result.stop_reason == "loop_gate"
    assert len(provider.calls) == 4
    assert ("loop.gate.tripped", {"turn": 4, "tool": "read", "count": 4}) in (
        runtime.events
    )


@pytest.mark.asyncio
async def test_loop_gate_success_resets_failure_streak() -> None:
    calls = [_tool_call(f"call_{index}") for index in range(1, 6)]
    statuses = ["error", "error", "ok", "error", "error"]
    provider = FakeProvider(
        [*[_response("retry", tool_calls=[call]) for call in calls], _response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            _tool_batch(call, status=status, content=f"result {index}")
            for index, (call, status) in enumerate(zip(calls, statuses, strict=True), 1)
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert len(provider.calls) == 6
    assert not any(event == "loop.gate.tripped" for event, _ in runtime.events)


@pytest.mark.asyncio
async def test_loop_gate_threshold_zero_disables_gate() -> None:
    calls = [_tool_call(f"call_{index}") for index in range(1, 6)]
    provider = FakeProvider([_response("retry", tool_calls=[call]) for call in calls])
    runtime = FakeRuntime(
        batches=[
            _tool_batch(call, status="error", content="read failed") for call in calls
        ]
    )

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(max_steps=5, loop_gate_threshold=0, stream=False),
    ).run()

    assert result.status == LoopStatus.MAX_STEPS
    assert result.stop_reason == "max_steps_reached"
    assert len(provider.calls) == 5
    assert not any(event == "loop.gate.tripped" for event, _ in runtime.events)


@pytest.mark.asyncio
async def test_loop_gate_tracks_interleaved_tools_independently() -> None:
    """Two different tools failing in alternation each stay below the threshold."""
    calls = [
        _tool_call("call_1", name="read", arguments='{"path": "a.txt"}'),
        _tool_call("call_2", name="bash", arguments='{"cmd": "ls"}'),
        _tool_call("call_3", name="read", arguments='{"path": "b.txt"}'),
        _tool_call("call_4", name="bash", arguments='{"cmd": "pwd"}'),
    ]
    provider = FakeProvider(
        [*[_response("retry", tool_calls=[call]) for call in calls], _response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            _tool_batch(call, status="error", content="tool failed") for call in calls
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert len(provider.calls) == 5
    assert not any(event == "loop.gate.tripped" for event, _ in runtime.events)


@pytest.mark.asyncio
async def test_loop_gate_progress_from_another_tool_resets_stale_streak() -> None:
    """A successful call from another tool clears stale failure streaks."""
    calls = [
        _tool_call("call_1", name="read", arguments='{"path": "a.txt"}'),
        _tool_call("call_2", name="read", arguments='{"path": "b.txt"}'),
        _tool_call("call_3", name="bash", arguments='{"cmd": "ls"}'),
        _tool_call("call_4", name="read", arguments='{"path": "c.txt"}'),
    ]
    provider = FakeProvider(
        [*[_response("step", tool_calls=[call]) for call in calls], _response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            _tool_batch(calls[0], status="invalid_arguments", content="bad args"),
            _tool_batch(calls[1], status="invalid_arguments", content="bad args"),
            _tool_batch(calls[2], status="ok", content="ok"),
            _tool_batch(calls[3], status="invalid_arguments", content="bad args"),
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert not any(
        event in {"loop.gate.redirect", "loop.gate.tripped"}
        for event, _ in runtime.events
    )


@pytest.mark.asyncio
async def test_loop_gate_separates_denied_from_validation_errors() -> None:
    """Switching from invalid_arguments to denied does not compound into a trip."""
    calls = [
        _tool_call("call_1", name="read", arguments="{}"),
        _tool_call("call_2", name="read", arguments="{}"),
        _tool_call("call_3", name="read", arguments='{"path": "/outside"}'),
    ]
    provider = FakeProvider(
        [*[_response("step", tool_calls=[call]) for call in calls], _response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            _tool_batch(calls[0], status="invalid_arguments", content="bad args"),
            _tool_batch(calls[1], status="invalid_arguments", content="bad args"),
            _tool_batch(calls[2], status="denied", content="path_escapes_workspace"),
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert not any(
        event in {"loop.gate.redirect", "loop.gate.tripped"}
        for event, _ in runtime.events
    )


@pytest.mark.asyncio
async def test_loop_gate_redirect_allows_model_to_recover() -> None:
    calls = [
        _tool_call("call_1", name="read", arguments="{}"),
        _tool_call("call_2", name="read", arguments="{}"),
        _tool_call("call_3", name="read", arguments="{}"),
        _tool_call("call_4", name="read", arguments='{"path": "ok.txt"}'),
    ]
    provider = FakeProvider(
        [*[_response("step", tool_calls=[call]) for call in calls], _response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            _tool_batch(calls[0], status="invalid_arguments", content="missing path"),
            _tool_batch(calls[1], status="invalid_arguments", content="missing path"),
            _tool_batch(calls[2], status="invalid_arguments", content="missing path"),
            _tool_batch(calls[3], status="ok", content="file contents"),
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert any(event == "loop.gate.redirect" for event, _ in runtime.events)
    assert not any(event == "loop.gate.tripped" for event, _ in runtime.events)
    assert any("[loop-guard]" in msg for msg in runtime.injected_users)


@pytest.mark.asyncio
async def test_loop_gate_steering_resets_failure_streaks() -> None:
    calls = [
        _tool_call("call_1", name="read", arguments="{}"),
        _tool_call("call_2", name="read", arguments="{}"),
        _tool_call("call_3", name="read", arguments="{}"),
    ]
    steering_queue = [[], [], ["try a different approach"], []]

    async def get_steering() -> list[str]:
        return steering_queue.pop(0) if steering_queue else []

    provider = FakeProvider(
        [*[_response("step", tool_calls=[call]) for call in calls], _response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            _tool_batch(call, status="invalid_arguments", content="bad args")
            for call in calls
        ]
    )

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(stream=False, loop_gate_redirects=0),
        get_steering=get_steering,
    ).run()

    assert result.status == LoopStatus.COMPLETED
    assert not any(event == "loop.gate.tripped" for event, _ in runtime.events)


@pytest.mark.asyncio
async def test_loop_gate_mixed_batch_error_then_ok_does_not_hard_stop() -> None:
    """After a redirect, a mixed [error, ok] batch recovers instead of tripping."""
    calls = [_tool_call(f"c{i}", name="read", arguments="{}") for i in range(1, 4)]
    mixed = [
        _tool_call("c4a", name="read", arguments="{}"),
        _tool_call("c4b", name="read", arguments='{"path": "ok.txt"}'),
    ]
    provider = FakeProvider(
        [
            *[_response("fail", tool_calls=[c]) for c in calls],
            _response("mixed", tool_calls=mixed),
            _response("done"),
        ]
    )
    runtime = FakeRuntime(
        batches=[
            *[_tool_batch(c, status="error", content="boom") for c in calls],
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id="c4a",
                        tool_name="read",
                        status="error",
                        content="boom",
                    ),
                    ToolResult(
                        tool_call_id="c4b",
                        tool_name="read",
                        status="ok",
                        content="ok",
                    ),
                ]
            ),
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert not any(event == "loop.gate.tripped" for event, _ in runtime.events)


@pytest.mark.asyncio
async def test_loop_gate_alternating_statuses_still_accumulate() -> None:
    """Alternating error and denied statuses keep independent buckets and trip."""
    calls = [_tool_call(f"c{i}", name="read", arguments="{}") for i in range(1, 8)]
    statuses = ["invalid_arguments", "denied"] * 3 + ["invalid_arguments"]
    provider = FakeProvider(
        [*[_response("step", tool_calls=[c]) for c in calls], _response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            _tool_batch(c, status=st, content=st)
            for c, st in zip(calls, statuses, strict=True)
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.TOOL_ERROR
    assert result.stop_reason == "loop_gate"
    assert any(event == "loop.gate.redirect" for event, _ in runtime.events)
    assert any(event == "loop.gate.tripped" for event, _ in runtime.events)


def test_loop_redirect_is_classified_as_auto_injected_source() -> None:
    from sake.agent.runtime.surface import AUTO_INJECTED_SOURCES

    assert "pre_stop" in AUTO_INJECTED_SOURCES
    assert "loop_redirect" in AUTO_INJECTED_SOURCES
    assert "steering" not in AUTO_INJECTED_SOURCES
    assert "follow_up" not in AUTO_INJECTED_SOURCES


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted_first", [True, False])
async def test_loop_gate_exhausted_bucket_wins_regardless_of_batch_order(
    exhausted_first: bool,
) -> None:
    """When two tools trip in one batch, an exhausted redirect budget hard-stops."""
    read_calls = [_tool_call(f"r{i}", name="read", arguments="{}") for i in range(1, 4)]
    edit_calls = [_tool_call(f"e{i}", name="edit", arguments="{}") for i in range(1, 3)]
    final_read = _tool_call("r4", name="read", arguments="{}")
    final_edit = _tool_call("e3", name="edit", arguments="{}")
    final_pair = (
        [final_read, final_edit] if exhausted_first else [final_edit, final_read]
    )
    provider = FakeProvider(
        [
            *[_response("r", tool_calls=[c]) for c in read_calls],
            *[_response("e", tool_calls=[c]) for c in edit_calls],
            _response("both", tool_calls=final_pair),
            _response("done"),
        ]
    )
    runtime = FakeRuntime(
        batches=[
            *[_tool_batch(c, status="error", content="read fail") for c in read_calls],
            *[_tool_batch(c, status="error", content="edit fail") for c in edit_calls],
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id=c.id,
                        tool_name=c.function.name,
                        status="error",
                        content=f"{c.function.name} fail",
                    )
                    for c in final_pair
                ]
            ),
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.TOOL_ERROR
    assert result.stop_reason == "loop_gate"
    assert ("loop.gate.tripped", {"turn": 6, "tool": "read", "count": 4}) in (
        runtime.events
    )


@pytest.mark.asyncio
async def test_steering_injected_is_preceded_by_count_user_entries_on_tape(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime.events import RuntimeEvent

    session = RuntimeSession.create(tmp_path)
    session.tape.append_user("initial")
    provider = FakeProvider(
        [
            _response("turn 1"),
            _response("turn 2"),
            _response("turn 3"),
            _response("turn 4"),
        ]
    )
    observed: list[tuple[int, list[str], list[str], object]] = []

    def on_runtime_event(event: RuntimeEvent) -> None:
        if event.type != "steering.injected":
            return
        count = int(event.data["count"])
        raw_preceding = session.tape.entries[-1 - count : -1]
        assert len(raw_preceding) == count
        assert all(e.kind == TapeEntryKind.USER for e in raw_preceding)
        lineage_users = [
            str(e.payload.get("content", ""))
            for e in session.tape.lineage()
            if e.kind == TapeEntryKind.USER
        ]
        preceding_texts = [str(e.payload.get("content", "")) for e in raw_preceding]
        assert lineage_users[-count:] == preceding_texts
        observed.append(
            (count, preceding_texts, lineage_users, event.data.get("source"))
        )

    session.bus.subscribe(on_runtime_event, event_type=RuntimeEvent)

    nudges = ["auto nudge"]

    async def pre_stop() -> str | None:
        return nudges.pop(0) if nudges else None

    result = await AgentLoop(
        provider,
        session,
        LoopConfig(stream=False),
        get_steering=_Schedule([[], ["steer 1", "steer 2"], []]),
        get_follow_up=_Schedule([["follow 1"], [], []]),
        pre_stop=pre_stop,
    ).run()

    assert result.status == LoopStatus.COMPLETED
    assert [count for count, _, _, _ in observed] == [2, 1, 1]
    assert [source for _, _, _, source in observed] == [
        "steering",
        "follow_up",
        "pre_stop",
    ]
    assert observed[0][1] == ["steer 1", "steer 2"]
    assert observed[1][1] == ["follow 1"]
    assert observed[2][1] == ["auto nudge"]


def _tool_batch(
    call: ChatCompletionMessageToolCall,
    *,
    status: str,
    content: str,
) -> ToolExecutionBatch:
    return ToolExecutionBatch(
        results=[
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.function.name,
                status=status,
                content=content,
            )
        ]
    )


def _response(
    content: str,
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
) -> CompletionResponse:
    finish_reason = FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=finish_reason,
                message=Message(
                    role=Role.ASSISTANT,
                    content=content,
                    tool_calls=tool_calls,
                ),
            ),
        ],
    )


def _tool_call(
    call_id: str = "call_1",
    name: str = "read",
    arguments: str = '{"path": "file.txt"}',
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


@pytest.mark.asyncio
async def test_loop_max_steps_none_runs_past_sixty() -> None:
    calls = [_tool_call(f"call_{i}") for i in range(65)]
    provider = FakeProvider(
        [_response("again", tool_calls=[call]) for call in calls] + [_response("done")]
    )
    runtime = FakeRuntime(
        batches=[
            ToolExecutionBatch(
                results=[
                    ToolResult(
                        tool_call_id=call.id,
                        tool_name="read",
                        status="ok",
                        content="contents",
                    )
                ]
            )
            for call in calls
        ]
    )

    result = await AgentLoop(
        provider, runtime, LoopConfig(max_steps=None, stream=False)
    ).run()

    assert result.status == LoopStatus.COMPLETED
    assert len(result.steps) > 60


@pytest.mark.asyncio
async def test_loop_requeues_pending_on_max_steps() -> None:
    provider = FakeProvider([_response("done"), _response("acknowledged")])
    runtime = FakeRuntime()
    requeued: list[tuple[str, list[Any]]] = []

    def requeue(source: Any, items: Any) -> None:
        requeued.append((source, list(items)))

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(max_steps=1, stream=False),
        get_steering=_Schedule([[], ["focus on X"]]),
        requeue_pending=requeue,
    ).run()

    assert result.status == LoopStatus.MAX_STEPS
    assert requeued == [("steering", ["focus on X"])]
    assert runtime.injected_users == []


@pytest.mark.asyncio
async def test_loop_requeues_pending_on_cancel_during_prepare() -> None:
    import asyncio

    provider = FakeProvider([_response("done"), _response("acknowledged")])
    runtime = FakeRuntime()
    requeued: list[tuple[str, list[Any]]] = []

    def requeue(source: Any, items: Any) -> None:
        requeued.append((source, list(items)))

    async def prepare_next_turn(turn: int, snapshot: Any) -> Any:
        if turn == 2:
            raise asyncio.CancelledError
        return snapshot

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(stream=False),
        get_steering=_Schedule([[], ["alpha", "beta"]]),
        prepare_next_turn=prepare_next_turn,
        requeue_pending=requeue,
    ).run()

    assert result.status == LoopStatus.CANCELLED
    assert requeued == [("steering", ["alpha", "beta"])]


@pytest.mark.asyncio
async def test_loop_drains_late_steer_after_pre_stop_returns_none() -> None:
    provider = FakeProvider([_response("done"), _response("acknowledged")])
    runtime = FakeRuntime()

    async def pre_stop() -> str | None:
        return None

    result = await AgentLoop(
        provider,
        runtime,
        LoopConfig(stream=False),
        get_steering=_Schedule([[], [], ["late steer"]]),
        get_follow_up=_Schedule([[]]),
        pre_stop=pre_stop,
    ).run()

    assert result.status == LoopStatus.COMPLETED
    assert runtime.injected_users == ["late steer"]


@pytest.mark.asyncio
async def test_cancel_during_initial_steering_drain_returns_cancelled() -> None:
    import asyncio

    provider = FakeProvider([_response("done")])
    runtime = FakeRuntime()
    started = asyncio.Event()

    async def get_steering() -> list[Any]:
        started.set()
        await asyncio.Event().wait()
        return []

    task = asyncio.create_task(
        AgentLoop(
            provider, runtime, LoopConfig(stream=False), get_steering=get_steering
        ).run()
    )
    await asyncio.wait_for(started.wait(), timeout=5.0)
    task.cancel()
    result = await asyncio.wait_for(task, timeout=5.0)

    assert result.status == LoopStatus.CANCELLED


@pytest.mark.asyncio
async def test_cancel_during_steering_injected_event_does_not_requeue_taped_items() -> (
    None
):
    import asyncio
    from collections import deque
    from threading import Lock
    from types import SimpleNamespace

    from sake.agent.harness import queues

    provider = FakeProvider([_response("done")])
    injected_seen = asyncio.Event()
    release_injected = asyncio.Event()

    class BlockingRuntime(FakeRuntime):
        async def append_event(self, event_type: str, data: Any) -> None:
            await super().append_event(event_type, data)
            if event_type == "steering.injected":
                injected_seen.set()
                await release_injected.wait()

    runtime = BlockingRuntime()
    owner = SimpleNamespace(
        _queue_lock=Lock(),
        steering_queue=deque(["steer me"]),
        follow_up_queue=deque(),
        queue_mode="one_at_a_time",
        _queue_rev=0,
    )

    async def get_steering() -> list[Any]:
        return await queues.drain_steering(owner)

    def requeue(source: Any, items: Any) -> None:
        queues.requeue_source(owner, source, items)

    task = asyncio.create_task(
        AgentLoop(
            provider,
            runtime,
            LoopConfig(stream=False),
            get_steering=get_steering,
            requeue_pending=requeue,
        ).run()
    )
    await asyncio.wait_for(injected_seen.wait(), timeout=5.0)
    task.cancel()
    result = await asyncio.wait_for(task, timeout=5.0)

    assert result.status == LoopStatus.CANCELLED
    assert runtime.injected_users == ["steer me"]
    assert list(owner.steering_queue) == []


class _BlockingFlushTape(InMemoryTape):
    def __init__(self, event_type: str) -> None:
        super().__init__()
        self._event_type = event_type
        self.entered = asyncio.Event()
        self._blocked = False

    async def flush(self) -> None:
        if not self._blocked and any(
            entry.kind == TapeEntryKind.EVENT
            and entry.payload.get("type") == self._event_type
            for entry in self.entries
        ):
            self._blocked = True
            self.entered.set()
            await asyncio.Event().wait()
        await super().flush()


def _tape_event_types(tape: InMemoryTape) -> list[str]:
    return [
        str(entry.payload.get("type"))
        for entry in tape.entries
        if entry.kind == TapeEntryKind.EVENT
    ]


def _tape_finish_statuses(tape: InMemoryTape) -> list[str]:
    return [
        str((entry.payload.get("data") or {}).get("status"))
        for entry in tape.entries
        if entry.kind == TapeEntryKind.EVENT
        and entry.payload.get("type") == "loop.finish"
    ]


@pytest.mark.asyncio
async def test_cancel_on_loop_start_flush_keeps_single_start(tmp_path: Path) -> None:
    tape = _BlockingFlushTape("loop.start")
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=tape)
    task = asyncio.create_task(
        AgentLoop(FakeProvider([]), runtime, LoopConfig(stream=False)).run()
    )
    await asyncio.wait_for(tape.entered.wait(), timeout=5.0)
    task.cancel()
    result = await asyncio.wait_for(task, timeout=5.0)

    events = _tape_event_types(tape)
    assert result.status is LoopStatus.CANCELLED
    assert events.count("loop.start") == 1
    assert events.count("loop.turn.finish") == 0
    assert _tape_finish_statuses(tape) == ["cancelled"]


@pytest.mark.asyncio
async def test_cancel_on_turn_finish_flush_does_not_duplicate_turn_finish(
    tmp_path: Path,
) -> None:
    tape = _BlockingFlushTape("loop.turn.finish")
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=tape)
    task = asyncio.create_task(
        AgentLoop(
            FakeProvider([_response("done")]),
            runtime,
            LoopConfig(stream=False),
        ).run()
    )
    await asyncio.wait_for(tape.entered.wait(), timeout=5.0)
    task.cancel()
    result = await asyncio.wait_for(task, timeout=5.0)

    events = _tape_event_types(tape)
    assert result.status is LoopStatus.CANCELLED
    assert events.count("loop.turn.finish") == 1
    assert events.count("loop.start") == 1
    assert _tape_finish_statuses(tape) == ["cancelled"]


@pytest.mark.asyncio
async def test_cancel_on_finish_flush_keeps_completed_terminal(tmp_path: Path) -> None:
    tape = _BlockingFlushTape("loop.finish")
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=tape)
    task = asyncio.create_task(
        AgentLoop(
            FakeProvider([_response("done")]),
            runtime,
            LoopConfig(stream=False),
        ).run()
    )
    await asyncio.wait_for(tape.entered.wait(), timeout=5.0)
    task.cancel()
    result = await asyncio.wait_for(task, timeout=5.0)

    events = _tape_event_types(tape)
    assert result.status is LoopStatus.COMPLETED
    assert events.count("loop.turn.finish") == 1
    assert events.count("loop.finish") == 1
    assert _tape_finish_statuses(tape) == ["completed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ["loop.turn.finish", "loop.finish"])
async def test_cancel_while_runtime_event_subscriber_hangs_keeps_single_terminal(
    tmp_path: Path, event_type: str
) -> None:
    from sake.agent.runtime.events import RuntimeEvent

    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=InMemoryTape())
    entered = asyncio.Event()

    async def _block(event: RuntimeEvent) -> None:
        if event.type == event_type:
            entered.set()
            await asyncio.Event().wait()

    runtime.bus.subscribe(_block, event_type=RuntimeEvent)
    task = asyncio.create_task(
        AgentLoop(
            FakeProvider([_response("done")]),
            runtime,
            LoopConfig(stream=False),
        ).run()
    )
    await asyncio.wait_for(entered.wait(), timeout=5.0)
    task.cancel()
    result = await asyncio.wait_for(task, timeout=5.0)

    events = _tape_event_types(runtime.tape)
    assert events.count("loop.turn.finish") == 1
    if event_type == "loop.turn.finish":
        assert result.status is LoopStatus.CANCELLED
        assert _tape_finish_statuses(runtime.tape) == ["cancelled"]
    else:
        assert result.status is LoopStatus.COMPLETED
        assert _tape_finish_statuses(runtime.tape) == ["completed"]


@pytest.mark.asyncio
async def test_propagate_cancel_timeout_during_finish_flush_raises_timeout(
    tmp_path: Path,
) -> None:
    tape = _BlockingFlushTape("loop.finish")
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=tape)
    provider = FakeProvider([_response("done")])
    timeout = asyncio.timeout(0.03)

    with pytest.raises(TimeoutError):
        async with timeout:
            await run_agent_loop(
                runtime,
                TurnSnapshot(
                    model=None,
                    stream=False,
                    create_completion=provider.create_chat_completion,
                    stream_completion=provider.stream_chat_completion,
                ),
                LoopConfig(stream=False),
                propagate_cancel=True,
            )

    assert timeout.expired() is True
    assert _tape_event_types(tape).count("loop.turn.finish") == 1
    assert _tape_finish_statuses(tape) == ["completed"]


def test_provider_with_no_sdk_retries_returns_view_without_mutating_original() -> None:
    from sake.provider.clients.anthropic import AnthropicProvider
    from sake.provider.clients.openai import OpenAIProvider
    from sake.provider.clients.openai_responses import OpenAIResponsesProvider
    from sake.provider.types.provider_config import ProviderConfig

    providers = [
        OpenAIProvider(ProviderConfig(provider="openai", api_key="test-key")),
        OpenAIResponsesProvider(
            ProviderConfig(provider="openai-responses", api_key="test-key")
        ),
        AnthropicProvider(ProviderConfig(provider="anthropic", api_key="test-key")),
    ]
    for provider in providers:
        original_retries = provider.client.max_retries
        assert original_retries != 0
        view = provider.with_no_sdk_retries()
        assert view is not provider
        assert view.config is provider.config
        assert provider.client.max_retries == original_retries
        assert view.client.max_retries == 0


@pytest.mark.asyncio
async def test_openai_auto_no_retry_view_shares_route_state() -> None:
    from sake.provider.clients.openai_auto import OpenAIAutoClient
    from sake.provider.types.provider_config import ProviderConfig

    client = OpenAIAutoClient(ProviderConfig(provider="openai", api_key="test-key"))
    original_responses = client._responses
    original_chat = client._chat

    view = client.with_no_sdk_retries()

    assert view is not client
    assert view.config is client.config
    assert view._responses is not original_responses
    assert view._chat is not original_chat
    assert original_responses.client.max_retries != 0
    assert original_chat.client.max_retries != 0
    assert view._responses.client.max_retries == 0
    assert view._chat.client.max_retries == 0

    await view._decide(False)
    assert client._use_responses is False
    await client._decide(True)
    assert view._use_responses is True


@pytest.mark.asyncio
async def test_openai_stream_usage_rejection_persists_across_agent_loop_runs(
    tmp_path: Path,
) -> None:
    from sake.provider.clients.openai import OpenAIProvider
    from sake.provider.types.provider_config import ProviderConfig

    calls: list[dict[str, Any]] = []

    def _chunk(content: str | None = None, finish_reason: str | None = None) -> Any:
        delta = SimpleNamespace(
            content=content, reasoning_content=None, tool_calls=None
        )
        choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice], usage=None, model=None)

    class _Completions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            if len(calls) == 1:
                raise APIStatusError(
                    "unknown parameter: stream_options", status_code=422
                )

            async def _stream() -> AsyncIterator[Any]:
                yield _chunk("hi")
                yield _chunk(finish_reason="stop")

            return _stream()

    class _SDKClient:
        def __init__(self, max_retries: int = 2) -> None:
            self.max_retries = max_retries
            self.chat = SimpleNamespace(completions=_Completions())

        def with_options(self, **kwargs: Any) -> "_SDKClient":
            return _SDKClient(max_retries=int(kwargs.get("max_retries", 2)))

    provider = OpenAIProvider(ProviderConfig(provider="openai", api_key="test-key"))
    await provider.client.close()
    provider.client = _SDKClient()
    runtime = RuntimeSession(RuntimeConfig(workspace=tmp_path))
    await runtime.append_user("hi")
    loop = AgentLoop(provider, runtime, LoopConfig(stream=True), model="gpt-5.5")

    first = await loop.run()
    second = await loop.run()

    assert first.status is LoopStatus.COMPLETED
    assert second.status is LoopStatus.COMPLETED
    assert calls[0]["stream_options"] == {"include_usage": True}
    assert "stream_options" not in calls[1]
    assert len(calls) == 3
    assert "stream_options" not in calls[2]
    assert provider._stream_usage is False
    assert provider.with_no_sdk_retries() is provider.with_no_sdk_retries()


@pytest.mark.asyncio
async def test_openai_stream_generic_422_not_retried_without_usage() -> None:
    from sake.provider.clients.openai import OpenAIProvider
    from sake.provider.types.provider_config import ProviderConfig

    calls: list[dict[str, Any]] = []

    class _Completions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            raise APIStatusError("invalid tool schema", status_code=422)

    provider = OpenAIProvider(ProviderConfig(provider="openai", api_key="test-key"))
    await provider.client.close()
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    with pytest.raises(APIStatusError):
        [
            event
            async for event in provider.stream_chat_completion(
                [{"role": "user", "content": "hi"}], model="gpt-5.5"
            )
        ]

    assert len(calls) == 1
    assert calls[0]["stream_options"] == {"include_usage": True}


@pytest.mark.asyncio
async def test_prepare_next_turn_snapshot_uses_no_sdk_retries_view(
    tmp_path: Path,
) -> None:
    from sake.agent.harness.provider_switch import (
        PendingProviderSwitch,
        prepare_next_turn,
    )
    from sake.provider.clients.openai import OpenAIProvider
    from sake.provider.types.provider_config import ProviderConfig
    from sake.session import FileTapeStore

    class _ManagedProvider:
        async def create_chat_completion(
            self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
        ) -> CompletionResponse:
            return _response("managed")

        async def stream_chat_completion(
            self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
        ) -> AsyncIterator[StreamEvent]:
            if False:
                yield StreamEvent(type="done")

    class _SwitchProvider:
        def __init__(self) -> None:
            self.views = 0
            self.view = _ManagedProvider()

        def with_no_sdk_retries(self) -> _ManagedProvider:
            self.views += 1
            return self.view

        async def create_chat_completion(
            self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
        ) -> CompletionResponse:
            raise AssertionError("raw provider must not be used")

        async def stream_chat_completion(
            self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
        ) -> AsyncIterator[StreamEvent]:
            raise AssertionError("raw provider must not be used")
            if False:
                yield StreamEvent(type="done")

    async def _old_create(
        messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return _response("old")

    async def _old_stream(
        messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        if False:
            yield StreamEvent(type="done")

    record = FileTapeStore(tmp_path / "sessions").create(
        cwd=tmp_path, profile="old", model="old-model"
    )
    old_provider = OpenAIProvider(ProviderConfig(provider="openai", api_key="test-key"))
    await old_provider.client.close()
    switched = _SwitchProvider()
    owner = SimpleNamespace(
        provider=old_provider,
        profile="old",
        model="old-model",
        record=record,
        session=SimpleNamespace(tape=record.tape),
        _pending_provider_switch=PendingProviderSwitch(
            provider=switched, profile="new", model="new-model"
        ),
        _provider_request_kwargs=lambda: {},
    )
    initial = TurnSnapshot(
        model="old-model",
        stream=False,
        create_completion=_old_create,
        stream_completion=_old_stream,
    )

    prepared = await prepare_next_turn(owner, 2, initial)

    assert prepared is not None
    assert switched.views == 1
    assert owner.provider is switched
    assert prepared.model == "new-model"
    assert prepared.create_completion == switched.view.create_chat_completion
    assert prepared.stream_completion == switched.view.stream_chat_completion


@pytest.mark.asyncio
async def test_agent_loop_uses_provider_without_sdk_retries_view() -> None:
    calls: list[str] = []

    class ManagedProvider:
        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            calls.append("managed")
            return _response("done")

        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            if False:
                yield StreamEvent(type="done")

    class StubProvider:
        def with_no_sdk_retries(self) -> ManagedProvider:
            calls.append("view")
            return ManagedProvider()

        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            calls.append("raw")
            return _response("raw")

        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            if False:
                yield StreamEvent(type="done")

    result = await AgentLoop(
        StubProvider(), FakeRuntime(), LoopConfig(stream=False)
    ).run()

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    assert calls == ["view", "managed"]


@pytest.mark.asyncio
async def test_run_agent_loop_propagates_cancel_when_requested() -> None:
    provider = FakeProvider([_response("done")])
    runtime = FakeRuntime()
    started = asyncio.Event()

    async def get_steering() -> list[Any]:
        started.set()
        await asyncio.Event().wait()
        return []

    task = asyncio.create_task(
        run_agent_loop(
            runtime,
            TurnSnapshot(
                model=None,
                stream=False,
                create_completion=provider.create_chat_completion,
                stream_completion=provider.stream_chat_completion,
            ),
            LoopConfig(stream=False),
            get_steering=get_steering,
            propagate_cancel=True,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5.0)

    event_types = [event_type for event_type, _ in runtime.events]
    assert event_types.count("loop.start") == 1
    assert event_types.count("loop.finish") == 1
    assert runtime.events[-1] == (
        "loop.finish",
        {"status": "cancelled", "stop_reason": "cancelled"},
    )
