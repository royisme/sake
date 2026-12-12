from collections.abc import AsyncIterator, Mapping
from pathlib import Path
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
from sake.agent.runtime.tape import TapeEntryKind
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolResult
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
    ) -> None:
        self.assistant_responses.append(response)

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

    result = await AgentLoop(provider, runtime, LoopConfig(stream=True)).run()

    assert result.status == LoopStatus.PROVIDER_ERROR
    assert result.error_type == "RateLimitError"
    assert runtime.stream_events[0].type == "error"
    assert len(provider.calls) == 1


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
    assert result.error == "read failed"
    assert result.error_type == "error"
    assert len(provider.calls) == 3
    assert ("loop.gate.tripped", {"turn": 3, "tool": "read", "count": 3}) in (
        runtime.events
    )


@pytest.mark.asyncio
async def test_loop_gate_trips_on_varying_arguments_of_one_tool() -> None:
    """A model fighting a schema varies its arguments every retry; keying the
    streak on the tool (not the exact arguments) is what catches it."""
    calls = [
        _tool_call(f"call_{index}", arguments=f'{{"path": "file-{index}.txt"}}')
        for index in range(1, 5)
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
    assert len(provider.calls) == 3
    assert ("loop.gate.tripped", {"turn": 3, "tool": "read", "count": 3}) in (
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
async def test_loop_gate_success_of_another_tool_does_not_reset() -> None:
    """Only a success of the same tool clears its streak."""
    calls = [
        _tool_call("call_1", name="read", arguments='{"path": "a.txt"}'),
        _tool_call("call_2", name="read", arguments='{"path": "b.txt"}'),
        _tool_call("call_3", name="bash", arguments='{"cmd": "ls"}'),
        _tool_call("call_4", name="read", arguments='{"path": "c.txt"}'),
    ]
    provider = FakeProvider([_response("retry", tool_calls=[call]) for call in calls])
    runtime = FakeRuntime(
        batches=[
            _tool_batch(call, status="error", content="tool failed") for call in calls
        ]
    )

    result = await AgentLoop(provider, runtime, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.TOOL_ERROR
    assert result.stop_reason == "loop_gate"
    assert ("loop.gate.tripped", {"turn": 4, "tool": "read", "count": 3}) in (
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
