"""Tests for tool events emitted by ToolExecutor onto the runtime EventBus."""

import asyncio

import pytest
from pydantic import BaseModel

from sake.agent.runtime.events import EventBus
from sake.agent.runtime.executor import ToolExecutor
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.tool_events import ToolEvent
from sake.agent.runtime.types import RuntimeConfig, ToolExecutionStatus
from sake.agent.tools import (
    ToolContext,
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolSideEffect,
)
from sake.capability.tools import create_core_registry
from sake.provider.types import ChatCompletionMessageToolCall, Function

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class EchoInput(BaseModel):
    value: str


async def echo_handler(input_data: BaseModel) -> ToolOutput:
    data = EchoInput.model_validate(input_data.model_dump())
    return ToolOutput(content=data.value)


async def streaming_handler(
    input_data: BaseModel,
    context: ToolContext,
) -> ToolOutput:
    data = EchoInput.model_validate(input_data.model_dump())
    await context.on_update(f"streaming {data.value}", {"chunk": 1})
    return ToolOutput(content=data.value)


def _echo_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolDefinition(
                name="echo",
                description="Echo a string.",
                input_model=EchoInput,
                handler=echo_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ]
    )


def _streaming_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolDefinition(
                name="stream",
                description="Stream one update.",
                input_model=EchoInput,
                handler=streaming_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ]
    )


def _tool_call(
    call_id: str, name: str, arguments: str
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def _make_executor(
    tmp_path,
    bus: EventBus | None = None,
    registry: ToolRegistry | None = None,
) -> ToolExecutor:
    config = RuntimeConfig(workspace=tmp_path)
    tape = InMemoryTape()
    return ToolExecutor(
        config,
        registry or _echo_registry(),
        tape,
        bus=bus,
    )


def _collect_tool_events(bus: EventBus) -> list[ToolEvent]:
    """Subscribe a collector for ToolEvents and return the growing list."""
    events: list[ToolEvent] = []
    bus.subscribe(events.append, event_type=ToolEvent)
    return events


# ---------------------------------------------------------------------------
# ToolExecutor integration tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_executor_emits_start_then_finish_for_successful_tool(tmp_path) -> None:
    bus = EventBus()
    events = _collect_tool_events(bus)
    executor = _make_executor(tmp_path, bus=bus)

    await executor.execute([_tool_call("c1", "echo", '{"value": "hello"}')])

    assert len(events) == 2
    assert events[0].phase == "start"
    assert events[1].phase == "finish"
    assert events[0].tool_name == "echo"
    assert events[1].tool_name == "echo"
    assert events[0].tool_call_id == "c1"
    assert events[1].tool_call_id == "c1"


@pytest.mark.asyncio
async def test_executor_start_event_carries_arguments(tmp_path) -> None:
    bus = EventBus()
    events = _collect_tool_events(bus)
    executor = _make_executor(tmp_path, bus=bus)

    await executor.execute([_tool_call("c1", "echo", '{"value": "world"}')])

    start = events[0]
    assert start.phase == "start"
    assert start.arguments == {"value": "world"}


@pytest.mark.asyncio
async def test_executor_finish_event_carries_result(tmp_path) -> None:
    bus = EventBus()
    events = _collect_tool_events(bus)
    executor = _make_executor(tmp_path, bus=bus)

    await executor.execute([_tool_call("c1", "echo", '{"value": "hi"}')])

    finish = events[1]
    assert finish.phase == "finish"
    assert finish.result is not None
    assert finish.result.status == ToolExecutionStatus.OK.value
    assert finish.result.content == "hi"


@pytest.mark.asyncio
async def test_executor_emits_update_between_start_and_finish(tmp_path) -> None:
    bus = EventBus()
    events = _collect_tool_events(bus)
    executor = _make_executor(tmp_path, bus=bus, registry=_streaming_registry())

    await executor.execute([_tool_call("c1", "stream", '{"value": "chunk"}')])

    assert [event.phase for event in events] == ["start", "update", "finish"]
    update = events[1].update
    assert update is not None
    assert update.content == "streaming chunk"
    assert update.metadata == {"chunk": 1}


@pytest.mark.asyncio
async def test_core_bash_tool_emits_stdout_update(tmp_path) -> None:
    bus = EventBus()
    events = _collect_tool_events(bus)
    executor = _make_executor(
        tmp_path,
        bus=bus,
        registry=create_core_registry(tmp_path),
    )

    await executor.execute([_tool_call("c1", "bash", '{"cmd": "printf hello"}')])

    updates = [event.update for event in events if event.phase == "update"]
    assert updates
    assert updates[0] is not None
    assert updates[0].content == "hello"
    assert updates[0].metadata == {"stream": "stdout"}


@pytest.mark.asyncio
async def test_executor_sets_cancel_signal_on_timeout(tmp_path) -> None:
    cancel_seen = asyncio.Event()

    async def slow_handler(
        _input_data: BaseModel,
        context: ToolContext,
    ) -> ToolOutput:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            if context.cancel_event.is_set():
                cancel_seen.set()
            raise
        return ToolOutput(content="never")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="slow",
                description="Slow handler.",
                input_model=EchoInput,
                handler=slow_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
                timeout_seconds=0.01,
            ),
        ]
    )
    executor = _make_executor(tmp_path, registry=registry)

    batch = await executor.execute([_tool_call("c1", "slow", '{"value": "x"}')])

    assert batch.results[0].status == ToolExecutionStatus.TIMEOUT.value
    assert cancel_seen.is_set()


@pytest.mark.asyncio
async def test_executor_emits_finish_for_unknown_tool(tmp_path) -> None:
    """finish is emitted even when the tool is unknown (early return path)."""
    bus = EventBus()
    events = _collect_tool_events(bus)
    executor = _make_executor(tmp_path, bus=bus)

    await executor.execute([_tool_call("c1", "no_such_tool", "{}")])

    assert len(events) == 2
    assert events[0].phase == "start"
    assert events[1].phase == "finish"
    assert events[1].result is not None
    assert events[1].result.status == ToolExecutionStatus.UNKNOWN_TOOL.value


@pytest.mark.asyncio
async def test_executor_raising_subscriber_does_not_abort_tool_execution(
    tmp_path,
) -> None:
    """A subscriber that raises must not prevent the tool from completing."""
    good_events: list[ToolEvent] = []
    bus = EventBus()

    def bad_sink(event: ToolEvent) -> None:
        raise RuntimeError("boom")

    bus.subscribe(bad_sink, event_type=ToolEvent)
    bus.subscribe(good_events.append, event_type=ToolEvent)
    executor = _make_executor(tmp_path, bus=bus)

    batch = await executor.execute([_tool_call("c1", "echo", '{"value": "ok"}')])

    # tool still ran and returned OK
    assert batch.results[0].status == ToolExecutionStatus.OK.value
    assert batch.results[0].content == "ok"
    # bad subscriber error was recorded, not raised (once per emit → 2 emits)
    assert len(bus.errors) == 2
    # good subscriber still received both events
    assert len(good_events) == 2


@pytest.mark.asyncio
async def test_executor_without_bus_is_noop(tmp_path) -> None:
    """No bus (None) means no events and no error."""
    executor = _make_executor(tmp_path, bus=None)

    batch = await executor.execute([_tool_call("c1", "echo", '{"value": "x"}')])

    assert batch.results[0].status == ToolExecutionStatus.OK.value


@pytest.mark.asyncio
async def test_executor_multiple_concurrent_calls_each_get_start_finish(
    tmp_path,
) -> None:
    """Each tool call in a batch emits its own start/finish pair."""
    bus = EventBus()
    events = _collect_tool_events(bus)
    executor = _make_executor(tmp_path, bus=bus)

    await executor.execute(
        [
            _tool_call("c1", "echo", '{"value": "a"}'),
            _tool_call("c2", "echo", '{"value": "b"}'),
        ]
    )

    call_ids = {e.tool_call_id for e in events}
    assert call_ids == {"c1", "c2"}
    starts = [e for e in events if e.phase == "start"]
    finishes = [e for e in events if e.phase == "finish"]
    assert len(starts) == 2
    assert len(finishes) == 2


@pytest.mark.asyncio
async def test_executor_cancels_tool_task_on_outer_cancellation(tmp_path) -> None:
    """Cancelling the outer task must cancel the in-flight tool handler (orphan fix)."""
    entered = asyncio.Event()
    torn_down = asyncio.Event()

    async def blocking_handler(
        _input_data: BaseModel,
        context: ToolContext,
    ) -> ToolOutput:
        entered.set()
        try:
            await asyncio.Event().wait()  # blocks forever
        finally:
            torn_down.set()  # set iff the task is actually cancelled
        return ToolOutput(content="unreachable")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="blocking",
                description="Blocks forever.",
                input_model=EchoInput,
                handler=blocking_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ]
    )
    executor = _make_executor(tmp_path, registry=registry)

    outer = asyncio.create_task(
        executor.execute([_tool_call("c1", "blocking", '{"value": "x"}')])
    )
    await asyncio.wait_for(entered.wait(), 2)
    outer.cancel()

    with pytest.raises(asyncio.CancelledError):
        await outer

    assert torn_down.is_set(), "tool handler task was orphaned — not cancelled"


@pytest.mark.asyncio
async def test_executor_sets_cancel_signal_on_outer_cancellation(tmp_path) -> None:
    entered = asyncio.Event()
    cancel_seen_on_cancel = asyncio.Event()

    async def blocking_handler(
        _input_data: BaseModel,
        context: ToolContext,
    ) -> ToolOutput:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if context.cancel_event.is_set():
                cancel_seen_on_cancel.set()
            raise
        return ToolOutput(content="unreachable")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="blocking",
                description="Blocks forever.",
                input_model=EchoInput,
                handler=blocking_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ]
    )
    executor = _make_executor(tmp_path, registry=registry)

    outer = asyncio.create_task(
        executor.execute([_tool_call("c1", "blocking", '{"value": "x"}')])
    )
    await asyncio.wait_for(entered.wait(), 2)
    outer.cancel()

    with pytest.raises(asyncio.CancelledError):
        await outer

    assert cancel_seen_on_cancel.is_set()


@pytest.mark.asyncio
async def test_executor_timeout_stays_timeout_when_handler_swallows_cancel(
    tmp_path,
) -> None:
    cancel_seen = asyncio.Event()

    async def swallowing_handler(
        _input_data: BaseModel,
        context: ToolContext,
    ) -> ToolOutput:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            if context.cancel_event.is_set():
                cancel_seen.set()
            return ToolOutput(content="swallowed cancel")
        return ToolOutput(content="never")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="swallow",
                description="Swallows cancellation.",
                input_model=EchoInput,
                handler=swallowing_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
                timeout_seconds=0.02,
            ),
        ]
    )
    executor = _make_executor(tmp_path, registry=registry)

    batch = await executor.execute([_tool_call("c1", "swallow", '{"value": "x"}')])

    assert batch.results[0].status == ToolExecutionStatus.TIMEOUT.value
    assert cancel_seen.is_set()
