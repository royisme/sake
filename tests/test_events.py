"""Unit tests for the runtime EventBus primitive and approval fail-fast."""

import asyncio
import logging
import time
from dataclasses import dataclass

import pytest
from pydantic import BaseModel

from sake.agent.runtime import (
    ApprovalRequest,
    EventBus,
    RuntimeConfig,
    RuntimeEvent,
    RuntimeSession,
    ToolExecutionStatus,
)
from sake.agent.runtime.types import ToolPolicyRequest
from sake.agent.tools import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolSideEffect,
)
from sake.agent.tools.policy import PolicyDecision
from sake.provider.types import ChatCompletionMessageToolCall, Function


@dataclass
class OtherEvent:
    value: int


@pytest.mark.asyncio
async def test_emit_calls_sync_and_async_subscribers_in_order() -> None:
    seen: list[str] = []
    bus = EventBus()

    def first(event: RuntimeEvent) -> None:
        seen.append("first")

    async def second(event: RuntimeEvent) -> None:
        seen.append("second")

    bus.subscribe(first)
    bus.subscribe(second)

    result = await bus.emit(RuntimeEvent(type="x"))

    assert seen == ["first", "second"]
    assert isinstance(result, RuntimeEvent)


@pytest.mark.asyncio
async def test_event_type_filter_skips_non_matching_events() -> None:
    runtime_seen: list[RuntimeEvent] = []
    bus = EventBus()
    bus.subscribe(runtime_seen.append, event_type=RuntimeEvent)

    await bus.emit(OtherEvent(value=1))
    assert runtime_seen == []

    event = RuntimeEvent(type="hit")
    await bus.emit(event)
    assert runtime_seen == [event]


@pytest.mark.asyncio
async def test_subscriber_returning_event_replaces_it_downstream() -> None:
    """The reducer pattern: a returned event is seen by later subscribers."""
    downstream: list[RuntimeEvent] = []
    bus = EventBus()

    def rewrite(event: RuntimeEvent) -> RuntimeEvent:
        return RuntimeEvent(type="rewritten", data=event.data)

    bus.subscribe(rewrite)
    bus.subscribe(downstream.append)

    final = await bus.emit(RuntimeEvent(type="original"))

    assert final.type == "rewritten"
    assert downstream[0].type == "rewritten"


@pytest.mark.asyncio
async def test_returning_none_observes_without_replacing() -> None:
    bus = EventBus()
    bus.subscribe(lambda event: None)
    event = RuntimeEvent(type="kept")

    assert (await bus.emit(event)) is event


@pytest.mark.asyncio
async def test_raising_subscriber_is_isolated_and_recorded() -> None:
    after: list[RuntimeEvent] = []
    bus = EventBus()

    def boom(event: RuntimeEvent) -> None:
        raise ValueError("kaboom")

    bus.subscribe(boom)
    bus.subscribe(after.append)

    await bus.emit(RuntimeEvent(type="x"))

    assert len(bus.errors) == 1
    assert "kaboom" in bus.errors[0]
    assert len(after) == 1  # later subscriber still ran


@pytest.mark.asyncio
async def test_raising_subscriber_logs_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR)
    bus = EventBus()

    def boom(event: RuntimeEvent) -> None:
        raise ValueError("kaboom")

    bus.subscribe(boom)

    await bus.emit(RuntimeEvent(type="x"))

    records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(records) == 1
    message = records[0].getMessage()
    assert "boom" in message
    assert "RuntimeEvent" in message
    assert "kaboom" in message
    assert records[0].exc_info is not None


@pytest.mark.asyncio
async def test_errors_keep_only_the_last_entries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.CRITICAL)  # silence the expected ERROR records
    bus = EventBus()

    def boom(event: RuntimeEvent) -> None:
        raise ValueError(f"boom-{event.data['n']}")

    bus.subscribe(boom)
    total = EventBus._MAX_ERRORS + 5
    for n in range(total):
        await bus.emit(RuntimeEvent(type="x", data={"n": n}))

    assert len(bus.errors) == EventBus._MAX_ERRORS
    assert "boom-0" not in bus.errors[0]
    assert f"boom-{total - 1}" in bus.errors[-1]


@pytest.mark.asyncio
async def test_unsubscribe_stops_delivery() -> None:
    seen: list[RuntimeEvent] = []
    bus = EventBus()
    unsubscribe = bus.subscribe(seen.append)

    await bus.emit(RuntimeEvent(type="one"))
    unsubscribe()
    await bus.emit(RuntimeEvent(type="two"))

    assert [e.type for e in seen] == ["one"]
    unsubscribe()  # idempotent — second call is a no-op


# --- approval fail-fast: one end-to-end deadline, no resolver-less waits -----


class _EchoInput(BaseModel):
    value: str


async def _echo_tool(input_data: BaseModel) -> ToolOutput:
    data = _EchoInput.model_validate(input_data.model_dump())
    return ToolOutput(content=data.value)


def _approval_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolDefinition(
                name="echo_write",
                description="Echo with side-effect metadata.",
                input_model=_EchoInput,
                handler=_echo_tool,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            ),
        ]
    )


def _require_approval(_request: ToolPolicyRequest) -> PolicyDecision:
    return PolicyDecision(
        allowed=True,
        reason="approval required",
        metadata={"approval_required": True},
    )


def _write_call(call_id: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name="echo_write", arguments='{"value": "x"}'),
    )


@pytest.mark.asyncio
async def test_approval_without_resolver_denies_immediately(tmp_path) -> None:
    session = RuntimeSession.create(
        tmp_path, tools=_approval_registry(), policy=_require_approval
    )
    started = time.monotonic()
    batch = await session.execute_tool_calls([_write_call("c1")])
    assert time.monotonic() - started < 0.1
    assert batch.results[0].status == ToolExecutionStatus.DENIED


@pytest.mark.asyncio
async def test_approval_raising_resolver_denies_immediately(tmp_path) -> None:
    session = RuntimeSession.create(
        tmp_path, tools=_approval_registry(), policy=_require_approval
    )

    def boom(event: ApprovalRequest) -> None:
        raise ValueError("resolver exploded")

    session.bus.subscribe(boom, event_type=ApprovalRequest)
    started = time.monotonic()
    batch = await session.execute_tool_calls([_write_call("c1")])
    assert time.monotonic() - started < 0.1
    assert batch.results[0].status == ToolExecutionStatus.DENIED


@pytest.mark.asyncio
async def test_approval_resolver_hanging_is_cut_by_the_deadline(tmp_path) -> None:
    # RuntimeConfig validates ``ge=1``; model_copy bypasses validation so the
    # test can use a sub-second deadline.
    config = RuntimeConfig(workspace=tmp_path).model_copy(
        update={"approval_timeout_seconds": 0.05}
    )
    session = RuntimeSession(config, _approval_registry(), policy=_require_approval)

    async def hang(event: ApprovalRequest) -> None:
        await asyncio.Event().wait()

    session.bus.subscribe(hang, event_type=ApprovalRequest)
    started = time.monotonic()
    batch = await session.execute_tool_calls([_write_call("c1")])
    elapsed = time.monotonic() - started
    assert batch.results[0].status == ToolExecutionStatus.DENIED
    assert "timed out" in batch.results[0].content
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_approval_passive_observer_error_does_not_block_resolver(
    tmp_path,
) -> None:
    session = RuntimeSession.create(
        tmp_path, tools=_approval_registry(), policy=_require_approval
    )
    seen: list[ApprovalRequest] = []

    def boom(event: object) -> None:
        raise ValueError("passive observer exploded")

    async def observe(event: ApprovalRequest) -> None:
        seen.append(event)

    async def resolve(event: ApprovalRequest) -> None:
        event.resolve("once")

    session.bus.subscribe(boom)  # generic observer: raises, must be isolated
    session.bus.subscribe(observe, event_type=ApprovalRequest)
    session.bus.subscribe(resolve, event_type=ApprovalRequest)

    batch = await session.execute_tool_calls([_write_call("c1")])

    assert len(seen) == 1  # the resolver still ran after the raising observer
    assert any("passive observer exploded" in e for e in session.bus.errors)
    assert batch.results[0].status != ToolExecutionStatus.DENIED
