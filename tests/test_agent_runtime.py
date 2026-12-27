import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.loop import AgentLoop, LoopConfig, LoopStatus
from sake.agent.runtime import (
    AfterToolCall,
    ApprovalRequest,
    BeforeToolCall,
    InMemoryStreamSink,
    InMemoryTape,
    RuntimeConfig,
    RuntimeSession,
    TapeEntryKind,
    ToolExecutionStatus,
)
from sake.agent.runtime.surface import is_tool_pairing_balanced
from sake.agent.runtime.types import ToolPolicyRequest
from sake.agent.tools import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolResult,
    ToolSideEffect,
)
from sake.agent.tools.policy import PolicyDecision
from sake.capability.tools import BashInput, create_core_registry
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)


class EchoInput(BaseModel):
    value: str


async def echo_tool(input_data: BaseModel) -> ToolOutput:
    data = EchoInput.model_validate(input_data.model_dump())
    return ToolOutput(content=data.value)


async def terminate_tool(input_data: BaseModel) -> ToolOutput:
    data = EchoInput.model_validate(input_data.model_dump())
    return ToolOutput(content=data.value, terminate=True)


def test_tape_append_assigns_monotonic_ids() -> None:
    tape = InMemoryTape()

    first = tape.append_user("hello")
    second = tape.append_event("custom", {})

    assert first.id == 1
    assert second.id == 2


def test_tape_fork_is_independent_copy() -> None:
    tape = InMemoryTape()
    tape.append_user("a")
    cut = tape.append_user("b").id
    tape.append_user("c")

    fork = tape.fork(cut)
    fork.append_user("branch")

    # fork holds entries up to the cutoff, then its own appends
    assert [e.payload["content"] for e in fork.entries] == ["a", "b", "branch"]
    # mutating the fork does not touch the parent
    assert [e.payload["content"] for e in tape.entries] == ["a", "b", "c"]
    # ids stay monotonic in the fork after the copied prefix
    assert fork.entries[-1].id == cut + 1


def test_tape_replays_selected_branch_and_labels() -> None:
    tape = InMemoryTape()
    tape.append_user("root")
    left = tape.append_user("left")
    tape.append_label("left-tip", left.id)

    tape.append_branch_summary(1, label="right")
    tape.append_user("right")

    assert [message.content for message in tape.provider_messages()] == [
        "root",
        "right",
    ]
    assert tape.resolve_label("left-tip") == left.id

    tape.rewind(left.id, label="left-tip")

    assert [message.content for message in tape.provider_messages()] == [
        "root",
        "left",
    ]
    assert tape.entries[-1].kind == "leaf"


def test_tape_compaction_replay_preserves_recent_raw_entries() -> None:
    tape = InMemoryTape()
    for i in range(5):
        tape.append_user(f"turn {i}")

    tape.append_compaction(
        keep_from_id=4,
        summary="[Summary]\nturn 0 through 2",
        compacted=3,
    )
    tape.append_user("after")

    assert [message.content for message in tape.provider_messages()] == [
        "[Summary]\nturn 0 through 2",
        "turn 3",
        "turn 4",
        "after",
    ]


@pytest.mark.asyncio
async def test_context_builder_omits_events_and_includes_tool_specs(tmp_path) -> None:
    session = RuntimeSession.create(
        tmp_path,
        system_prompt="system",
        tools=create_core_registry().allowed({"read"}),
    )
    session.context_builder.memory_attachment_resolver = lambda entries: {
        e.id: "remember this" for e in entries if e.kind == TapeEntryKind.USER
    }
    session.tape.append_user("goal")
    await session.append_event("hidden", {"content": "not for model"})

    context = await session.build_context()

    assert context.messages[0].role == Role.SYSTEM
    assert "remember this" not in (context.messages[0].content or "")
    assert "remember this" in (context.messages[1].content or "")
    assert "goal" in (context.messages[1].content or "")
    assert context.tool_specs[0]["function"]["name"] == "read"


def test_tape_preserves_tool_call_and_result_pairing() -> None:
    tape = InMemoryTape()
    tool_call = _tool_call("call_1", "read", '{"path": "x"}')
    tape.append_assistant_response(_response("need file", tool_calls=[tool_call]))
    tape.append_tool_result(
        _tool_result("call_1", "read", "file contents"),
    )

    messages = tape.provider_messages()

    assert messages[0].tool_calls == [tool_call]
    assert messages[1].role == Role.TOOL
    assert messages[1].tool_call_id == "call_1"
    assert messages[1].content == "file contents"


@pytest.mark.asyncio
async def test_executor_validates_json_and_pydantic_arguments(tmp_path) -> None:
    session = RuntimeSession.create(tmp_path, tools=create_core_registry())

    invalid_json = await session.execute_tool_calls(
        [_tool_call("bad_json", "read", "{")],
    )
    invalid_model = await session.execute_tool_calls(
        [_tool_call("bad_model", "read", "{}")],
    )

    assert invalid_json.results[0].status == ToolExecutionStatus.INVALID_ARGUMENTS
    assert invalid_model.results[0].status == ToolExecutionStatus.INVALID_ARGUMENTS
    assert session.tape.provider_messages()[-1].tool_call_id == "bad_model"


@pytest.mark.asyncio
async def test_executor_unknown_tool_returns_fatal_result(tmp_path) -> None:
    session = RuntimeSession.create(tmp_path, tools=create_core_registry())

    batch = await session.execute_tool_calls([_tool_call("call_1", "missing", "{}")])

    assert batch.fatal is True
    assert batch.results[0].status == ToolExecutionStatus.UNKNOWN_TOOL


@pytest.mark.asyncio
async def test_executor_policy_denial_appends_tool_message(tmp_path) -> None:
    requests: list[ToolPolicyRequest] = []

    def deny(request: ToolPolicyRequest) -> PolicyDecision:
        requests.append(request)
        return PolicyDecision(allowed=False, reason="planning is read-only")

    session = RuntimeSession.create(
        tmp_path,
        tools=create_core_registry(),
        policy=deny,
    )

    batch = await session.execute_tool_calls(
        [_tool_call("call_1", "write", '{"path": "x.txt", "content": "x"}')],
    )

    assert batch.results[0].status == ToolExecutionStatus.DENIED
    assert "planning is read-only" in batch.results[0].content
    assert requests[0].tool_name == "write"
    assert session.tape.provider_messages()[-1].tool_call_id == "call_1"


@pytest.mark.asyncio
async def test_executor_approval_request_allows_side_effect(tmp_path) -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo_write",
                description="Echo with side-effect metadata.",
                input_model=EchoInput,
                handler=echo_tool,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            ),
        ],
    )

    def require_approval(_request: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(
            allowed=True,
            reason="approval required",
            metadata={"approval_required": True},
        )

    approvals: list[ApprovalRequest] = []

    async def approve(event: ApprovalRequest) -> None:
        approvals.append(event)
        event.resolve("once")

    session = RuntimeSession.create(tmp_path, tools=registry, policy=require_approval)
    session.bus.subscribe(approve, event_type=ApprovalRequest)

    batch = await session.execute_tool_calls(
        [_tool_call("call_1", "echo_write", '{"value": "ok"}')],
    )

    assert batch.results[0].status == ToolExecutionStatus.OK
    assert batch.results[0].content == "ok"
    assert approvals[0].tool_call_id == "call_1"
    assert approvals[0].tool_name == "echo_write"


@pytest.mark.asyncio
async def test_executor_approval_request_denies_and_times_out(tmp_path) -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo_write",
                description="Echo with side-effect metadata.",
                input_model=EchoInput,
                handler=echo_tool,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            ),
        ],
    )

    def require_approval(_request: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(
            allowed=True,
            reason="approval required",
            metadata={"approval_required": True},
        )

    deny_session = RuntimeSession.create(
        tmp_path,
        tools=registry,
        policy=require_approval,
    )
    deny_session.bus.subscribe(
        lambda event: event.resolve("deny"),
        event_type=ApprovalRequest,
    )
    denied = await deny_session.execute_tool_calls(
        [_tool_call("call_1", "echo_write", '{"value": "x"}')],
    )
    assert denied.results[0].status == ToolExecutionStatus.DENIED

    timeout_session = RuntimeSession.create(
        tmp_path,
        tools=registry,
        policy=require_approval,
    )

    def do_not_resolve(event: ApprovalRequest) -> ApprovalRequest:
        event.timeout_seconds = 0.01
        return event

    timeout_session.bus.subscribe(do_not_resolve, event_type=ApprovalRequest)
    timed_out = await timeout_session.execute_tool_calls(
        [_tool_call("call_2", "echo_write", '{"value": "x"}')],
    )
    assert timed_out.results[0].status == ToolExecutionStatus.DENIED
    assert "timed out" in timed_out.results[0].content


@pytest.mark.asyncio
async def test_executor_approval_request_carries_configured_timeout(
    tmp_path,
) -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo_write",
                description="Echo with side-effect metadata.",
                input_model=EchoInput,
                handler=echo_tool,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            ),
        ],
    )

    def require_approval(_request: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(
            allowed=True,
            reason="approval required",
            metadata={"approval_required": True},
        )

    approvals: list[ApprovalRequest] = []

    async def approve(event: ApprovalRequest) -> None:
        approvals.append(event)
        event.resolve("once")

    config = RuntimeConfig(
        workspace=tmp_path,
        approval_timeout_seconds=7.0,
    )
    session = RuntimeSession(config, registry, policy=require_approval)
    session.bus.subscribe(approve, event_type=ApprovalRequest)

    await session.execute_tool_calls(
        [_tool_call("call_1", "echo_write", '{"value": "ok"}')],
    )

    assert approvals[0].timeout_seconds == 7.0


@pytest.mark.asyncio
async def test_before_and_after_tool_call_reducers_can_rewrite(tmp_path) -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo",
                description="Echo a string.",
                input_model=EchoInput,
                handler=echo_tool,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    def before(event: BeforeToolCall) -> BeforeToolCall:
        event.arguments = EchoInput(value="rewritten input")
        return event

    def after(event: AfterToolCall) -> AfterToolCall:
        event.result = event.result.model_copy(update={"content": "rewritten result"})
        return event

    session.bus.subscribe(before, event_type=BeforeToolCall)
    session.bus.subscribe(after, event_type=AfterToolCall)

    batch = await session.execute_tool_calls(
        [_tool_call("call_1", "echo", '{"value": "original"}')],
    )

    assert batch.results[0].content == "rewritten result"
    assert session.tape.provider_messages()[-1].content == "rewritten result"


@pytest.mark.asyncio
async def test_executor_rejects_path_escape_before_policy(tmp_path) -> None:
    requests: list[ToolPolicyRequest] = []

    def record(request: ToolPolicyRequest) -> PolicyDecision:
        requests.append(request)
        return PolicyDecision(allowed=True, reason="ok")

    workspace = tmp_path / "ws"
    workspace.mkdir()
    session = RuntimeSession.create(
        workspace,
        tools=create_core_registry(workspace),
        policy=record,
    )
    outside = tmp_path / "outside.txt"

    batch = await session.execute_tool_calls(
        [
            _tool_call(
                "call_1", "write", json.dumps({"path": str(outside), "content": "x"})
            )
        ],
    )

    result = batch.results[0]
    assert result.status == ToolExecutionStatus.DENIED
    assert "path_escapes_workspace" in result.content
    assert not outside.exists()  # handler never ran
    assert requests == []  # policy never consulted on an invalid request


@pytest.mark.asyncio
async def test_executor_allows_path_within_workspace(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    session = RuntimeSession.create(workspace, tools=create_core_registry(workspace))
    inside = workspace / "note.txt"

    batch = await session.execute_tool_calls(
        [
            _tool_call(
                "call_1", "write", json.dumps({"path": str(inside), "content": "hi"})
            )
        ],
    )

    assert batch.results[0].status == ToolExecutionStatus.OK
    assert inside.read_text(encoding="utf-8") == "hi"


@pytest.mark.asyncio
async def test_executor_rejects_bash_cwd_escape(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    session = RuntimeSession.create(workspace, tools=create_core_registry(workspace))

    batch = await session.execute_tool_calls(
        [
            _tool_call(
                "call_1", "bash", json.dumps({"cmd": "echo hi", "cwd": str(tmp_path)})
            )
        ],
    )

    assert batch.results[0].status == ToolExecutionStatus.DENIED
    assert "path_escapes_workspace" in batch.results[0].content


@pytest.mark.asyncio
async def test_executor_preserves_result_order(tmp_path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")
    session = RuntimeSession.create(tmp_path, tools=create_core_registry())

    batch = await session.execute_tool_calls(
        [
            _tool_call("call_1", "read", f'{{"path": "{first}"}}'),
            _tool_call("call_2", "read", f'{{"path": "{second}"}}'),
        ],
    )

    assert [result.tool_call_id for result in batch.results] == ["call_1", "call_2"]
    assert [result.content for result in batch.results] == ["first", "second"]


@pytest.mark.asyncio
async def test_executor_caps_output(tmp_path) -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo",
                description="Echo a string.",
                input_model=EchoInput,
                handler=echo_tool,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
                max_output_bytes=3,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    batch = await session.execute_tool_calls(
        [_tool_call("call_1", "echo", '{"value": "abcdef"}')],
    )

    result = batch.results[0]
    assert result.content.startswith("a")
    assert result.content.rstrip().endswith("ef")
    assert result.metadata["truncated"] is True
    assert result.metadata["max_bytes"] == 3
    assert result.metadata["full_bytes"] == 6
    # Full output stashed to a sidecar the model can read back.
    artifact = Path(result.metadata["artifact_path"])
    assert artifact.read_text(encoding="utf-8") == "abcdef"
    assert str(artifact) in result.content


@pytest.mark.asyncio
async def test_executor_propagates_terminate_to_result_and_tape(tmp_path) -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="finish",
                description="Finish the run.",
                input_model=EchoInput,
                handler=terminate_tool,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    batch = await session.execute_tool_calls(
        [_tool_call("call_1", "finish", '{"value": "done"}')],
    )

    assert batch.terminate is True
    assert batch.results[0].terminate is True
    tool_entry = session.tape.entries[-1]
    assert tool_entry.payload["terminate"] is True


@pytest.mark.asyncio
async def test_session_emit_stream_event_fans_out_to_sinks(tmp_path) -> None:
    sink = InMemoryStreamSink()
    session = RuntimeSession.create(tmp_path, stream_sinks=[sink])

    async for event in _stream_events(_response("done")):
        await session.emit_stream_event(event)

    assert [event.type for event in sink.events] == ["text", "done"]


@pytest.mark.asyncio
async def test_executor_timeout_records_timeout_status(tmp_path) -> None:
    class SleepInput(BaseModel):
        pass

    async def slow_handler(input_data: BaseModel) -> ToolOutput:
        await asyncio.sleep(10)
        return ToolOutput(content="never")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="slow",
                description="Sleeps forever.",
                input_model=SleepInput,
                handler=slow_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
                timeout_seconds=1,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    batch = await session.execute_tool_calls([_tool_call("call_1", "slow", "{}")])

    assert batch.results[0].status == ToolExecutionStatus.TIMEOUT


@pytest.mark.asyncio
async def test_executor_runs_allowed_tools_concurrently(tmp_path) -> None:
    sleep_s = 0.05
    n = 5

    class SleepInput(BaseModel):
        pass

    async def sleeping_handler(input_data: BaseModel) -> ToolOutput:
        await asyncio.sleep(sleep_s)
        return ToolOutput(content="done")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="nap",
                description="Sleeps briefly.",
                input_model=SleepInput,
                handler=sleeping_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)
    calls = [_tool_call(f"call_{i}", "nap", "{}") for i in range(n)]

    start = time.monotonic()
    batch = await session.execute_tool_calls(calls)
    elapsed = time.monotonic() - start

    assert elapsed < sleep_s * n * 0.8
    assert [r.tool_call_id for r in batch.results] == [f"call_{i}" for i in range(n)]
    assert all(r.status == ToolExecutionStatus.OK for r in batch.results)


@pytest.mark.asyncio
async def test_executor_serializes_write_tools_in_submission_order(tmp_path) -> None:
    events: list[str] = []

    async def write_handler(input_data: BaseModel) -> ToolOutput:
        data = EchoInput.model_validate(input_data.model_dump())
        events.append(f"start:{data.value}")
        await asyncio.sleep(0.01)
        events.append(f"end:{data.value}")
        return ToolOutput(content=data.value)

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="write_echo",
                description="Echo with write side effects.",
                input_model=EchoInput,
                handler=write_handler,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    batch = await session.execute_tool_calls(
        [
            _tool_call("call_1", "write_echo", '{"value": "one"}'),
            _tool_call("call_2", "write_echo", '{"value": "two"}'),
        ],
    )

    assert events == ["start:one", "end:one", "start:two", "end:two"]
    assert [result.tool_call_id for result in batch.results] == ["call_1", "call_2"]


@pytest.mark.asyncio
async def test_executor_mixed_read_write_batch_preserves_result_order(
    tmp_path,
) -> None:
    async def read_handler(input_data: BaseModel) -> ToolOutput:
        data = EchoInput.model_validate(input_data.model_dump())
        return ToolOutput(content=f"read:{data.value}")

    async def write_handler(input_data: BaseModel) -> ToolOutput:
        data = EchoInput.model_validate(input_data.model_dump())
        return ToolOutput(content=f"write:{data.value}")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="read_echo",
                description="Echo with read side effects.",
                input_model=EchoInput,
                handler=read_handler,
                side_effect=ToolSideEffect.READ,
                permission=ToolPermission.READ_WORKSPACE,
            ),
            ToolDefinition(
                name="write_echo",
                description="Echo with write side effects.",
                input_model=EchoInput,
                handler=write_handler,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    batch = await session.execute_tool_calls(
        [
            _tool_call("call_1", "write_echo", '{"value": "one"}'),
            _tool_call("call_2", "read_echo", '{"value": "two"}'),
            _tool_call("call_3", "write_echo", '{"value": "three"}'),
        ],
    )

    assert [result.tool_call_id for result in batch.results] == [
        "call_1",
        "call_2",
        "call_3",
    ]
    assert [result.content for result in batch.results] == [
        "write:one",
        "read:two",
        "write:three",
    ]


@pytest.mark.asyncio
async def test_mixed_batch_write_then_read_runs_in_requested_order(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    session = RuntimeSession.create(workspace, tools=create_core_registry(workspace))
    target = workspace / "note.txt"

    batch = await session.execute_tool_calls(
        [
            _tool_call(
                "call_1",
                "write",
                json.dumps({"path": str(target), "content": "written"}),
            ),
            _tool_call("call_2", "read", json.dumps({"path": str(target)})),
        ],
    )

    assert [result.tool_call_id for result in batch.results] == ["call_1", "call_2"]
    assert [result.status for result in batch.results] == [
        ToolExecutionStatus.OK,
        ToolExecutionStatus.OK,
    ]
    # The read ran after the write, so it observes the fresh content.
    assert batch.results[1].content == "written"


@pytest.mark.asyncio
async def test_executor_guard_respects_requested_timeout_beyond_definition(
    tmp_path,
) -> None:
    async def sleep_handler(input_data: BaseModel) -> ToolOutput:
        await asyncio.sleep(0.2)
        return ToolOutput(content="finished")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="bash",
                description="Sleeps past the definition timeout.",
                input_model=BashInput,
                handler=sleep_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
                timeout_seconds=0.05,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    batch = await session.execute_tool_calls(
        [
            _tool_call(
                "call_1",
                "bash",
                '{"cmd": "ignored", "timeout_seconds": 5}',
            )
        ],
    )

    # The outer guard must defer to the model's longer requested timeout.
    assert batch.results[0].status == ToolExecutionStatus.OK
    assert batch.results[0].content == "finished"


@pytest.mark.asyncio
async def test_cancelled_batch_tapes_result_for_every_tool_call(tmp_path) -> None:
    started = asyncio.Event()

    async def blocking_handler(input_data: BaseModel) -> ToolOutput:
        started.set()
        await asyncio.Event().wait()
        return ToolOutput(content="never")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="block",
                description="Blocks forever.",
                input_model=EchoInput,
                handler=blocking_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=registry)
    calls = [
        _tool_call("call_1", "block", '{"value": "a"}'),
        _tool_call("call_2", "block", '{"value": "b"}'),
    ]
    await session.append_assistant_response(_response("running", tool_calls=calls))

    outer = asyncio.create_task(session.execute_tool_calls(calls))
    await asyncio.wait_for(started.wait(), 2)
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer

    messages = (await session.build_context()).messages
    tool_messages = [message for message in messages if message.role == Role.TOOL]
    assert sorted(message.tool_call_id or "" for message in tool_messages) == [
        "call_1",
        "call_2",
    ]
    assert all("cancelled" in (message.content or "") for message in tool_messages)


class _GatedFlushTape(InMemoryTape):
    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.flush_error: BaseException | None = None

    async def flush(self) -> None:
        self.entered.set()
        await self.release.wait()
        if self.flush_error is not None:
            raise self.flush_error


def _side_effect_registry(counter: list[str]) -> ToolRegistry:
    async def handler(input_data: BaseModel) -> ToolOutput:
        data = EchoInput.model_validate(input_data.model_dump())
        counter.append(data.value)
        return ToolOutput(content=data.value)

    return ToolRegistry(
        [
            ToolDefinition(
                name="reader",
                description="Read.",
                input_model=EchoInput,
                handler=handler,
                side_effect=ToolSideEffect.READ,
                permission=ToolPermission.READ_WORKSPACE,
            ),
            ToolDefinition(
                name="writer",
                description="Write.",
                input_model=EchoInput,
                handler=handler,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            ),
        ],
    )


@pytest.mark.asyncio
async def test_flush_error_before_side_effect_batch_tapes_interrupted_results(
    tmp_path,
) -> None:
    executed: list[str] = []
    tape = _GatedFlushTape()
    tape.flush_error = OSError("disk full")
    session = RuntimeSession(
        RuntimeConfig(workspace=tmp_path),
        _side_effect_registry(executed),
        tape=tape,
    )
    calls = [
        _tool_call("call_1", "reader", '{"value": "a"}'),
        _tool_call("call_2", "writer", '{"value": "b"}'),
    ]
    await session.append_assistant_response(_response("go", tool_calls=calls))
    task = asyncio.create_task(session.execute_tool_calls(calls))
    await asyncio.wait_for(tape.entered.wait(), 2)

    tape.release.set()
    with pytest.raises(OSError, match="disk full"):
        await task

    assert executed == []
    results = [e for e in tape.entries if e.kind == TapeEntryKind.TOOL_RESULT]
    assert [e.payload["tool_call_id"] for e in results] == ["call_1", "call_2"]
    assert all(
        json.loads(e.payload["content"])["error"] == "cancelled" for e in results
    )
    assert is_tool_pairing_balanced(tape.entries)


@pytest.mark.asyncio
async def test_cancelled_flush_before_side_effect_batch_tapes_interrupted_results(
    tmp_path,
) -> None:
    executed: list[str] = []
    tape = _GatedFlushTape()
    session = RuntimeSession(
        RuntimeConfig(workspace=tmp_path),
        _side_effect_registry(executed),
        tape=tape,
    )
    calls = [
        _tool_call("call_1", "reader", '{"value": "a"}'),
        _tool_call("call_2", "writer", '{"value": "b"}'),
    ]
    await session.append_assistant_response(_response("go", tool_calls=calls))
    task = asyncio.create_task(session.execute_tool_calls(calls))
    await asyncio.wait_for(tape.entered.wait(), 2)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert executed == []
    results = [e for e in tape.entries if e.kind == TapeEntryKind.TOOL_RESULT]
    assert [e.payload["tool_call_id"] for e in results] == ["call_1", "call_2"]
    assert all(
        json.loads(e.payload["content"])["error"] == "cancelled" for e in results
    )
    assert is_tool_pairing_balanced(tape.entries)


@pytest.mark.asyncio
async def test_hook_rewrite_validation_error_becomes_invalid_arguments_result(
    tmp_path,
) -> None:
    executed: list[str] = []

    async def handler(input_data: BaseModel) -> ToolOutput:
        data = EchoInput.model_validate(input_data.model_dump())
        executed.append(data.value)
        return ToolOutput(content=data.value)

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo",
                description="Echo.",
                input_model=EchoInput,
                handler=handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            )
        ]
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    def rewrite(event: BeforeToolCall) -> BeforeToolCall:
        if event.tool_call_id == "c1":
            return BeforeToolCall(
                tool_call_id=event.tool_call_id,
                tool_name=event.tool_name,
                arguments={"wrong": True},
            )
        return event

    session.bus.subscribe(rewrite, event_type=BeforeToolCall)
    batch = await session.execute_tool_calls(
        [
            _tool_call("c1", "echo", '{"value": "bad"}'),
            _tool_call("c2", "echo", '{"value": "good"}'),
        ]
    )

    first, second = batch.results
    assert first.status == ToolExecutionStatus.INVALID_ARGUMENTS
    error = json.loads(first.content)
    assert error["error"] == "validation_error"
    assert error["source"] == "hook_rewrite"
    assert first.metadata["source"] == "hook_rewrite"
    assert second.status == ToolExecutionStatus.OK
    assert second.content == "good"
    assert executed == ["good"]


@pytest.mark.asyncio
async def test_context_builder_preserves_tool_call_ids(tmp_path) -> None:
    session = RuntimeSession.create(tmp_path, tools=create_core_registry())
    tool_call = _tool_call("tc_abc", "read", '{"path": "x"}')
    await session.append_assistant_response(
        _response("here", tool_calls=[tool_call]),
    )
    session.tape.append_tool_result(_tool_result("tc_abc", "read", "content"))

    context = await session.build_context()
    messages = context.messages

    assistant_msg = next(m for m in messages if m.role == Role.ASSISTANT)
    tool_msg = next(m for m in messages if m.role == Role.TOOL)
    assert assistant_msg.tool_calls == [tool_call]
    assert tool_msg.tool_call_id == "tc_abc"


def test_tape_round_trips_anthropic_reasoning_signature() -> None:
    tape = InMemoryTape()
    response = CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT,
                    content="Need data.",
                    reasoning_content="Use read.",
                    reasoning_signature="sig_tape",
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="tc_abc",
                            type="function",
                            function=Function(
                                name="read",
                                arguments=json.dumps({"path": "README.md"}),
                            ),
                        )
                    ],
                ),
            )
        ]
    )

    tape.append_assistant_response(response)
    reloaded = InMemoryTape(tape.entries)

    [message] = reloaded.provider_messages()
    assert message.reasoning_content == "Use read."
    assert message.reasoning_signature == "sig_tape"
    assert message.tool_calls is not None
    assert message.tool_calls[0].id == "tc_abc"


@pytest.mark.asyncio
async def test_memory_context_provider_is_optional_and_read_only(tmp_path) -> None:
    session_no_mem = RuntimeSession.create(
        tmp_path,
        system_prompt="base",
    )
    session_no_mem.tape.append_user("hi")
    context_no_mem = await session_no_mem.build_context()
    assert context_no_mem.messages[0].content == "base"
    assert context_no_mem.messages[1].content == "hi"

    snippets = ["fact one", "fact two"]
    session_mem = RuntimeSession.create(
        tmp_path,
        system_prompt="base",
    )
    session_mem.context_builder.memory_attachment_resolver = lambda entries: {
        e.id: "\n".join(snippets) for e in entries if e.kind == TapeEntryKind.USER
    }
    session_mem.tape.append_user("hi")
    context_mem = await session_mem.build_context()
    assert context_mem.messages[0].content == "base"
    user_content = context_mem.messages[1].content or ""
    assert "fact one" in user_content
    assert "fact two" in user_content
    assert snippets == ["fact one", "fact two"]


@pytest.mark.asyncio
async def test_loop_real_runtime_fake_provider_two_step_tool_call(tmp_path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("from runtime", encoding="utf-8")
    provider = FakeProvider(
        [
            _response(
                "reading",
                tool_calls=[_tool_call("call_1", "read", f'{{"path": "{target}"}}')],
            ),
            _response("final"),
        ],
    )
    session = RuntimeSession.create(tmp_path, tools=create_core_registry())
    session.tape.append_user("read the file")

    result = await AgentLoop(provider, session, LoopConfig(stream=False)).run()

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "readingfinal"
    assert any(
        message.role == Role.TOOL and message.content == "from runtime"
        for message in provider.calls[1]["messages"]
    )


class FakeProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        from sake.provider.types.provider_config import ProviderConfig

        self.responses = responses
        self.calls: list[dict[str, Any]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        return self.responses.pop(0)

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        yield StreamEvent(type="done", response=self.responses.pop(0))

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


async def _stream_events(response: CompletionResponse) -> AsyncIterator[StreamEvent]:
    yield StreamEvent(type="text", delta="done")
    yield StreamEvent(type="done", response=response)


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
    call_id: str,
    name: str,
    arguments: str,
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def _tool_result(call_id: str, name: str, content: str) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        tool_name=name,
        status="ok",
        content=content,
    )


@pytest.mark.asyncio
async def test_flush_failure_records_interrupted_for_reused_call_id(tmp_path) -> None:
    executed: list[str] = []
    tape = _GatedFlushTape()
    tape.flush_error = OSError("disk full")
    session = RuntimeSession(
        RuntimeConfig(workspace=tmp_path),
        _side_effect_registry(executed),
        tape=tape,
    )
    first = [_tool_call("call_read_0", "reader", '{"value": "first"}')]
    await session.append_assistant_response(_response("first", tool_calls=first))
    await session.execute_tool_calls(first)
    second = [_tool_call("call_read_0", "writer", '{"value": "second"}')]
    await session.append_assistant_response(_response("second", tool_calls=second))

    task = asyncio.create_task(session.execute_tool_calls(second))
    await asyncio.wait_for(tape.entered.wait(), 2)
    tape.release.set()
    with pytest.raises(OSError, match="disk full"):
        await task

    assert executed == ["first"]
    results = [e for e in tape.entries if e.kind == TapeEntryKind.TOOL_RESULT]
    assert [e.payload["tool_call_id"] for e in results] == [
        "call_read_0",
        "call_read_0",
    ]
    assert json.loads(results[-1].payload["content"])["error"] == "cancelled"
    assert is_tool_pairing_balanced(tape.entries)


@pytest.mark.asyncio
async def test_cancelled_flush_records_interrupted_for_reused_call_id(tmp_path) -> None:
    executed: list[str] = []
    tape = _GatedFlushTape()
    session = RuntimeSession(
        RuntimeConfig(workspace=tmp_path),
        _side_effect_registry(executed),
        tape=tape,
    )
    first = [_tool_call("call_read_0", "reader", '{"value": "first"}')]
    await session.append_assistant_response(_response("first", tool_calls=first))
    await session.execute_tool_calls(first)
    second = [_tool_call("call_read_0", "writer", '{"value": "second"}')]
    await session.append_assistant_response(_response("second", tool_calls=second))

    task = asyncio.create_task(session.execute_tool_calls(second))
    await asyncio.wait_for(tape.entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert executed == ["first"]
    results = [e for e in tape.entries if e.kind == TapeEntryKind.TOOL_RESULT]
    assert [e.payload["tool_call_id"] for e in results] == [
        "call_read_0",
        "call_read_0",
    ]
    assert json.loads(results[-1].payload["content"])["error"] == "cancelled"
    assert is_tool_pairing_balanced(tape.entries)


@pytest.mark.asyncio
async def test_hook_rewrite_validation_sanitizes_secret_top_and_nested(
    tmp_path,
) -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo",
                description="Echo.",
                input_model=EchoInput,
                handler=echo_tool,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            )
        ]
    )
    session = RuntimeSession.create(tmp_path, tools=registry)

    def rewrite(event: BeforeToolCall) -> BeforeToolCall:
        return BeforeToolCall(
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
            arguments={"wrong": "DEMO_SECRET_TOKEN"},
        )

    session.bus.subscribe(rewrite, event_type=BeforeToolCall)
    batch = await session.execute_tool_calls(
        [_tool_call("c1", "echo", '{"value": "good"}')]
    )
    top = batch.results[0]
    assert top.status == ToolExecutionStatus.INVALID_ARGUMENTS
    assert "DEMO_SECRET_TOKEN" not in top.content
    assert "DEMO_SECRET_TOKEN" not in json.dumps(top.metadata)
    payload = json.loads(top.content)
    assert payload["error"] == "validation_error"
    assert payload["source"] == "hook_rewrite"

    nested = await session.executor.dispatch_nested(
        "echo", {"value": "good"}, parent_call_id="p1", seq=1
    )
    assert nested.status == ToolExecutionStatus.INVALID_ARGUMENTS
    assert "DEMO_SECRET_TOKEN" not in nested.content
    assert "DEMO_SECRET_TOKEN" not in json.dumps(nested.metadata)
    nested_payload = json.loads(nested.content)
    assert nested_payload["error"] == "validation_error"
    assert nested_payload["source"] == "hook_rewrite"
