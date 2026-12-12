import asyncio
import inspect
import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from sake.agent.loop import AgentLoop, LoopConfig, LoopStatus, run_agent_loop
from sake.agent.runtime import (
    InMemoryTape,
    RuntimeConfig,
    RuntimeSession,
    TapeEntryKind,
)
from sake.agent.runtime.compaction.llm import render_transcript
from sake.agent.tools import (
    ToolContext,
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolSideEffect,
)
from sake.agent.tools.types import ToolHandler
from sake.capability.tools import create_core_registry
from sake.provider.exceptions import BadRequestError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    Role,
)
from tests.test_agent_loop import FakeProvider


def call(name: str, index: int = 1, **arguments: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=f"call_{index}",
        type="function",
        function=Function(name=name, arguments=json.dumps(arguments)),
    )


def response(text: str, *calls: ChatCompletionMessageToolCall) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS if calls else FinishReason.STOP,
                message=Message(
                    role=Role.ASSISTANT, content=text, tool_calls=list(calls)
                ),
            )
        ]
    )


class ProbeInput(BaseModel):
    pass


def probe_registry(handler: ToolHandler) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="probe",
            description="Read a probe",
            input_model=ProbeInput,
            handler=handler,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
        )
    )
    return registry


@pytest.mark.parametrize("entrypoint", [AgentLoop, run_agent_loop])
def test_retired_callback_is_not_a_keyword(entrypoint: object) -> None:
    assert callable(entrypoint)
    signature = inspect.signature(entrypoint)
    assert "should_stop_after_turn" not in signature.parameters
    with pytest.raises(TypeError, match="should_stop_after_turn"):
        signature.bind_partial(should_stop_after_turn=lambda: True)


@pytest.mark.asyncio
async def test_pre_stop_nudge_continues_until_tool_terminate(tmp_path: Path) -> None:
    nudges = []

    async def pre_stop() -> str:
        nudges.append("check the probe")
        return nudges[-1]

    async def stop(data: BaseModel) -> ToolOutput:
        return ToolOutput(content="complete", terminate=True)

    session = RuntimeSession.create(tmp_path, tools=probe_registry(stop))
    provider = FakeProvider([response("ready"), response("checking", call("probe"))])
    result = await AgentLoop(
        provider,
        session,
        LoopConfig(stream=False),
        pre_stop=pre_stop,
    ).run()

    assert (result.status, result.stop_reason) == (
        LoopStatus.COMPLETED,
        "tool_terminate",
    )
    assert len(provider.calls) == 2
    assert nudges == ["check the probe"]
    assert [(m.role, m.content) for m in session.tape.provider_messages()] == [
        (Role.ASSISTANT, "ready"),
        (Role.USER, "check the probe"),
        (Role.ASSISTANT, "checking"),
        (Role.TOOL, "complete"),
    ]


@pytest.mark.parametrize(
    ("reason", "status", "turns"),
    [
        ("fatal_tool_result", LoopStatus.TOOL_ERROR, 1),
        ("provider_error", LoopStatus.PROVIDER_ERROR, 1),
        ("loop_gate", LoopStatus.TOOL_ERROR, 3),
    ],
)
@pytest.mark.asyncio
async def test_failing_turns_close_exactly_once_on_tape(
    tmp_path: Path,
    reason: str,
    status: LoopStatus,
    turns: int,
) -> None:
    session = RuntimeSession.create(tmp_path, tools=create_core_registry(tmp_path))
    if reason == "provider_error":
        provider = FakeProvider(
            error=BadRequestError("invalid request", status_code=400)
        )
    else:
        tool = "unknown" if reason == "fatal_tool_result" else "read"
        provider = FakeProvider(
            [response("trying", call(tool, i)) for i in range(turns)]
        )

    result = await AgentLoop(provider, session, LoopConfig(stream=False)).run()

    assert (result.status, result.stop_reason) == (status, reason)
    assert len(provider.calls) == turns
    assert [
        (e.payload["type"], e.payload["data"]["turn"])
        for e in session.tape.entries
        if e.kind == TapeEntryKind.EVENT
        and e.payload["type"] in {"loop.turn.start", "loop.turn.finish"}
    ] == [
        (event, i)
        for i in range(1, turns + 1)
        for event in ("loop.turn.start", "loop.turn.finish")
    ]


@pytest.mark.parametrize(
    ("command", "code", "truncated"),
    [
        ("printf short; exit 37", 37, False),
        ("printf 'short%01000000dEND' 0; exit 73", 73, True),
        ("printf short", 0, False),
    ],
)
@pytest.mark.asyncio
async def test_bash_reports_actual_exit_in_result_content(
    tmp_path: Path,
    command: str,
    code: int,
    truncated: bool,
) -> None:
    session = RuntimeSession.create(tmp_path, tools=create_core_registry(tmp_path))
    batch = await session.execute_tool_calls([call("bash", cmd=command)])
    (result,) = batch.results
    assert result.metadata["exit_code"] == code
    assert result.metadata.get("truncated", False) is truncated
    if code:
        assert result.status == "error"
        assert f"exit code {code}" in result.content
        assert "short" in result.content
        if truncated:
            assert "END" in result.content
    else:
        assert (result.status, result.content) == ("ok", "short")


@pytest.mark.parametrize(
    ("content", "names"),
    [
        ("opening file", ["read"]),
        ("", ["locate"]),
        (None, ["inspect"]),
        ("two actions", ["read", "list_files"]),
    ],
)
def test_transcript_preserves_assistant_actions(
    content: str | None, names: list[str]
) -> None:
    tape = InMemoryTape()
    calls = [call(name, i, path=f"target-{i}.txt") for i, name in enumerate(names)]
    tape.append(
        TapeEntryKind.ASSISTANT,
        {
            "message": Message(
                role=Role.ASSISTANT,
                content=content,
                tool_calls=calls,
            ).model_dump(mode="json")
        },
    )
    transcript = render_transcript(tape.entries)
    if content:
        assert content in transcript
    for i, name in enumerate(names):
        assert any(
            name in line and f"target-{i}.txt" in line
            for line in transcript.splitlines()
        )


def test_session_reuses_executor_under_contention_on_fresh_loops(
    tmp_path: Path,
) -> None:
    active = peak = 0
    release: asyncio.Event

    async def probe(data: BaseModel, context: ToolContext) -> ToolOutput:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            if active == 2:
                asyncio.get_running_loop().call_soon(release.set)
            await release.wait()
            return ToolOutput(content=context.tool_call_id)
        finally:
            active -= 1

    session = RuntimeSession(
        RuntimeConfig(
            workspace=tmp_path,
            max_tool_concurrency=2,
            repeat_reminder_thresholds=(),
        ),
        tools=probe_registry(probe),
    )
    executor = session.executor

    async def run_batch(offset: int) -> None:
        nonlocal release, peak
        release = asyncio.Event()
        peak = 0
        calls = [call("probe", offset + i) for i in range(5)]
        async with asyncio.timeout(5):
            batch = await session.execute_tool_calls(calls)
        assert (peak, active) == (2, 0)
        assert [(r.tool_call_id, r.status, r.content) for r in batch.results] == [
            (c.id, "ok", c.id) for c in calls
        ]
        assert session.executor is executor

    asyncio.run(run_batch(0))
    asyncio.run(run_batch(5))


@pytest.mark.parametrize(
    "fork", [False, True], ids=["linear", "cross-boundary-sibling"]
)
def test_compaction_preserves_exact_branch_ancestry(fork: bool) -> None:
    tape = InMemoryTape()
    root = tape.append_user("old root")
    old_leaf = tape.append_user("old leaf")
    left = tape.append_user("left")
    parent = root if fork else left
    right = tape.append(TapeEntryKind.USER, {"content": "right"}, parent_id=parent.id)
    child = tape.append_user("child")
    summary = tape.compact_before(left.id, "summary")
    branch = [] if fork else [left.id]

    assert [e.id for e in tape.lineage(left.id)] == [root.id, old_leaf.id, left.id]
    assert [e.id for e in tape.lineage(right.id)] == [
        root.id,
        *([old_leaf.id, left.id] if not fork else []),
        right.id,
    ]
    assert [e.id for e in tape.provider_entries()] == [
        summary.id,
        *branch,
        right.id,
        child.id,
    ]
    assert [e.id for e in tape.entries] == [
        root.id,
        old_leaf.id,
        left.id,
        right.id,
        child.id,
        summary.id,
    ]
    assert summary.payload["surface_op"] == "replace"
    first = tape.append_user("next")
    second = tape.append_user("last")
    assert summary.id < first.id < second.id
    assert [e.id for e in tape.provider_entries()] == [
        summary.id,
        *branch,
        right.id,
        child.id,
        first.id,
        second.id,
    ]


def test_compaction_with_rewound_leaf_keeps_replay_connected() -> None:
    tape = InMemoryTape()
    root = tape.append_user("old root")
    tape.append_user("old leaf")
    kept = tape.append_user("other branch")
    marker = tape.rewind(root.id)
    summary = tape.compact_before(kept.id, "summary")
    assert [e.id for e in tape.provider_entries()] == [summary.id]
    new = tape.append_user("continue rewound branch")
    assert new.id > marker.id
    assert [e.id for e in tape.provider_entries()] == [summary.id, new.id]


def test_compaction_past_last_entry_advances_append_ids() -> None:
    tape = InMemoryTape()
    previous = tape.append_user("old")
    summary = tape.compact_before(previous.id + 10, "summary")
    first = tape.append_user("next")
    second = tape.append_user("last")
    assert previous.id < summary.id < first.id < second.id
    assert [e.id for e in tape.provider_entries()] == [summary.id, first.id, second.id]
