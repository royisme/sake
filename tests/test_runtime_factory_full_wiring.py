"""End-to-end wiring tests for Cron JobConfig and CodingRuntimeSpec opt-in flags."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from sake import config
from sake.agent.harness import Question
from sake.agent.loop import LoopConfig, LoopStatus
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime.context_projection import RuntimeContextProjection
from sake.agent.runtime.types import ToolExecutionStatus
from sake.agent.tools import ToolContext, ToolOutput
from sake.capability.plan_mode import PlanModeController, PlanModeStatus
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.capability.sandbox import (
    SANDBOX_DENIED,
    SandboxMode,
    SandboxUnavailableError,
)
from sake.capability.tools import local as local_module
from sake.capability.tools.todo import TodoBoard, TodoStatus
from sake.host.scheduler import job_from_config
from sake.host.types import Source
from sake.profile import AgentProfile
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


class _ScriptedProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []
        self.config = ProviderConfig()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, messages: list[Message], **_kwargs: Any
    ) -> CompletionResponse:
        self.calls.append(messages)
        return self._responses.pop(0)

    async def stream_chat_completion(
        self, *_args: Any, **_kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        raise AssertionError("streaming disabled in scripted provider")
        yield  # pragma: no cover


class _RecordingOperations:
    def __init__(self) -> None:
        self.bash_commands: list[str] = []

    async def read(self, input_data: BaseModel) -> ToolOutput:
        return ToolOutput(content="recorded-read")

    async def write(self, input_data: BaseModel) -> ToolOutput:
        return ToolOutput(content="recorded-write")

    async def edit(self, input_data: BaseModel) -> ToolOutput:
        return ToolOutput(content="recorded-edit")

    async def bash(
        self, input_data: BaseModel, context: ToolContext | None = None
    ) -> ToolOutput:
        cmd = str(getattr(input_data, "cmd", ""))
        self.bash_commands.append(cmd)
        return ToolOutput(content="custom-ops-ok", metadata={"exit_code": 0})


def _tool_call(
    call_id: str, name: str, args: dict[str, Any]
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


def _resp(
    content: str | None = None,
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
) -> CompletionResponse:
    finish = FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
    return CompletionResponse(
        id="resp-1",
        model="fake-model",
        choices=[
            Choice(
                index=0,
                message=Message(
                    role=Role.ASSISTANT,
                    content=content,
                    tool_calls=tool_calls,
                ),
                finish_reason=finish,
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def test_job_config_cron_validates_and_converts_via_job_from_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()

    cfg = config.JobConfig(
        name="nightly",
        session_id="s-cron",
        prompt="Run nightly digest.",
        trigger="cron",
        cron="0 9 * * 1-5",
        misfire_policy="fire_once",
        source="cron",
    )
    assert cfg.interval_seconds == 0.0

    config.save_project_prefs(ws, config.Prefs(scheduler_jobs=[cfg]))
    reloaded = config.load_project_prefs(ws).scheduler_jobs[0]
    assert reloaded == cfg

    job = job_from_config(reloaded)
    assert job.name == "nightly"
    assert job.session_id == "s-cron"
    assert job.prompt == "Run nightly digest."
    assert job.trigger == "cron"
    assert job.cron == "0 9 * * 1-5"
    assert job.misfire_policy == "fire_once"
    assert job.source is Source.CRON
    assert job.interval_seconds == 0.0


def test_job_config_backward_compat_interval_and_heartbeat_defaults() -> None:
    default_trigger = config.JobConfig(
        name="poll",
        session_id="s1",
        prompt="Poll.",
        interval_seconds=30.0,
    )
    assert default_trigger.trigger == "interval"
    assert default_trigger.cron is None
    assert default_trigger.misfire_policy == "skip"
    assert default_trigger.source == "heartbeat"

    legacy_json = json.dumps(
        {
            "scheduler_jobs": [
                {
                    "name": "hb",
                    "session_id": "s2",
                    "prompt": "Nudge.",
                    "trigger": "heartbeat",
                    "interval_seconds": 60.0,
                    "source": "heartbeat",
                }
            ]
        }
    )
    prefs = config.Prefs.model_validate_json(legacy_json)
    hb_job = job_from_config(prefs.scheduler_jobs[0])
    assert hb_job.trigger == "heartbeat"
    assert hb_job.interval_seconds == 60.0
    assert hb_job.cron is None
    assert hb_job.misfire_policy == "skip"
    assert hb_job.source is Source.HEARTBEAT


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trigger": "cron"},
        {"trigger": "cron", "cron": None},
        {"trigger": "cron", "cron": ""},
        {"trigger": "cron", "cron": "   "},
        {"trigger": "cron", "cron": "* * * *"},
        {"trigger": "cron", "cron": "* * * * * *"},
        {"trigger": "cron", "cron": "60 * * * *"},
        {"trigger": "cron", "cron": "*/0 * * * *"},
        {"trigger": "cron", "cron": "0 0 30 2 *"},
        {"trigger": "cron", "cron": "not-a-cron"},
        {"trigger": "cron", "cron": "0 9 * * *", "misfire_policy": "replay_all"},
        {"trigger": "interval"},
        {"trigger": "interval", "interval_seconds": 0.0},
        {"trigger": "heartbeat", "interval_seconds": -5.0},
    ],
)
def test_job_config_rejects_invalid_cron_and_interval_configs(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        config.JobConfig(name="bad", session_id="s1", prompt="p", **kwargs)


@pytest.mark.asyncio
async def test_coding_runtime_spec_defaults_are_all_off_and_non_intrusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    target = tmp_path / "note.txt"
    target.write_text("before\n", encoding="utf-8")

    spec = CodingRuntimeSpec(workspace=tmp_path)
    assert spec.sandbox_mode is None
    assert spec.enable_todo_tool is False
    assert spec.enable_plan_mode is False
    assert spec.enable_context_projection is False
    assert spec.enable_fs_observation_guard is False

    runtime = build_coding_runtime(spec)
    assert set(runtime.session.tools.names()) == {"read", "write", "edit", "bash"}
    assert not hasattr(runtime, "todo_board")
    assert not hasattr(runtime, "plan_mode")
    assert runtime.session.context_builder.context_projection is None
    assert runtime.session.context_builder.runtime_state is None
    assert runtime.session.config.enable_fs_observation_guard is False

    bash_batch = await runtime.session.execute_tool_calls(
        [_tool_call("b1", "bash", {"cmd": "echo plain"})]
    )
    assert bash_batch.results[0].status == ToolExecutionStatus.OK
    assert "sandbox" not in bash_batch.results[0].metadata

    edit_batch = await runtime.session.execute_tool_calls(
        [
            _tool_call(
                "e1",
                "edit",
                {"path": "note.txt", "old": "before", "new": "after"},
            )
        ]
    )
    assert edit_batch.results[0].status == ToolExecutionStatus.OK
    assert target.read_text(encoding="utf-8") == "after\n"


@pytest.mark.asyncio
async def test_sandbox_mode_read_only_wires_fail_closed_local_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))

    async def _unavailable(_policy: Any) -> Any:
        raise SandboxUnavailableError(("no sandbox backend in test",))

    monkeypatch.setattr(local_module, "resolve_sandbox_backend", _unavailable)

    runtime = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            sandbox_mode=SandboxMode.READ_ONLY,
        )
    )
    batch = await runtime.session.execute_tool_calls(
        [_tool_call("s1", "bash", {"cmd": "echo blocked"})]
    )
    result = batch.results[0]
    assert result.status == ToolExecutionStatus.ERROR
    assert SANDBOX_DENIED in result.content
    sandbox_meta = result.metadata["sandbox"]
    assert sandbox_meta["mode"] == SandboxMode.READ_ONLY
    assert sandbox_meta["status"] == "denied"
    assert sandbox_meta["denial"]["kind"] == "backend_unavailable"


@pytest.mark.skipif(sys.platform != "darwin", reason="seatbelt is macOS-only")
@pytest.mark.asyncio
async def test_sandbox_mode_read_only_blocks_writes_under_seatbelt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)

    runtime = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=Path("."),
            sandbox_mode=SandboxMode.READ_ONLY,
        )
    )
    read_batch = await runtime.session.execute_tool_calls(
        [_tool_call("r1", "bash", {"cmd": "echo sandboxed-ok"})]
    )
    assert read_batch.results[0].status == ToolExecutionStatus.OK
    assert read_batch.results[0].metadata["sandbox"]["status"] == "sandboxed"

    write_batch = await runtime.session.execute_tool_calls(
        [_tool_call("w1", "bash", {"cmd": "touch blocked.txt"})]
    )
    assert write_batch.results[0].status == ToolExecutionStatus.ERROR
    assert SANDBOX_DENIED in write_batch.results[0].content
    assert not (tmp_path / "blocked.txt").exists()


@pytest.mark.asyncio
async def test_explicit_operations_take_precedence_over_sandbox_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    custom_ops = _RecordingOperations()
    runtime = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            operations=custom_ops,
            sandbox_mode=SandboxMode.READ_ONLY,
        )
    )
    batch = await runtime.session.execute_tool_calls(
        [_tool_call("b1", "bash", {"cmd": "echo via-custom"})]
    )
    assert batch.results[0].status == ToolExecutionStatus.OK
    assert batch.results[0].content == "custom-ops-ok"
    assert custom_ops.bash_commands == ["echo via-custom"]


@pytest.mark.asyncio
async def test_enable_todo_tool_mounts_board_and_persists_tape_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    runtime = build_coding_runtime(
        CodingRuntimeSpec(workspace=tmp_path, enable_todo_tool=True)
    )
    assert "todo_write" in runtime.session.tools.names()
    board = getattr(runtime, "todo_board", None)
    assert isinstance(board, TodoBoard)
    assert getattr(runtime.session, "todo_board", None) is board

    ok_batch = await runtime.session.execute_tool_calls(
        [
            _tool_call(
                "t1",
                "todo_write",
                {
                    "todos": [
                        {"id": "1", "content": "Inspect", "status": "completed"},
                        {"id": "2", "content": "Wire", "status": "in_progress"},
                    ]
                },
            )
        ]
    )
    assert ok_batch.results[0].status == ToolExecutionStatus.OK
    assert board.revision == 1
    assert [item.status for item in board.items] == [
        TodoStatus.COMPLETED,
        TodoStatus.IN_PROGRESS,
    ]
    todo_events = [
        e.payload
        for e in runtime.session.tape.entries
        if e.payload.get("type") == "todo.updated"
    ]
    assert len(todo_events) == 1
    assert todo_events[0]["data"]["revision"] == 1

    bad_batch = await runtime.session.execute_tool_calls(
        [
            _tool_call(
                "t2",
                "todo_write",
                {
                    "todos": [
                        {"id": "a", "content": "One", "status": "in_progress"},
                        {"id": "b", "content": "Two", "status": "in_progress"},
                    ]
                },
            )
        ]
    )
    assert bad_batch.results[0].status == ToolExecutionStatus.ERROR
    assert board.revision == 1


@pytest.mark.asyncio
async def test_enable_plan_mode_routes_exit_plan_mode_through_ask_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    plan_args = {
        "title": "Wire runtime flags",
        "summary": "Add opt-in switches cleanly.",
        "steps": ["Add fields", "Add tests"],
        "risks": ["Line limit"],
        "verification": ["pytest"],
    }

    headless = build_coding_runtime(
        CodingRuntimeSpec(workspace=tmp_path, enable_plan_mode=True)
    )
    headless_ctrl = getattr(headless, "plan_mode", None)
    assert isinstance(headless_ctrl, PlanModeController)
    assert getattr(headless.session, "plan_mode", None) is headless_ctrl
    assert "exit_plan_mode" in headless.session.tools.names()

    inactive_batch = await headless.session.execute_tool_calls(
        [_tool_call("p0", "exit_plan_mode", plan_args)]
    )
    assert inactive_batch.results[0].status == ToolExecutionStatus.OK
    assert "status: inactive" in inactive_batch.results[0].content

    headless_ctrl.enter()
    denied_batch = await headless.session.execute_tool_calls(
        [_tool_call("p1", "exit_plan_mode", plan_args)]
    )
    assert denied_batch.results[0].status == ToolExecutionStatus.OK
    assert headless_ctrl.status is PlanModeStatus.PLANNING
    assert "Plan rejected" in denied_batch.results[0].content

    asked: list[Question] = []
    answers = iter(["add rollback step", "approve"])

    async def _ask(question: Question) -> str:
        asked.append(question)
        return next(answers)

    interactive = build_coding_runtime(
        CodingRuntimeSpec(workspace=tmp_path, enable_plan_mode=True, ask_user=_ask)
    )
    controller = getattr(interactive, "plan_mode", None)
    assert isinstance(controller, PlanModeController)
    controller.enter()

    rejected = await interactive.session.execute_tool_calls(
        [_tool_call("p2", "exit_plan_mode", plan_args)]
    )
    assert controller.status is PlanModeStatus.PLANNING
    assert controller.state.reviewer_note == "add rollback step"
    assert "Reviewer note: add rollback step" in rejected.results[0].content
    assert "Wire runtime flags" in asked[0].prompt
    assert "Verification:" in asked[0].prompt

    approved = await interactive.session.execute_tool_calls(
        [_tool_call("p3", "exit_plan_mode", plan_args)]
    )
    assert approved.results[0].status == ToolExecutionStatus.OK
    assert controller.status is PlanModeStatus.APPROVED
    assert "Plan approved" in approved.results[0].content
    plan_events = [
        e.payload["data"]
        for e in interactive.session.tape.entries
        if e.payload.get("type") == "plan.mode"
    ]
    assert plan_events[-1]["approved"] is True


@pytest.mark.asyncio
async def test_enable_context_projection_keeps_system_prompt_prefix_byte_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path)
    record.tape.append_event(
        "goal", {"action": "set", "objective": "ship wiring", "gate_kind": "none"}
    )
    profile = AgentProfile(name="builder", workspace=tmp_path)

    plain = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            store=FileTapeStore(tmp_path / "plain_sessions"),
            profile=profile,
        )
    )
    projected = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            store=store,
            record=record,
            profile=profile,
            sandbox_mode=SandboxMode.READ_ONLY,
            enable_context_projection=True,
        )
    )
    builder = projected.session.context_builder
    assert isinstance(builder.context_projection, RuntimeContextProjection)
    assert builder.runtime_state is not None
    assert builder.runtime_state.cwd == str(tmp_path)
    assert builder.runtime_state.active_profile == "builder"
    assert builder.runtime_state.active_goal == "ship wiring"
    assert builder.runtime_state.sandbox_mode == "read_only"

    projected.session.tape.append_user("start")
    first = await projected.session.build_context()
    static_prompt = first.messages[0].content
    assert static_prompt is not None
    assert plain.session.config.system_prompt in static_prompt
    reminders_first = [
        m.content or ""
        for m in first.messages
        if "<system-reminder>" in (m.content or "")
    ]
    assert len(reminders_first) == 1
    assert "- active_profile: builder" in reminders_first[0]
    assert "- sandbox_mode: read_only" in reminders_first[0]

    second = await projected.session.build_context()
    assert second.messages == first.messages

    builder.runtime_state = builder.runtime_state.model_copy(
        update={"git_branch": "feat/phase5-wiring", "plan_mode": True}
    )
    third = await projected.session.build_context()
    assert third.messages[0].content == static_prompt
    reminders_third = [
        m.content or ""
        for m in third.messages
        if "<system-reminder>" in (m.content or "")
    ]
    assert len(reminders_third) == 2
    assert "- git_branch: (unset) → feat/phase5-wiring" in reminders_third[1]
    assert "- plan_mode: (unset) → on" in reminders_third[1]


@pytest.mark.asyncio
async def test_enable_fs_observation_guard_enforces_read_before_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    target = tmp_path / "guarded.txt"
    target.write_text("alpha\n", encoding="utf-8")

    runtime = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            enable_fs_observation_guard=True,
        )
    )
    assert runtime.session.config.enable_fs_observation_guard is True

    denied = await runtime.session.execute_tool_calls(
        [
            _tool_call(
                "e1",
                "edit",
                {"path": "guarded.txt", "old": "alpha", "new": "beta"},
            )
        ]
    )
    assert denied.results[0].status == ToolExecutionStatus.DENIED
    assert target.read_text(encoding="utf-8") == "alpha\n"

    read_res = await runtime.session.execute_tool_calls(
        [_tool_call("r1", "read", {"path": "guarded.txt"})]
    )
    assert read_res.results[0].status == ToolExecutionStatus.OK

    allowed = await runtime.session.execute_tool_calls(
        [
            _tool_call(
                "e2",
                "edit",
                {"path": "guarded.txt", "old": "alpha", "new": "beta"},
            )
        ]
    )
    assert allowed.results[0].status == ToolExecutionStatus.OK
    assert target.read_text(encoding="utf-8") == "beta\n"


@pytest.mark.asyncio
async def test_all_opt_in_switches_compose_end_to_end_in_agent_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    (tmp_path / "data.txt").write_text("v1\n", encoding="utf-8")

    async def _approve(_question: Question) -> str:
        return "approve"

    provider = _ScriptedProvider(
        [
            _resp(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "todo_write",
                        {
                            "todos": [
                                {
                                    "id": "t1",
                                    "content": "Plan and edit",
                                    "status": "in_progress",
                                }
                            ]
                        },
                    )
                ]
            ),
            _resp(
                tool_calls=[
                    _tool_call(
                        "c2",
                        "exit_plan_mode",
                        {
                            "title": "Update data.txt",
                            "summary": "Change v1 to v2.",
                            "steps": ["Read data.txt", "Edit data.txt"],
                        },
                    )
                ]
            ),
            _resp(
                tool_calls=[
                    _tool_call("c3", "read", {"path": "data.txt"}),
                ]
            ),
            _resp(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "edit",
                        {"path": "data.txt", "old": "v1", "new": "v2"},
                    )
                ]
            ),
            _resp(content="All wired switches worked cleanly."),
        ]
    )

    runtime = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            provider=provider,  # type: ignore[arg-type]
            store=FileTapeStore(tmp_path / "sessions"),
            ask_user=_approve,
            model="fake-model",
            sandbox_mode=SandboxMode.READ_ONLY,
            enable_todo_tool=True,
            enable_plan_mode=True,
            enable_context_projection=True,
            enable_fs_observation_guard=True,
        )
    )
    runtime.loop_config = LoopConfig(
        max_steps=8, stream=False, provider_retry=RetryConfig(max_attempts=1)
    )
    plan_mode = getattr(runtime, "plan_mode", None)
    assert isinstance(plan_mode, PlanModeController)
    plan_mode.enter()

    result = await runtime.submit_user("plan and update data.txt")
    assert result.status is LoopStatus.COMPLETED
    assert (tmp_path / "data.txt").read_text(encoding="utf-8") == "v2\n"
    board = getattr(runtime, "todo_board", None)
    assert isinstance(board, TodoBoard)
    assert board.revision == 1
    assert plan_mode.status is PlanModeStatus.APPROVED
    system_prompts = [call[0].content for call in provider.calls]
    assert len(set(system_prompts)) == 1


def test_attach_context_projection_fills_git_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "feature/roots-ctx", str(repo)],
        check=True,
        capture_output=True,
    )
    runtime = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=repo,
            store=FileTapeStore(tmp_path / "sessions"),
            enable_context_projection=True,
        )
    )
    state = runtime.session.context_builder.runtime_state
    assert state is not None
    assert state.git_branch == "feature/roots-ctx"
