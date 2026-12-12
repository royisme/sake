"""Swarm tools: bound caller identity, role permissions, and Slice-1 safety."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest

from sake import config
from sake.agent.harness import auto_deny
from sake.agent.loop import LoopConfig
from sake.agent.loop.types import RetryConfig
from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolPermission,
    ToolSideEffect,
)
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.app.swarm_builder import models_report
from sake.host import AgentHost, HostConfig
from sake.profile import AgentProfile
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    Role,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore
from sake.swarm.tools import SWARM_TOOL_NAMES, SwarmToolContext, make_swarm_tools
from sake.swarm.types import RemovalResult

SWARM_TOOL_SET = frozenset(SWARM_TOOL_NAMES)


class _FakeService:
    """Records every swarm call so a tool test can prove what reached the service."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.messages: list[Any] = []
        self.parked = False
        self.warning: str | None = None
        self.removals: dict[str, Any] = {}

    async def park_member(
        self, name: str, since: int, mentions_only: bool
    ) -> tuple[list[Any], bool]:
        self.calls.append(("park", name, since, mentions_only))
        return self.messages, self.parked

    async def post(self, sender: str, text: str) -> Any:
        self.calls.append(("post", sender, text))

        class _Posted:
            seq = 1

        return _Posted()

    async def read_board(self, name: str, **kwargs: Any) -> list[Any]:
        self.calls.append(("read", name, kwargs))
        return self.messages

    async def add(
        self,
        name: str,
        brief: str,
        *,
        requested_model: str | None = None,
        workspace: str = "inherit",
    ) -> Any:
        self.calls.append(("add", name, brief, requested_model, workspace))
        warning = self.warning

        class _Member:
            def __init__(self) -> None:
                self.name = name
                self.session_id = f"s-{name}"
                self.workspace_mode = workspace
                self.worktree_warning = warning

        return _Member()

    async def kill(self, name: str) -> Any:
        self.calls.append(("kill", name))

        class _Killed:
            def __init__(self) -> None:
                self.name = name

        return _Killed()

    def removal_for(self, name: str) -> Any:
        return self.removals.get(name)

    async def switch_model(self, name: str, model_spec: str) -> Any:
        self.calls.append(("model", name, model_spec))


def _tools(
    service: Any,
    *,
    role: Literal["coordinator", "worker"] = "coordinator",
    member_name: str | None = None,
    title_setter: Any = None,
) -> dict[str, ToolDefinition]:
    context = SwarmToolContext(
        service=service,
        member_name=member_name or role,
        role=role,
        models_report=models_report,
        worker_ready=None,
        title_setter=title_setter,
    )
    return {tool.name: tool for tool in make_swarm_tools(context)}


async def _call(tool: ToolDefinition, **kwargs: Any) -> Any:
    return await tool.handler(tool.input_model(**kwargs))


def _action_enum(tool: ToolDefinition) -> list[str]:
    schema = tool.input_model.model_json_schema()
    return list(schema["properties"]["action"]["enum"])


# --- caller identity ---------------------------------------------------------


async def test_sender_identity_ignores_tool_arguments() -> None:
    service = _FakeService()
    coordinator = _tools(service, role="coordinator", member_name="lead")
    worker = _tools(service, role="worker", member_name="backend")

    await _call(coordinator["post_message"], text="hi", sender="backend")
    await _call(worker["post_message"], text="hi", sender="lead")

    assert [call[:2] for call in service.calls] == [
        ("post", "lead"),
        ("post", "backend"),
    ]


async def test_board_posts_keep_the_bound_sender() -> None:
    service = _FakeService()
    worker = _tools(service, role="worker", member_name="backend")["post_message"]

    await _call(worker, text="@lead done", sender="lead", role="coordinator")

    assert service.calls == [("post", "backend", "@lead done")]


# --- role permissions --------------------------------------------------------


@pytest.mark.parametrize("action", ["add", "kill", "model"])
async def test_worker_cannot_use_recursive_swarm_actions(action: str) -> None:
    service = _FakeService()
    worker = _tools(service, role="worker", member_name="backend")["swarm"]

    with pytest.raises(ToolExecutionError) as excinfo:
        await _call(worker, action=action, name="other", brief="x", model="p@m")

    assert "may only use swarm actions" in str(excinfo.value)
    assert "status" in str(excinfo.value) and "models" in str(excinfo.value)
    assert service.calls == []


async def test_worker_keeps_status_and_models() -> None:
    service = _FakeService()
    worker = _tools(service, role="worker", member_name="backend")["swarm"]

    report = await _call(worker, action="models")

    assert report.content
    assert report.terminate is False


async def test_coordinator_swarm_schema_lists_every_action() -> None:
    service = _FakeService()
    coordinator = _tools(service, role="coordinator")["swarm"]

    assert _action_enum(coordinator) == [
        "title",
        "models",
        "status",
        "add",
        "model",
        "kill",
    ]


# --- swarm_wait contract -----------------------------------------------------


async def test_swarm_wait_schema_carries_cursor_and_mentions_filter() -> None:
    service = _FakeService()
    for role in ("coordinator", "worker"):
        tool = _tools(service, role=role)["swarm_wait"]
        schema = tool.input_model.model_json_schema()
        assert {"since", "mentions_only"} <= set(schema["properties"])
        assert schema["required"] == ["since"]
        assert schema["properties"]["mentions_only"]["default"] is True


async def test_swarm_wait_forwards_cursor_to_park_member() -> None:
    service = _FakeService()
    service.parked = True
    wait = _tools(service, role="worker", member_name="backend")["swarm_wait"]

    outcome = await _call(wait, since=7, mentions_only=False)

    assert service.calls == [("park", "backend", 7, False)]
    assert outcome.terminate is True
    assert "park" in outcome.content.lower()


async def test_swarm_wait_delivers_backlog_without_terminating() -> None:
    service = _FakeService()

    class _Message:
        seq = 3
        sender = "lead"
        text = "status?"

    service.messages = [_Message()]
    wait = _tools(service, role="worker", member_name="backend")["swarm_wait"]

    outcome = await _call(wait, since=2)

    assert service.calls == [("park", "backend", 2, True)]
    assert outcome.terminate is False
    assert "status?" in outcome.content


# --- workspace isolation mode ------------------------------------------------


async def test_workspace_share_is_forwarded_with_its_dirty_main_warning() -> None:
    service = _FakeService()
    service.warning = "main tree has uncommitted changes; HEAD snapshot <abc12345>"
    swarm = _tools(service, role="coordinator")["swarm"]

    outcome = await _call(
        swarm, action="add", name="backend", brief="do", workspace="share"
    )

    assert service.calls == [("add", "backend", "do", None, "share")]
    assert "backend" in outcome.content
    assert "uncommitted" in outcome.content


async def test_workspace_inherit_adds_the_worker() -> None:
    service = _FakeService()
    swarm = _tools(service, role="coordinator")["swarm"]

    outcome = await _call(swarm, action="add", name="backend", brief="do")

    assert service.calls == [("add", "backend", "do", None, "inherit")]
    assert "backend" in outcome.content


async def test_kill_surfaces_the_worktree_removal_diagnostics() -> None:
    service = _FakeService()
    result = RemovalResult(
        removed_worktree=False,
        removed_branch=False,
        path="/tmp/wt/backend",
        branch="sake/swarm/s1/backend",
        sha="abc12345",
        reason="unmerged",
        dirty_files=[],
    )
    service.removals["backend"] = result
    swarm = _tools(service, role="coordinator")["swarm"]

    outcome = await _call(swarm, action="kill", name="backend")

    assert service.calls == [("kill", "backend")]
    assert result.describe() in outcome.content
    assert "sake/swarm/s1/backend" in outcome.content
    assert "abc12345" in outcome.content


async def test_kill_without_a_worktree_keeps_the_short_confirmation() -> None:
    service = _FakeService()
    swarm = _tools(service, role="coordinator")["swarm"]

    outcome = await _call(swarm, action="kill", name="docs")

    assert service.calls == [("kill", "docs")]
    assert "docs" in outcome.content
    assert "killed" in outcome.content


# --- honest metadata ---------------------------------------------------------


async def test_swarm_tool_metadata_is_honest() -> None:
    service = _FakeService()
    tools = _tools(service, role="coordinator")

    read_board = tools["read_board"]
    assert read_board.side_effect is ToolSideEffect.READ
    assert read_board.permission is ToolPermission.READ_WORKSPACE

    for name in ("swarm", "post_message", "swarm_wait"):
        tool = tools[name]
        assert tool.side_effect is ToolSideEffect.WRITE, name
        assert tool.side_effect is not ToolSideEffect.READ, name
        assert tool.side_effect is not ToolSideEffect.NONE, name
        assert tool.permission is ToolPermission.WRITE_WORKSPACE, name


# --- secret hygiene ----------------------------------------------------------


def _seed_auth_profile(api_key: str) -> None:
    auth = config.load_auth()
    auth.profiles["qa-leak"] = config.Profile(
        provider="openai", base_url="https://example.invalid", api_key=api_key
    )
    config.save_auth(auth)
    config.save_prefs(config.Prefs(profile="qa-leak", model="qa-model"))


async def test_models_report_never_leaks_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _seed_auth_profile("sk-QA-SECRET-MARKER")
    service = _FakeService()

    report = await _call(_tools(service, role="coordinator")["swarm"], action="models")

    assert "QA-SECRET-MARKER" not in report.content
    assert "sk-" not in report.content
    assert "qa-leak" in report.content
    for forbidden in ("api_key", "Authorization", "Bearer"):
        assert forbidden not in report.content


# --- real worker session: Slice-1 fail-closed -------------------------------


class _Provider:
    """Scripted provider: first call requests tools, later calls stop."""

    def __init__(self) -> None:
        self.config = ProviderConfig()
        self.calls: list[list[Any]] = []
        self.requested: list[list[tuple[str, str]]] = []

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, messages: Any, model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        self.calls.append(list(messages))
        if len(self.calls) == 1:
            requested = list(self.requested[0]) if self.requested else []
            return CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.TOOL_CALLS,
                        message=Message(
                            role=Role.ASSISTANT,
                            content="",
                            tool_calls=[
                                ChatCompletionMessageToolCall(
                                    id=f"call-{name}",
                                    type="function",
                                    function=Function(name=name, arguments=arguments),
                                )
                                for name, arguments in requested
                            ],
                        ),
                    )
                ]
            )
        return CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.STOP,
                    message=Message(role=Role.ASSISTANT, content="done"),
                )
            ]
        )

    async def stream_chat_completion(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("swarm tool tests run with stream=False")
        yield  # pragma: no cover


@dataclass
class _Host:
    workspace: Path
    store: FileTapeStore
    host: AgentHost
    coordinator: Any
    router: SlashCommandRouter
    provider: _Provider
    session_id: str

    async def activate(self) -> None:
        result = await self.router.run("/swarm ship the release")
        assert result.prompt == "ship the release"

    def coordinator_swarm(self) -> ToolDefinition:
        return self.coordinator.session.tools.get("swarm")

    async def add_worker(self, name: str = "backend") -> str:
        tool = self.coordinator_swarm()
        await _call(tool, action="add", name=name, brief="do the work")
        binding = _binding(self.coordinator)
        return binding.service.roster.require(name).session_id

    async def close(self) -> None:
        await self.host.stop()


def _binding(app: Any) -> Any:
    from sake.app.swarm_builder import binding_for

    binding = binding_for(app)
    assert binding is not None
    return binding


async def _start_host(root: Path) -> _Host:
    workspace = root / "proj"
    workspace.mkdir(parents=True)
    store = FileTapeStore(root / "sessions")
    provider = _Provider()
    profile = AgentProfile(
        name="qa",
        workspace=workspace,
        tools=frozenset({"read", *SWARM_TOOL_SET}),
    )

    def factory(ws: Path, **kwargs: Any) -> Any:
        session = build_app_runtime(ws, profile=profile, **kwargs)
        session.loop_config = LoopConfig(
            max_steps=4, stream=False, provider_retry=RetryConfig(max_attempts=1)
        )
        return session

    host = AgentHost(
        workspace=workspace,
        store=store,
        session_factory=factory,
        provider=provider,
        config=HostConfig(max_active_runs=1),
    )
    await host.start()
    coordinator_id = f"c-{root.name}"
    coordinator = host.open_session(coordinator_id)
    router = SlashCommandRouter(
        coordinator, auto_deny, host=host, active_session_id=coordinator_id
    )
    return _Host(workspace, store, host, coordinator, router, provider, coordinator_id)


async def test_worker_session_tools_are_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start_host(tmp_path)
    try:
        await harness.activate()
        worker_id = await harness.add_worker()
        worker = harness.host.get_session(worker_id) or harness.host.open_session(
            worker_id
        )
        names = set(worker.session.tools.names())

        assert names == {"read", *SWARM_TOOL_SET}
        assert not names & {"write", "edit", "bash"}
        assert not names & {"subagent", "task"}
        assert worker.record.meta.internal is True
        assert worker.record.meta.swarm_id == harness.session_id
        assert worker.record.meta.owner_session_id == harness.session_id
    finally:
        await harness.close()


async def test_worker_write_and_shell_calls_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start_host(tmp_path)
    try:
        await harness.activate()
        worker_id = await harness.add_worker()
        worker = harness.host.get_session(worker_id) or harness.host.open_session(
            worker_id
        )
        target = harness.workspace / "escape.txt"
        harness.provider.requested = [
            [
                ("write", json.dumps({"path": str(target), "content": "x"})),
                ("bash", json.dumps({"cmd": "echo hi"})),
            ]
        ]

        async with asyncio.timeout(10):
            await worker.submit_user("try to write")

        statuses = [
            entry.payload["status"]
            for entry in worker.session.tape.entries
            if entry.kind_value == "tool_result"
        ]
        assert statuses == ["unknown_tool", "unknown_tool"]
        assert not target.exists()
    finally:
        await harness.close()


async def test_worker_swarm_tool_denies_recursive_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start_host(tmp_path)
    try:
        await harness.activate()
        worker_id = await harness.add_worker()
        worker = harness.host.get_session(worker_id) or harness.host.open_session(
            worker_id
        )
        worker_swarm = worker.session.tools.get("swarm")
        roster_before = _binding(harness.coordinator).service.roster.member_names()

        for action in ("add", "kill", "model"):
            with pytest.raises(ToolExecutionError):
                await _call(
                    worker_swarm,
                    action=action,
                    name="backend",
                    brief="x",
                    model="qa@qa-model",
                )

        roster_after = _binding(harness.coordinator).service.roster.member_names()
        assert roster_after == roster_before
    finally:
        await harness.close()


# --- two coordinators --------------------------------------------------------


async def test_two_coordinators_with_same_worker_name_stay_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    first = await _start_host(tmp_path / "one")
    second = await _start_host(tmp_path / "two")
    try:
        await first.activate()
        await second.activate()
        first_worker = await first.add_worker("backend")
        second_worker = await second.add_worker("backend")

        first_binding = _binding(first.coordinator)
        second_binding = _binding(second.coordinator)

        assert first_worker != second_worker
        assert second.host.get_session(first_worker) is None
        assert first.host.get_session(second_worker) is None

        first_status = await _call(first.coordinator_swarm(), action="status")
        second_status = await _call(second.coordinator_swarm(), action="status")
        assert first.session_id in first_status.content
        assert second.session_id not in first_status.content
        assert second.session_id in second_status.content
        assert first.session_id not in second_status.content

        await _call(first.coordinator_swarm(), action="kill", name="backend")
        first_member = first_binding.service.roster.require("backend")
        second_member = second_binding.service.roster.require("backend")
        assert first_member.state.value == "killed"
        assert second_member.state.value != "killed"
        assert [m.seq for m in first_binding.service.board.messages] == [1]
        assert [m.seq for m in second_binding.service.board.messages] == [1]
    finally:
        await first.close()
        await second.close()
