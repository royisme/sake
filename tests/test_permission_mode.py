"""Tests for PermissionMode policy matrix, runtime wiring, plan isolation, and /mode."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.harness import Question
from sake.agent.loop import LoopConfig
from sake.agent.runtime import ToolPolicyRequest
from sake.agent.runtime.types import PolicyDecision
from sake.agent.tools import ToolDefinition, ToolOutput, ToolPermission, ToolSideEffect
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.app.permission_mode import (
    PermissionMode,
    attach_permission_mode,
    cycle_permission_mode,
    effective_permission_mode,
    is_tool_allowed_in_plan,
    parse_permission_mode,
)
from sake.app.policy import APPROVAL_REQUIRED, approval_policy, tighten_for_mode
from sake.capability.plan_mode import PLANNING_HINT, PlanModeStatus
from sake.provider.client import ProviderClient
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    ProviderConfig,
    ProviderMetadata,
    Role,
    StreamEvent,
)
from sake.provider.types import (
    Choice as ProviderChoice,
)
from sake.session import FileTapeStore


class _FakeProvider(ProviderClient):
    def __init__(self, responses: list[CompletionResponse]) -> None:
        super().__init__(ProviderConfig(provider="openai", model="fake-model"))
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @classmethod
    def metadata(cls) -> ProviderMetadata:
        return ProviderMetadata(
            name="fake",
            display_name="Fake",
            default_model="fake-model",
            supports_tools=True,
        )

    async def create_chat_completion(
        self,
        messages: list[Message],
        tools: list[Any] | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        request_kwargs: Mapping[str, Any] | None = None,
    ) -> CompletionResponse:
        self.calls.append({"messages": messages, "tools": tools, "model": model})
        return self._responses.pop(0)

    def stream_chat_completion(
        self,
        messages: list[Message],
        tools: list[Any] | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        request_kwargs: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        async def _empty() -> AsyncIterator[StreamEvent]:
            if False:
                yield StreamEvent(type="done")

        return _empty()


def _text_response(text: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            ProviderChoice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=text),
            )
        ]
    )


def _tool_response(*calls: ChatCompletionMessageToolCall) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            ProviderChoice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(role=Role.ASSISTANT, tool_calls=list(calls)),
            )
        ]
    )


def _call(
    call_id: str, name: str, args: dict[str, Any]
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


class _Args(BaseModel):
    scope: str | None = None


def _req(
    name: str,
    side_effect: ToolSideEffect = ToolSideEffect.WRITE,
    arguments: dict[str, Any] | None = None,
) -> ToolPolicyRequest:
    perm_map = {
        ToolSideEffect.NONE: ToolPermission.READ_WORKSPACE,
        ToolSideEffect.READ: ToolPermission.READ_WORKSPACE,
        ToolSideEffect.WRITE: ToolPermission.WRITE_WORKSPACE,
        ToolSideEffect.NETWORK: ToolPermission.NETWORK,
        ToolSideEffect.GIT: ToolPermission.GIT,
    }
    return ToolPolicyRequest(
        tool_call_id="tc-1",
        tool_name=name,
        side_effect=side_effect,
        permission=perm_map[side_effect],
        arguments=_Args(**(arguments or {})),
        workspace=Path("/tmp"),
    )


def test_parse_cycle_and_effective_mode_helpers() -> None:
    assert parse_permission_mode("auto") is PermissionMode.AUTO
    assert parse_permission_mode("BYPASS") is PermissionMode.AUTO
    assert parse_permission_mode("plan") is PermissionMode.PLAN
    assert parse_permission_mode("accept_edits") is PermissionMode.ACCEPT_EDITS
    assert parse_permission_mode("ask") is PermissionMode.ASK
    assert parse_permission_mode("unknown") is None

    assert cycle_permission_mode(PermissionMode.AUTO) is PermissionMode.PLAN
    assert cycle_permission_mode(PermissionMode.PLAN) is PermissionMode.ASK
    assert cycle_permission_mode(PermissionMode.ASK) is PermissionMode.AUTO
    assert cycle_permission_mode(PermissionMode.ACCEPT_EDITS) is PermissionMode.PLAN

    assert effective_permission_mode(PermissionMode.AUTO, False) == "ro"
    assert effective_permission_mode(PermissionMode.PLAN, False) == "ro"
    assert effective_permission_mode(PermissionMode.AUTO, None) == "ask"
    assert effective_permission_mode(PermissionMode.PLAN, None) == "plan"
    assert (
        effective_permission_mode(PermissionMode.ACCEPT_EDITS, None) == "accept_edits"
    )
    assert effective_permission_mode(PermissionMode.AUTO, True) == "auto"


def test_plan_mode_tool_allow_and_block_matrix() -> None:
    allowed = [
        ("read", ToolSideEffect.READ),
        ("skill", ToolSideEffect.READ),
        ("ctx_search", ToolSideEffect.READ),
        ("ctx_stats", ToolSideEffect.NONE),
        ("memory_search", ToolSideEffect.NONE),
        ("job_output", ToolSideEffect.READ),
        ("job_wait", ToolSideEffect.READ),
        ("read_board", ToolSideEffect.READ),
        ("task", ToolSideEffect.NONE),
        ("todo_write", ToolSideEffect.NONE),
        ("exit_plan_mode", ToolSideEffect.NONE),
        ("subagent", ToolSideEffect.WRITE),
    ]
    for name, effect in allowed:
        assert is_tool_allowed_in_plan(name, effect) is True, name

    blocked = [
        ("write", ToolSideEffect.WRITE),
        ("edit", ToolSideEffect.WRITE),
        ("bash", ToolSideEffect.WRITE),
        ("run_code", ToolSideEffect.WRITE),
        ("mcp__call", ToolSideEffect.NETWORK),
        ("mcp__activate", ToolSideEffect.NETWORK),
        ("mcp__srv__tool", ToolSideEffect.NETWORK),
        ("memory_save", ToolSideEffect.WRITE),
        ("memory_forget", ToolSideEffect.WRITE),
        ("ctx_index", ToolSideEffect.READ),
        ("ctx_purge", ToolSideEffect.WRITE),
        ("job_start", ToolSideEffect.WRITE),
        ("job_kill", ToolSideEffect.WRITE),
        ("swarm", ToolSideEffect.WRITE),
        ("post_message", ToolSideEffect.WRITE),
        ("swarm_wait", ToolSideEffect.WRITE),
        ("custom_mutator", ToolSideEffect.WRITE),
    ]
    for name, effect in blocked:
        assert is_tool_allowed_in_plan(name, effect) is False, name


@pytest.mark.asyncio
async def test_policy_matrix_across_modes_and_trust() -> None:
    current_mode = PermissionMode.AUTO
    current_trusted: bool | None = True
    sandboxed = False
    allowlist: set[str] = set()

    policy = approval_policy(
        allowlist,
        trust_fn=lambda: current_trusted,
        is_run_code_sandboxed=lambda: sandboxed,
        mode_fn=lambda: current_mode,
    )

    # Mandatory decisions never waived even in AUTO + trusted=True.
    unsandboxed_rc = await policy(_req("run_code", ToolSideEffect.WRITE))
    assert unsandboxed_rc.allowed is True
    assert unsandboxed_rc.metadata[APPROVAL_REQUIRED] is True
    assert unsandboxed_rc.metadata["allow_always"] is False

    purge_proj = await policy(
        _req("ctx_purge", ToolSideEffect.WRITE, {"scope": "project"})
    )
    assert purge_proj.allowed is True
    assert purge_proj.metadata[APPROVAL_REQUIRED] is True
    assert purge_proj.metadata["allow_always"] is False

    # AUTO + trusted=True allows normal side-effecting tools + sandboxed run_code.
    sandboxed = True
    for tool_name, effect in [
        ("write", ToolSideEffect.WRITE),
        ("edit", ToolSideEffect.WRITE),
        ("bash", ToolSideEffect.WRITE),
        ("run_code", ToolSideEffect.WRITE),
        ("mcp__call", ToolSideEffect.NETWORK),
    ]:
        dec = await policy(_req(tool_name, effect))
        assert dec.allowed is True
        assert APPROVAL_REQUIRED not in dec.metadata

    # AUTO + trusted=None falls back to ask for normal tools; sandboxed run_code
    # remains allowed because nested tools.* calls pass through the same policy.
    current_trusted = None
    for tool_name, effect in [
        ("write", ToolSideEffect.WRITE),
        ("bash", ToolSideEffect.WRITE),
        ("mcp__call", ToolSideEffect.NETWORK),
    ]:
        dec = await policy(_req(tool_name, effect))
        assert dec.allowed is True
        assert dec.metadata[APPROVAL_REQUIRED] is True
    assert (await policy(_req("run_code", ToolSideEffect.WRITE))).metadata == {}
    assert (await policy(_req("mcp__call", ToolSideEffect.NETWORK))).metadata[
        "allow_always"
    ] is False

    # ACCEPT_EDITS allows write/edit + sandboxed run_code, asks for others.
    current_mode = PermissionMode.ACCEPT_EDITS
    assert (await policy(_req("write", ToolSideEffect.WRITE))).metadata == {}
    assert (await policy(_req("edit", ToolSideEffect.WRITE))).metadata == {}
    assert (await policy(_req("run_code", ToolSideEffect.WRITE))).metadata == {}
    bash_ae = await policy(_req("bash", ToolSideEffect.WRITE))
    assert bash_ae.metadata[APPROVAL_REQUIRED] is True
    mcp_ae = await policy(_req("mcp__call", ToolSideEffect.NETWORK))
    assert mcp_ae.metadata == {"approval_required": True, "allow_always": False}

    # ASK allows session allowlist + sandboxed run_code, never allowlists mcp__call.
    current_mode = PermissionMode.ASK
    current_trusted = True
    allowlist.update({"bash", "mcp__call"})
    assert (await policy(_req("bash", ToolSideEffect.WRITE))).metadata == {}
    assert (await policy(_req("run_code", ToolSideEffect.WRITE))).metadata == {}
    assert (await policy(_req("write", ToolSideEffect.WRITE))).metadata[
        APPROVAL_REQUIRED
    ] is True
    mcp_ask = await policy(_req("mcp__call", ToolSideEffect.NETWORK))
    assert mcp_ask.metadata == {"approval_required": True, "allow_always": False}

    # PLAN hard-denies all mutating/exec/network tools (including both sandboxed
    # and unsandboxed run_code, and project ctx_purge).
    current_mode = PermissionMode.PLAN
    assert (await policy(_req("run_code", ToolSideEffect.WRITE))).allowed is False
    sandboxed = False
    for blocked_name, effect, args in [
        ("write", ToolSideEffect.WRITE, None),
        ("edit", ToolSideEffect.WRITE, None),
        ("bash", ToolSideEffect.WRITE, None),
        ("run_code", ToolSideEffect.WRITE, None),
        ("mcp__call", ToolSideEffect.NETWORK, None),
        ("memory_save", ToolSideEffect.WRITE, None),
        ("ctx_index", ToolSideEffect.READ, None),
        ("ctx_purge", ToolSideEffect.WRITE, {"scope": "project"}),
        ("job_start", ToolSideEffect.WRITE, None),
        ("swarm", ToolSideEffect.WRITE, None),
    ]:
        dec = await policy(_req(blocked_name, effect, args))
        assert dec.allowed is False, blocked_name

    assert (await policy(_req("read", ToolSideEffect.READ))).allowed is True
    assert (await policy(_req("exit_plan_mode", ToolSideEffect.NONE))).allowed is True
    assert (await policy(_req("subagent", ToolSideEffect.WRITE))).allowed is True

    # trusted=False always locks read-only across every PermissionMode,
    # including sandboxed run_code.
    current_trusted = False
    sandboxed = True
    for mode in PermissionMode:
        current_mode = mode
        assert (await policy(_req("read", ToolSideEffect.READ))).allowed is True
        assert (await policy(_req("write", ToolSideEffect.WRITE))).allowed is False
        assert (await policy(_req("run_code", ToolSideEffect.WRITE))).allowed is False
        assert (await policy(_req("subagent", ToolSideEffect.WRITE))).allowed is False
        assert (await policy(_req("ctx_index", ToolSideEffect.READ))).allowed is False


@pytest.mark.asyncio
async def test_build_app_runtime_plan_mode_wiring_and_subagent_inheritance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "readme.txt").write_text("hello plan\n", encoding="utf-8")

    # Subagent will first attempt read (allowed), then write + bash (denied in PLAN),
    # then finish with a text answer.
    provider = _FakeProvider(
        [
            _tool_response(_call("s-read", "read", {"path": "readme.txt"})),
            _tool_response(
                _call("s-write", "write", {"path": "blocked.txt", "content": "x"}),
                _call("s-bash", "bash", {"cmd": "echo nope"}),
            ),
            _text_response("investigated read-only"),
        ]
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
        interactive=True,
    )
    runtime.loop_config = LoopConfig(stream=False)

    assert runtime.permission_mode is PermissionMode.AUTO
    assert runtime.effective_permission_mode == "auto"
    assert runtime.plan_mode.status is PlanModeStatus.INACTIVE
    assert runtime.session.context_builder.context_projection is not None
    assert runtime.session.context_builder.runtime_state.plan_mode is False

    # Cycle auto -> plan
    new_mode, err = runtime.cycle_permission_mode()
    assert err is None
    assert new_mode is PermissionMode.PLAN
    assert runtime.permission_mode is PermissionMode.PLAN
    assert runtime.effective_permission_mode == "plan"
    assert runtime.plan_mode.status is PlanModeStatus.PLANNING
    assert runtime.session.context_builder.runtime_state.plan_mode is True

    perm_events = [
        e.payload["data"]
        for e in runtime.session.tape.entries
        if e.payload.get("type") == "permission.mode"
    ]
    assert perm_events[-1] == {"mode": "plan", "effective": "plan"}

    ctx = await runtime.session.build_context()
    reminders = [
        m.content or ""
        for m in ctx.messages
        if "<system-reminder>" in (m.content or "")
    ]
    assert any("plan_mode: on" in text for text in reminders)

    # Top-level write blocked in plan mode; subagent inherits read-only lock.
    direct_write = await runtime.session.execute_tool_calls(
        [_call("p-write", "write", {"path": "top.txt", "content": "nope"})]
    )
    assert direct_write.results[0].status == "denied"
    assert not (tmp_path / "top.txt").exists()

    sub_batch = await runtime.session.execute_tool_calls(
        [_call("p-sub", "subagent", {"task": "inspect readme", "agent": "general"})]
    )
    assert sub_batch.results[0].status == "ok"
    assert "investigated read-only" in sub_batch.results[0].content
    assert not (tmp_path / "blocked.txt").exists()

    # Check child provider call history saw read succeed and write/bash denied.
    last_msgs = provider.calls[-1]["messages"]
    tool_outputs = [m.content for m in last_msgs if m.role is Role.TOOL]
    assert any("hello plan" in (c or "") for c in tool_outputs)
    assert sum("plan mode" in (c or "") for c in tool_outputs) == 2

    # Reload extensions keeps exit_plan_mode and projection state.
    runtime.reload_extensions()
    assert "exit_plan_mode" in runtime.session.tools.names()
    assert runtime.session.context_builder.runtime_state.plan_mode is True

    # Cycle plan -> ask -> auto
    assert runtime.cycle_permission_mode() == (PermissionMode.ASK, None)
    assert runtime.plan_mode.status is PlanModeStatus.INACTIVE
    assert runtime.session.context_builder.runtime_state.plan_mode is False
    assert runtime.cycle_permission_mode() == (PermissionMode.AUTO, None)


@pytest.mark.asyncio
async def test_accept_edits_still_enforces_access_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"

    runtime = build_app_runtime(
        ws,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=None,
        interactive=True,
    )
    mode, err = runtime.set_permission_mode(PermissionMode.ACCEPT_EDITS)
    assert (mode, err) == (PermissionMode.ACCEPT_EDITS, None)

    inside_batch = await runtime.session.execute_tool_calls(
        [_call("w1", "write", {"path": "ok.txt", "content": "hi"})]
    )
    assert inside_batch.results[0].status == "ok"
    assert (ws / "ok.txt").read_text(encoding="utf-8") == "hi"

    outside_batch = await runtime.session.execute_tool_calls(
        [_call("w2", "write", {"path": str(outside), "content": "escape"})]
    )
    assert outside_batch.results[0].status == "denied"
    assert not outside.exists()


@pytest.mark.asyncio
async def test_mode_slash_command_and_untrusted_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    trusted_rt = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        interactive=True,
    )
    router = SlashCommandRouter(trusted_rt, frontend="tui")

    status_res = await router.run("/mode")
    assert "Permission mode: auto (effective: auto)" in status_res.message

    plan_res = await router.run("/mode plan")
    assert "Permission mode set to plan." in plan_res.message
    assert trusted_rt.permission_mode is PermissionMode.PLAN

    bypass_res = await router.run("/mode bypass")
    assert "Permission mode set to auto." in bypass_res.message
    assert trusted_rt.permission_mode is PermissionMode.AUTO

    ae_res = await router.run("/mode accept_edits")
    assert "Permission mode set to accept_edits." in ae_res.message
    assert trusted_rt.permission_mode is PermissionMode.ACCEPT_EDITS

    bad_res = await router.run("/mode bogus")
    assert "Unknown permission mode" in bad_res.message

    # Untrusted directory locks to RO and rejects non-read-only transitions.
    untrusted_dir = tmp_path / "untrusted"
    untrusted_dir.mkdir()
    untrusted_rt = build_app_runtime(
        untrusted_dir,
        store=FileTapeStore(tmp_path / "sessions2"),
        trusted=False,
        interactive=True,
    )
    assert untrusted_rt.effective_permission_mode == "ro"
    untrusted_router = SlashCommandRouter(untrusted_rt, frontend="tui")
    denied_switch = await untrusted_router.run("/mode auto")
    assert "Cannot switch permission mode" in denied_switch.message
    assert untrusted_rt.effective_permission_mode == "ro"

    # Plan adds nothing to a read-only session and could not be left again.
    plan_untrusted = await untrusted_router.run("/mode plan")
    assert "Cannot switch permission mode" in plan_untrusted.message
    assert untrusted_rt.permission_mode is PermissionMode.AUTO


@pytest.mark.asyncio
async def test_plan_can_be_left_after_trust_is_revoked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )
    live: list[bool] = [True]
    attach_permission_mode(runtime, trust_fn=lambda: live[0])
    runtime.set_permission_mode(PermissionMode.ASK)
    runtime.set_permission_mode(PermissionMode.PLAN)
    live[0] = False

    mode, error = runtime.set_permission_mode(PermissionMode.AUTO)

    assert error is None
    assert mode is PermissionMode.ASK
    assert runtime.plan_mode.status is PlanModeStatus.INACTIVE


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_policy", [False, True])
async def test_headless_and_custom_policy_runtimes_enforce_the_displayed_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_policy: bool
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        interactive=False,
        policy=(
            (lambda _req: PolicyDecision(allowed=True, reason="custom"))
            if custom_policy
            else None
        ),
    )
    write = _call("w-1", "write", {"path": "out.txt", "content": "ok"})

    runtime.set_permission_mode(PermissionMode.PLAN)
    blocked = await runtime.session.execute_tool_calls([write])
    assert blocked.results[0].status == "denied"
    assert not (tmp_path / "out.txt").exists()

    runtime.set_permission_mode(PermissionMode.AUTO)
    allowed = await runtime.session.execute_tool_calls([write])
    assert allowed.results[0].status == "ok"


@pytest.mark.asyncio
async def test_custom_policy_cannot_write_in_an_untrusted_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
        policy=lambda _req: PolicyDecision(allowed=True, reason="custom"),
    )
    batch = await runtime.session.execute_tool_calls(
        [_call("w-1", "write", {"path": "out.txt", "content": "no"})]
    )
    assert runtime.effective_permission_mode == "ro"
    assert batch.results[0].status == "denied"


@pytest.mark.parametrize(
    ("trusted", "modes", "restored", "after_plan"),
    [
        (True, ["ask", "plan"], "plan", "ask"),
        (True, ["plan", "ask"], "ask", "ask"),
        (True, ["accept_edits"], "accept_edits", "accept_edits"),
        (None, ["accept_edits"], "auto", "auto"),
        (None, ["accept_edits", "plan"], "plan", "auto"),
    ],
)
def test_reopened_session_restores_its_mode_without_reviving_a_grant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trusted: bool | None,
    modes: list[str],
    restored: str,
    after_plan: str,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    first = build_app_runtime(tmp_path, store=store, trusted=trusted)
    for mode in modes:
        first.set_permission_mode(PermissionMode(mode))

    again = build_app_runtime(
        tmp_path, store=store, trusted=trusted, session_id=first.record.meta.id
    )
    assert again.permission_mode.value == restored
    assert again.record.tape.entries == first.record.tape.entries
    planning = restored == "plan"
    assert (again.plan_mode.status is PlanModeStatus.PLANNING) is planning
    assert again.session.context_builder.runtime_state.plan_mode is planning
    if planning:
        again.plan_mode.on_approved()
    assert again.permission_mode.value == after_plan


@pytest.mark.asyncio
async def test_new_session_in_the_same_runtime_drops_always_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    asked: list[Question] = []

    async def always(question: Question) -> str:
        asked.append(question)
        return "always"

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        ask_user=always,
    )
    for index, expected in ((1, 1), (2, 1)):
        runtime.set_permission_mode(PermissionMode.ASK)
        await runtime.session.execute_tool_calls(
            [_call(f"w-{index}", "write", {"path": f"{index}.txt", "content": "x"})]
        )
        assert len(asked) == expected

    runtime.replace_record(runtime.store.create(cwd=tmp_path, title="Fresh"))
    runtime.set_permission_mode(PermissionMode.ASK)
    await runtime.session.execute_tool_calls(
        [_call("w-3", "write", {"path": "3.txt", "content": "x"})]
    )
    assert len(asked) == 2


@pytest.mark.asyncio
async def test_approval_given_after_switching_to_plan_does_not_run_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    async def switch_then_approve(_question: Question) -> str:
        runtime.set_permission_mode(PermissionMode.PLAN)
        return "once"

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        ask_user=switch_then_approve,
    )
    runtime.set_permission_mode(PermissionMode.ASK)
    batch = await runtime.session.execute_tool_calls(
        [_call("w-race", "write", {"path": "race.txt", "content": "no"})]
    )
    assert batch.results[0].status == "denied"
    assert not (tmp_path / "race.txt").exists()


@pytest.mark.parametrize(
    ("mode", "tool", "side_effect", "allowed", "asks"),
    [
        (PermissionMode.AUTO, "write", ToolSideEffect.WRITE, True, False),
        (PermissionMode.PLAN, "write", ToolSideEffect.WRITE, False, False),
        (PermissionMode.PLAN, "read", ToolSideEffect.READ, True, False),
        (PermissionMode.ASK, "read", ToolSideEffect.READ, True, False),
        (PermissionMode.ASK, "write", ToolSideEffect.WRITE, True, True),
        (PermissionMode.ACCEPT_EDITS, "edit", ToolSideEffect.WRITE, True, False),
        (PermissionMode.ACCEPT_EDITS, "bash", ToolSideEffect.WRITE, True, True),
    ],
)
def test_tighten_for_mode_matrix(
    mode: PermissionMode,
    tool: str,
    side_effect: ToolSideEffect,
    allowed: bool,
    asks: bool,
) -> None:
    request = _req(tool, side_effect)
    base = PolicyDecision(allowed=True, reason="base")
    decision = tighten_for_mode(request, base, mode=mode, allowlist=set())
    assert decision.allowed is allowed
    assert (decision.metadata.get(APPROVAL_REQUIRED) is True) is asks

    denied = PolicyDecision(allowed=False, reason="base denied")
    assert tighten_for_mode(request, denied, mode=mode, allowlist={tool}) is denied


@pytest.mark.asyncio
async def test_plan_mode_tells_the_model_to_call_exit_plan_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = _FakeProvider([_text_response("one"), _text_response("two")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    runtime.loop_config = LoopConfig(stream=False)
    runtime.set_permission_mode(PermissionMode.PLAN)
    await runtime.submit_user("plan it")
    assert PLANNING_HINT in str(provider.calls[0]["messages"])

    runtime.set_permission_mode(PermissionMode.AUTO)
    assert runtime.session.context_builder.runtime_state.extra == {}


@pytest.mark.asyncio
async def test_auto_mode_with_trusted_none_prompts_via_ask_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    asked: list[Question] = []

    async def ask(question: Question) -> str:
        asked.append(question)
        return "deny"

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=None,
        interactive=True,
        ask_user=ask,
    )
    assert runtime.permission_mode is PermissionMode.AUTO
    assert runtime.effective_permission_mode == "ask"
    batch = await runtime.session.execute_tool_calls(
        [_call("w-ask", "write", {"path": "asked.txt", "content": "nope"})]
    )
    assert batch.results[0].status == "denied"
    assert len(asked) == 1
    assert [opt.value for opt in asked[0].options] == ["once", "always", "deny"]


@pytest.mark.asyncio
async def test_approval_handler_never_allowlists_mcp_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    seen_options: list[list[str]] = []

    async def ask(question: Question) -> str:
        seen_options.append([opt.value for opt in question.options])
        return "always"

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        interactive=True,
        ask_user=ask,
    )

    async def _noop_mcp(args: BaseModel) -> ToolOutput:
        return ToolOutput(content="mcp ok")

    runtime.session.tools.register(
        ToolDefinition(
            name="mcp__call",
            description="MCP call",
            input_model=_Args,
            handler=_noop_mcp,
            side_effect=ToolSideEffect.NETWORK,
            permission=ToolPermission.NETWORK,
        )
    )
    runtime.set_permission_mode(PermissionMode.ASK)
    batch = await runtime.session.execute_tool_calls([_call("tc-mcp", "mcp__call", {})])
    assert batch.results[0].status == "denied"
    assert seen_options == [["once", "deny"]]


@pytest.mark.asyncio
async def test_exit_plan_mode_approval_restores_previous_mode_and_unblocks_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    target = tmp_path / "file.txt"
    target.write_text("before\n", encoding="utf-8")

    async def approve(_q: Question) -> str:
        return "approve"

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        interactive=True,
        ask_user=approve,
    )
    runtime.set_permission_mode(PermissionMode.ACCEPT_EDITS)
    runtime.set_permission_mode(PermissionMode.PLAN)
    assert runtime.permission_mode is PermissionMode.PLAN
    assert runtime.plan_mode.status is PlanModeStatus.PLANNING
    assert runtime.session.context_builder.runtime_state.plan_mode is True

    blocked = await runtime.session.execute_tool_calls(
        [_call("e1", "edit", {"path": "file.txt", "old": "before", "new": "after"})]
    )
    assert blocked.results[0].status == "denied"

    plan_args = {
        "title": "Plan",
        "summary": "Edit file",
        "steps": ["Edit file.txt"],
        "risks": [],
        "verification": [],
    }
    approved = await runtime.session.execute_tool_calls(
        [_call("p1", "exit_plan_mode", plan_args)]
    )
    assert approved.results[0].status == "ok"
    assert "Plan approved" in approved.results[0].content
    assert runtime.plan_mode.status is PlanModeStatus.APPROVED
    assert runtime.permission_mode is PermissionMode.ACCEPT_EDITS
    assert runtime.session.context_builder.runtime_state.plan_mode is False

    unblocked = await runtime.session.execute_tool_calls(
        [_call("e2", "edit", {"path": "file.txt", "old": "before", "new": "after"})]
    )
    assert unblocked.results[0].status == "ok"
    assert target.read_text(encoding="utf-8") == "after\n"


@pytest.mark.asyncio
async def test_dynamic_effective_mode_replace_record_reset_and_swarm_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake import config

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ws = tmp_path / "ws"
    ws.mkdir()

    runtime = build_app_runtime(
        ws,
        store=FileTapeStore(tmp_path / "sessions"),
        interactive=True,
    )
    assert runtime.effective_permission_mode == "ask"
    assert runtime.get_effective_permission_mode() == "ask"
    config.record_trust(ws, trusted=True)
    assert runtime.effective_permission_mode == "auto"
    assert runtime.get_effective_permission_mode() == "auto"
    config.record_trust(ws, trusted=False)
    assert runtime.effective_permission_mode == "ro"
    config.record_trust(ws, trusted=True)

    runtime.set_permission_mode(PermissionMode.PLAN)
    assert runtime.plan_mode.status is PlanModeStatus.PLANNING
    assert runtime.session.context_builder.runtime_state.plan_mode is True

    fresh = runtime.store.create(cwd=ws, title="Fresh")
    runtime.replace_record(fresh)
    assert runtime.permission_mode is PermissionMode.AUTO
    assert runtime.plan_mode.status is PlanModeStatus.INACTIVE
    assert runtime.session.context_builder.runtime_state.plan_mode is False

    worker_ws = tmp_path / "worker"
    worker_ws.mkdir()
    worker = build_app_runtime(
        worker_ws,
        project_root=ws,
        store=FileTapeStore(tmp_path / "sessions_w"),
        trusted=True,
        interactive=True,
    )
    assert "exit_plan_mode" not in worker.session.tools.names()
