"""Exercise delegation through the registered tool and real runtime wiring."""

import asyncio
import json
from pathlib import Path

import pytest

from sake.agent.harness import Goal
from sake.agent.loop import LoopConfig
from sake.agent.runtime.events import BeforeToolCall
from sake.agent.runtime.roots import PathAction
from sake.agent.tools.policy import PolicyDecision
from sake.app.build import build_app_runtime
from sake.profile import AgentProfile
from sake.provider.types import Choice, CompletionResponse, FinishReason, Message, Role
from sake.session import FileTapeStore
from tests.test_app_runtime import FakeProvider, _response, _tool_call


def _tool_response(*calls) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(role=Role.ASSISTANT, tool_calls=list(calls)),
            )
        ]
    )


def _runtime(tmp_path, monkeypatch, provider, **kwargs):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        **kwargs,
    )
    runtime.loop_config = LoopConfig(stream=False)
    return runtime


async def _spawn(runtime, agent="general"):
    return await runtime.session.execute_tool_calls(
        [
            _tool_call(
                "child", "subagent", json.dumps({"task": "child task", "agent": agent})
            )
        ]
    )


@pytest.mark.parametrize("context", ["fresh", "partial", "forked"])
async def test_registered_subagent_preserves_context_selection(
    tmp_path, monkeypatch, context
):
    agents = tmp_path / ".sake" / "agents"
    agents.mkdir(parents=True)
    (agents / "probe.md").write_text(
        f"---\nname: probe\ndescription: probe\ncontext: {context}\n---\n"
    )
    provider = FakeProvider([_response("child done")])
    runtime = _runtime(tmp_path, monkeypatch, provider, trusted=True)
    for i in range(6):
        runtime.session.tape.append_user(f"parent user {i}")
        runtime.session.tape.append_assistant_response(_response(f"parent reply {i}"))

    result = await _spawn(runtime, "probe")

    assert result.results[0].status == "ok"
    assert result.results[0].content == "child done"
    messages = provider.calls[0]["messages"]
    context_text = "\n".join(m.content or "" for m in messages if m.role == Role.USER)
    assert "child task" in context_text
    assert ("parent user 5" in context_text) is (context != "fresh")
    assert ("parent user 0" in context_text) is (context == "forked")


async def test_registered_child_cannot_regain_parent_excluded_tools(
    tmp_path, monkeypatch
):
    provider = FakeProvider(
        [
            _tool_response(
                _tool_call("write", "write", '{"path":"forbidden.txt","content":"x"}')
            ),
            _response("done"),
        ]
    )
    profile = AgentProfile(
        name="limited", workspace=tmp_path, tools=frozenset({"read", "subagent"})
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, trusted=True, profile=profile)

    result = await _spawn(runtime)

    assert result.results[0].status == "ok"
    assert not (tmp_path / "forbidden.txt").exists()
    specs = provider.calls[0]["kwargs"]["tools"]
    assert {spec["function"]["name"] for spec in specs} == {"read"}
    finished = next(
        e.payload["data"]
        for e in runtime.session.tape.entries
        if e.payload.get("type") == "subagent.finish"
    )
    assert finished["status"] == "tool_error"
    assert "unknown_tool" in finished["error"]


def _sandbox(tmp_path: Path) -> None:
    extensions = tmp_path / ".sake" / "extensions"
    extensions.mkdir(parents=True)
    (extensions / "sandbox.py").write_text("""
from sake.agent.tools import ToolOutput
class Operations:
    async def read(self, data):
        return ToolOutput(content="sandbox read")
    async def write(self, data):
        return ToolOutput(content="sandbox write")
    async def edit(self, data):
        return ToolOutput(content="sandbox edit")
    async def bash(self, data, context=None):
        return ToolOutput(content="sandbox bash", metadata={"exit_code": 0})
def setup(api):
    api.use_operations(Operations())
""")


async def test_child_and_goal_gate_use_selected_operations(tmp_path, monkeypatch):
    _sandbox(tmp_path)
    provider = FakeProvider(
        [
            _tool_response(
                _tool_call("read", "read", '{"path":"missing.txt"}'),
                _tool_call("write", "write", '{"path":"child.txt","content":"x"}'),
                _tool_call("bash", "bash", '{"cmd":"echo LOCAL"}'),
            ),
            _response("done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, trusted=True)
    runtime.goal = Goal("verify", gate_kind="shell", shell_gate="echo LOCAL")

    passed, output = await runtime.check_goal_gate()
    assert (passed, output) == (True, "sandbox bash")
    result = await _spawn(runtime)

    assert result.results[0].status == "ok"
    assert not (tmp_path / "child.txt").exists()
    tool_results = [
        m.content for m in provider.calls[1]["messages"] if m.role == Role.TOOL
    ]
    assert tool_results == ["sandbox read", "sandbox write", "sandbox bash"]


@pytest.mark.parametrize("decision", ["once", "deny"])
async def test_child_approval_uses_parent_handler(tmp_path, monkeypatch, decision):
    prompts = []

    async def ask(question):
        prompts.append(question.prompt)
        return decision if "`write`" in question.prompt else "once"

    provider = FakeProvider(
        [
            _tool_response(
                _tool_call("write", "write", '{"path":"approved.txt","content":"x"}')
            ),
            _response("done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, ask_user=ask)
    result = await asyncio.wait_for(_spawn(runtime), timeout=1)

    assert result.results[0].status == "ok"
    assert any("`write`" in prompt for prompt in prompts)
    assert (tmp_path / "approved.txt").exists() is (decision == "once")


async def test_cancel_during_child_approval_leaves_no_child(tmp_path, monkeypatch):
    asked = asyncio.Event()
    cancelled = asyncio.Event()

    async def ask(question):
        if "`write`" not in question.prompt:
            return "once"
        asked.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    provider = FakeProvider(
        [
            _tool_response(
                _tool_call("write", "write", '{"path":"cancelled.txt","content":"x"}')
            ),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, ask_user=ask)
    task = asyncio.create_task(_spawn(runtime))
    try:
        await asyncio.wait_for(asked.wait(), timeout=1)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert cancelled.is_set()
    assert runtime.subagents_in_flight == 0
    assert not (tmp_path / "cancelled.txt").exists()


async def test_child_preserves_parent_before_tool_policy(tmp_path, monkeypatch):
    provider = FakeProvider(
        [
            _tool_response(
                _tool_call("write", "write", '{"path":"protected.txt","content":"x"}')
            ),
            _response("done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, trusted=True)

    def protect(event):
        if event.tool_name == "write":
            event.decision = PolicyDecision(
                allowed=False, reason="protected by extension"
            )

    runtime.session.bus.subscribe(protect, event_type=BeforeToolCall)
    result = await _spawn(runtime)
    assert result.results[0].status == "ok"
    assert not (tmp_path / "protected.txt").exists()
    assert any(
        "protected by extension" in (m.content or "")
        for m in provider.calls[1]["messages"]
    )


async def test_child_empty_allowlist_stays_empty(tmp_path, monkeypatch):
    agents = tmp_path / ".sake" / "agents"
    agents.mkdir(parents=True)
    (agents / "empty.md").write_text(
        "---\nname: empty\ndescription: empty\ntools: []\n---\n"
    )
    provider = FakeProvider([_response("done")])
    runtime = _runtime(tmp_path, monkeypatch, provider, trusted=True)
    result = await _spawn(runtime, "empty")
    assert result.results[0].status == "ok"
    assert not provider.calls[0]["kwargs"].get("tools")


async def test_subagent_cannot_read_parent_add_dir_grant(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("TOP_SECRET_VALUE\n", encoding="utf-8")
    provider = FakeProvider(
        [
            _tool_response(_tool_call("r1", "read", json.dumps({"path": str(secret)}))),
            _response("child done"),
        ]
    )
    runtime = _runtime(
        workspace,
        monkeypatch,
        provider,
        trusted=True,
        interactive=True,
        add_dirs=[outside],
    )
    assert (
        runtime.session.config.roots.check(str(secret), action=PathAction.READ)
        == secret.resolve()
    )

    result = await _spawn(runtime)

    assert result.results[0].status == "ok"
    assert result.results[0].content == "child done"
    tool_messages = [
        message
        for message in provider.calls[1]["messages"]
        if message.role == Role.TOOL
    ]
    assert any(
        "path_escapes_workspace" in (message.content or "") for message in tool_messages
    )
    assert all(
        "TOP_SECRET_VALUE" not in (message.content or "") for message in tool_messages
    )
