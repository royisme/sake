"""Unit and async integration tests for ``sake.capability.runtime_factory``."""

from __future__ import annotations

import ast
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake import config
from sake.agent.harness import Question
from sake.agent.loop import LoopConfig, LoopStatus
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime import CompactPolicy, ToolPolicyRequest
from sake.agent.runtime.compaction import ExtractCompactor
from sake.agent.tools import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.agent.tools.policy import PolicyDecision
from sake.app.build import build_app_runtime
from sake.capability.runtime_factory import (
    CodingRuntimeSpec,
    build_coding_runtime,
    compact_policy_from_prefs,
    load_prompt_pack_fragments,
    resolve_session_record,
)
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

FORBIDDEN_PREFIXES = (
    "sake.host",
    "sake.swarm",
    "sake.app",
    "sake.server",
    "sake.eval",
    "sake.evolve",
)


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


def test_capability_runtime_factory_has_no_upward_imports() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "sake" / "capability"
    for filename in ("runtime_factory.py", "runtime_hooks.py"):
        tree = ast.parse((root / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            else:
                continue
            for mod in names:
                assert not any(
                    mod == p or mod.startswith(f"{p}.") for p in FORBIDDEN_PREFIXES
                ), f"{filename} imports forbidden module {mod}"


def test_load_prompt_pack_fragments_and_compact_policy(tmp_path: Path) -> None:
    assert load_prompt_pack_fragments(tmp_path) == []
    (tmp_path / "soul.md").write_text("  \n", encoding="utf-8")
    assert load_prompt_pack_fragments(tmp_path) == []
    (tmp_path / "soul.md").write_text("  Be concise. \n", encoding="utf-8")
    assert load_prompt_pack_fragments(tmp_path) == ["Be concise."]

    defaults = CompactPolicy()
    assert compact_policy_from_prefs(config.Prefs()) == defaults
    assert config.Prefs().compact_mode is None
    assert compact_policy_from_prefs(config.Prefs()).mode == "sake"
    custom = compact_policy_from_prefs(
        config.Prefs(
            compactor="extract",
            compact_mode="codex",
            compact_at_context_fraction=0.65,
            prune_tool_output=False,
        )
    )
    assert custom == CompactPolicy(
        compactor="extract",
        mode="codex",
        compact_at_context_fraction=0.65,
        prune_tool_output=False,
    )


def test_resolve_session_record_create_latest_and_id(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    first = resolve_session_record(store, tmp_path, profile="default", model="m1")
    second = resolve_session_record(store, tmp_path, continue_latest=True, model="m2")
    assert second.meta.id != first.meta.id or second.meta.model == "m1"
    loaded = resolve_session_record(store, tmp_path, session_id=first.meta.id)
    assert loaded.meta.id == first.meta.id


def test_build_coding_runtime_merges_four_axes_and_config_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "workspace"
    cfg_root = tmp_path / "config_root"
    prof_dir = tmp_path / "profile_dir"
    ws.mkdir()
    cfg_root.mkdir()
    prof_dir.mkdir()
    (prof_dir / "soul.md").write_text("Profile soul", encoding="utf-8")

    config.save_project_prefs(
        cfg_root,
        config.Prefs(
            model="prefs-model",
            role_models={"thinking": "prefs-think"},
            compactor="extract",
            idle_compact_at_tokens=12000,
            max_steps=42,
        ),
    )
    profile = AgentProfile(
        name="reviewer",
        workspace=ws,
        dir=prof_dir,
        tools=frozenset({"read", "custom_ping"}),
        model="profile-model",
        role_models={"thinking": "profile-think"},
    )

    class _PingInput(BaseModel):
        pass

    async def _ping(_a: BaseModel) -> ToolOutput:
        return ToolOutput(content="pong")

    ping_tool = ToolDefinition(
        name="custom_ping",
        description="ping",
        input_model=_PingInput,
        handler=_ping,
        side_effect=ToolSideEffect.NONE,
        permission=ToolPermission.READ_WORKSPACE,
    )

    session = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=ws,
            config_root=cfg_root,
            profile=profile,
            extra_tools=(ping_tool,),
            extra_system_blocks=("Eval rubric: pass all tests.",),
            enable_memory=True,
            max_steps=11,
            model="spec-model",
            role_models={"thinking": "spec-think"},
        )
    )
    assert session.workspace == ws
    assert session.model == "spec-model"
    assert session.role_models == {"thinking": "spec-think"}
    assert session.loop_config.max_steps == 11
    assert isinstance(session.compactor, ExtractCompactor)
    assert session.session.config.idle_compact_at_tokens == 12000
    assert "Profile soul" in session.session.config.system_prompt
    assert "Eval rubric: pass all tests." in session.session.config.system_prompt
    assert set(session.session.tools.names()) == {"read", "custom_ping"}
    assert session.memory_store is not None
    assert session.memory_provider is not None
    assert session._rebuild_judge is not None
    assert session._rebuild_judge(session) is None


def test_build_coding_runtime_internal_record_and_goal_task_rehydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, internal=True)
    record.tape.append_event(
        "task", {"action": "create", "id": "1", "summary": "Verify invariants"}
    )
    record.tape.append_event(
        "goal", {"action": "set", "objective": "tests pass", "gate_kind": "none"}
    )

    session = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            store=store,
            record=record,
            prompt_pack_fragments=("Injected fragment",),
            enable_memory=False,
        )
    )
    assert set(session.session.tools.names()) == {"read"}
    assert "Injected fragment" in session.session.config.system_prompt
    assert session.memory_store is None
    assert session.goal is not None and session.goal.objective == "tests pass"
    assert len(session.tasks.tasks) == 1


@pytest.mark.asyncio
async def test_ui_free_runtime_executes_tools_and_approval_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    asked: list[Question] = []

    async def _ask_allow(question: Question) -> str:
        asked.append(question)
        return "once"

    async def _require_approval(request: ToolPolicyRequest) -> PolicyDecision:
        if request.side_effect == ToolSideEffect.WRITE:
            return PolicyDecision(
                allowed=True,
                reason="needs approval",
                metadata={"approval_required": True},
            )
        return PolicyDecision(allowed=True, reason="read allowed")

    provider = _ScriptedProvider(
        [
            _resp(
                tool_calls=[
                    ChatCompletionMessageToolCall(
                        id="c1",
                        type="function",
                        function=Function(
                            name="write",
                            arguments='{"path": "hello.txt", "content": "world\\n"}',
                        ),
                    )
                ]
            ),
            _resp(
                tool_calls=[
                    ChatCompletionMessageToolCall(
                        id="c2",
                        type="function",
                        function=Function(
                            name="read", arguments='{"path": "hello.txt"}'
                        ),
                    )
                ]
            ),
            _resp(content="Created and verified hello.txt."),
        ]
    )

    session = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            provider=provider,  # type: ignore[arg-type]
            store=FileTapeStore(tmp_path / "sessions"),
            policy=_require_approval,
            ask_user=_ask_allow,
            model="fake-model",
        )
    )
    session.loop_config = LoopConfig(
        max_steps=5, stream=False, provider_retry=RetryConfig(max_attempts=1)
    )
    result = await session.submit_user("write hello.txt and read it")
    assert result.status == LoopStatus.COMPLETED
    assert "Created and verified" in (result.assistant_text or "")
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "world\n"
    assert len(asked) == 1
    assert "write" in asked[0].prompt
    assert session._rebuild_judge is not None
    assert session._rebuild_judge(session) is not None
    assert session.gate_runner is not None
    ok, out = await session.gate_runner("echo gate-ok", tmp_path, 5)
    assert ok is True and "gate-ok" in out


def test_app_runtime_and_coding_runtime_share_core_config_without_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    (tmp_path / "soul.md").write_text("Shared soul", encoding="utf-8")
    config.save_project_prefs(
        tmp_path,
        config.Prefs(
            model="m-shared",
            role_models={"thinking": "m-think"},
            max_steps=33,
            compactor="extract",
        ),
    )
    store = FileTapeStore(tmp_path / "sessions")
    ui_free = build_coding_runtime(
        CodingRuntimeSpec(workspace=tmp_path, store=store, enable_memory=True)
    )
    app_rt = build_app_runtime(tmp_path, store=store, trusted=True)

    assert ui_free.model == app_rt.model == "m-shared"
    assert ui_free.role_models == app_rt.role_models == {"thinking": "m-think"}
    assert ui_free.loop_config.max_steps == app_rt.loop_config.max_steps == 33
    assert ui_free.session.config.compact_policy == app_rt.session.config.compact_policy
    assert ui_free.session.config.system_prompt == app_rt.session.config.system_prompt
    for core_name in ("read", "write", "edit", "bash"):
        assert core_name in ui_free.session.tools.names()
        assert core_name in app_rt.session.tools.names()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trusted", "mode", "persists"),
    [(True, "auto", True), (True, "plan", False), (False, "ro", False)],
)
async def test_read_only_session_spills_bounded_preview_without_writing(
    tmp_path: Path, trusted: bool, mode: str, persists: bool
) -> None:
    from sake.agent.runtime.spill import ARTIFACTS_DIR, SpillStore

    app = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            store=FileTapeStore(tmp_path / "sessions"),
            trusted=trusted,
        )
    )
    app._effective_permission_mode_fn = lambda: mode  # type: ignore[attr-defined]
    await app.ensure_modes_ready()

    preview, ref = await SpillStore().spill(
        tmp_path, "c1", "HEAD" + "x" * 5000 + "TAIL", max_bytes=100
    )

    assert (ref is not None) is persists
    assert (tmp_path / ARTIFACTS_DIR).exists() is persists
    assert preview.startswith("HEAD") and preview.endswith("TAIL")
    assert "output truncated to 100 bytes; full 5008 bytes" in preview
    assert ("not saved" in preview) is not persists


@pytest.mark.asyncio
async def test_harness_phases_refuse_run_code_and_unsandboxed_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime import ToolPolicyRequest
    from sake.agent.tools.types import ToolPermission, ToolSideEffect
    from sake.capability.codemode import sandbox as sandbox_mod
    from sake.capability.harness_adapter import (
        AgentSessionHarnessAdapter,
        _with_execution_rights,
    )
    from sake.capability.policy import policy_for_phase
    from sake.capability.sandbox import SandboxUnavailableError
    from sake.capability.tools.ptc import RunCodeInput
    from sake.capability.workflow import (
        HarnessPhase,
        HarnessRunConfig,
        HarnessRunState,
    )

    request = ToolPolicyRequest(
        tool_name="run_code",
        permission=ToolPermission.RUN_SHELL,
        side_effect=ToolSideEffect.WRITE,
        arguments=RunCodeInput(code="return 1"),
        workspace=tmp_path,
    )
    execution = policy_for_phase(HarnessPhase.EXECUTION, repo_root=tmp_path)
    verification = policy_for_phase(HarnessPhase.VERIFICATION, repo_root=tmp_path)
    assert execution(request).allowed is False
    assert verification(request).allowed is False
    config = HarnessRunConfig(repo_root=tmp_path, goal="g")
    state = HarnessRunState.model_construct(protected_paths=set())
    fix = _with_execution_rights(verification, config, state)
    assert (await fix(request)).allowed is False

    async def _unavailable(_policy: object) -> None:
        raise SandboxUnavailableError(("none",))

    monkeypatch.setattr(sandbox_mod, "resolve_sandbox_backend", _unavailable)
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SAKE_CODEMODE", "only")
    monkeypatch.setenv("SAKE_CODEMODE_UNSANDBOXED", "1")
    adapter = AgentSessionHarnessAdapter(store=FileTapeStore(tmp_path / "sessions"))
    with pytest.raises(RuntimeError, match="interactive session in a trusted"):
        await adapter.execute(config, state, execution)
