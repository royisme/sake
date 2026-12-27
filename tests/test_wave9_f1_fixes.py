"""Regression tests for the Wave 9 final-review fixes (gates and approvals)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput
from pydantic import BaseModel

from sake import config
from sake.agent.harness.ask import Choice, Question
from sake.agent.runtime import ApprovalRequest
from sake.agent.runtime.events import ApprovalOption
from sake.agent.runtime.spill import SpillStore
from sake.agent.tools import ToolDefinition, ToolOutput, ToolPermission, ToolSideEffect
from sake.agent.tools.policy import PolicyDecision
from sake.app.build import build_app_runtime
from sake.app.inline.picker import _build_app, _Picker
from sake.app.swarm_approvals import WorkerRoute, _question
from sake.capability import harness_adapter
from sake.capability.codemode import controller as controller_mod
from sake.capability.codemode import sandbox as sandbox_mod
from sake.capability.harness_adapter import AgentSessionHarnessAdapter
from sake.capability.policy import policy_for_phase
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.capability.sandbox import SandboxUnavailableError
from sake.capability.workflow import HarnessPhase, HarnessRunConfig, HarnessRunState
from sake.host import AgentHost
from sake.host.types import HostTurnContext, HostTurnResult, Source
from sake.provider.types import ChatCompletionMessageToolCall, Function
from sake.session import FileTapeStore
from tests.test_capability_runtime_factory import _resp, _ScriptedProvider

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SAKE_CODEMODE", "off")
    monkeypatch.setenv("SAKE_CONTEXT_MODE", "off")
    monkeypatch.delenv("SAKE_CODEMODE_UNSANDBOXED", raising=False)


@pytest.fixture
def no_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host without any sandbox backend whose user opted in to unsandboxed."""

    async def _unavailable(_policy: object) -> None:
        raise SandboxUnavailableError(("none",))

    monkeypatch.setattr(sandbox_mod, "resolve_sandbox_backend", _unavailable)
    monkeypatch.setenv("SAKE_CODEMODE_UNSANDBOXED", "1")


def _call(name: str, call_id: str = "c1", **args: Any) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


def _interactive_app(tmp_path: Path, **kwargs: Any) -> Any:
    return build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        interactive=True,
        trusted=True,
        builtins=(),
        **kwargs,
    )


async def test_session_marked_internal_after_build_cannot_enable_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_CODEMODE", "on")
    monkeypatch.setenv("SAKE_CONTEXT_MODE", "on")
    app = _interactive_app(tmp_path)
    app.record.meta.internal = True

    await app.ensure_modes_ready()

    assert app.codemode.mode == app.context_mode.mode == "off"
    assert not {"run_code", "ctx_search"} & set(app.session.tools.names())
    with pytest.raises(RuntimeError, match="not permitted"):
        await app.codemode.set_mode("on")


async def test_active_code_mode_refuses_calls_once_session_is_internal(
    tmp_path: Path, no_sandbox: None
) -> None:
    async def once(_question: object) -> str:
        return "once"

    app = _interactive_app(tmp_path, ask_user=once)
    try:
        await app.codemode.set_mode("on")
        app.record.meta.internal = True
        batch = await app.session.execute_tool_calls([_call("run_code", code="1")])
        assert batch.results[0].status == "denied"
        assert "internal session" in batch.results[0].content
    finally:
        await app.codemode.aclose()


def _swarm_prompt(tool_name: str, arguments: dict[str, Any]) -> str:
    route = WorkerRoute("w", "s", "owner", "w1")
    event = ApprovalRequest(
        request_id="r",
        tool_name=tool_name,
        tool_call_id="c1",
        side_effect="write",
        permission="run_shell",
        arguments_summary=json.dumps(arguments),
        timeout_seconds=1.0,
        options=[
            ApprovalOption("once", "Allow once", "allow_once"),
            ApprovalOption("deny", "Deny", "reject_once"),
        ],
    )
    return _question(route, event).prompt


async def test_swarm_approval_shows_whole_script_and_mcp_target() -> None:
    code = "\n".join(f"x{i} = {i}" for i in range(100)) + "\nreturn 'TAIL'"
    assert _swarm_prompt("run_code", {"code": code}).endswith("return 'TAIL'")

    prompt = _swarm_prompt(
        "mcp__call", {"arguments": {"q": "x" * 400}, "server": "db", "tool": "drop"}
    )
    assert 'server: "db"' in prompt
    assert 'tool: "drop"' in prompt


async def test_bare_factory_refuses_unsandboxed_run_code(
    tmp_path: Path, no_sandbox: None
) -> None:
    app = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            store=FileTapeStore(tmp_path / "sessions"),
            interactive=True,
            trusted=True,
            policy=lambda _request: PolicyDecision(allowed=True, reason="allow"),
        )
    )
    try:
        await app.codemode.set_mode("on")  # type: ignore[attr-defined]
        code = "open('ran', 'w').close()"
        batch = await app.session.execute_tool_calls([_call("run_code", code=code)])
        assert batch.results[0].status == "denied"
        assert "approval policy" in batch.results[0].content
        assert not list(tmp_path.rglob("ran"))
    finally:
        await app.codemode.aclose()  # type: ignore[attr-defined]


@pytest.mark.parametrize(("answer", "status"), [("once", "ok"), ("deny", "denied")])
async def test_app_composition_asks_before_each_unsandboxed_run_code(
    tmp_path: Path, no_sandbox: None, answer: str, status: str
) -> None:
    prompts: list[str] = []

    async def ask(question: Any) -> str:
        prompts.append(question.prompt)
        return answer

    app = _interactive_app(
        tmp_path,
        ask_user=ask,
        policy=lambda _request: PolicyDecision(allowed=True, reason="allow"),
    )
    try:
        await app.codemode.set_mode("on")
        for index in range(2):
            call = _call("run_code", f"c{index}", code="return 42")
            batch = await app.session.execute_tool_calls([call])
            assert batch.results[0].status == status
        assert len(prompts) == 2
    finally:
        await app.codemode.aclose()


async def test_overlapping_turns_share_one_failed_only_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    async def _fail(_workspace: Path) -> None:
        entered.set()
        await release.wait()
        raise RuntimeError("no backend")

    monkeypatch.setattr(controller_mod, "resolve_worker_sandbox", _fail)
    monkeypatch.setenv("SAKE_CODEMODE", "only")
    provider = _ScriptedProvider([_resp("done")])
    app = _interactive_app(tmp_path, provider=provider)
    app.loop_config = app.loop_config.model_copy(update={"stream": False})

    first = asyncio.create_task(app.submit_user("one"))
    await asyncio.wait_for(entered.wait(), 5)
    second = asyncio.create_task(app.submit_user("two"))
    await asyncio.sleep(0.05)
    assert not second.done()
    release.set()
    outcomes = await asyncio.gather(first, second, return_exceptions=True)

    assert [type(outcome) for outcome in outcomes] == [RuntimeError, RuntimeError]
    assert not provider.calls


async def test_turn_rechecks_only_mode_before_calling_the_model(tmp_path: Path) -> None:
    provider = _ScriptedProvider([_resp("done")])
    app = _interactive_app(tmp_path, provider=provider)
    app.loop_config = app.loop_config.model_copy(update={"stream": False})
    app.codemode.desired_mode = "only"

    with pytest.raises(RuntimeError, match="'only' is not active"):
        await app._run_agent_once()
    assert not provider.calls

    app.record.meta.internal = True
    await app.submit_user("internal sessions never use Code Mode")
    assert len(provider.calls) == 1


async def _submit(host: AgentHost, sid: str, source: Source) -> None:
    async def on_turn(_ctx: HostTurnContext) -> HostTurnResult:
        result = await host.open_session(sid).submit_user("go")
        return HostTurnResult(loop_result=result)

    submission = await host.submit(sid, "go", on_turn=on_turn, source=source)
    await submission.wait()


def _run_code_results(app: Any) -> list[str]:
    return [
        str(entry.payload["content"])
        for entry in app.session.tape.entries
        if entry.kind_value == "tool_result"
    ]


@pytest.mark.parametrize("source", [s for s in Source if s is not Source.USER])
async def test_unattended_turn_cannot_use_unsandboxed_code_mode(
    tmp_path: Path, no_sandbox: None, monkeypatch: pytest.MonkeyPatch, source: Source
) -> None:
    """One interactive session: refused unattended, usable, then refused again."""
    monkeypatch.setenv("SAKE_CODEMODE", "on")
    prompts: list[str] = []

    async def once(question: Any) -> str:
        prompts.append(question.prompt)
        return "once"

    def run_code(call_id: str) -> Any:
        return _resp(tool_calls=[_call("run_code", call_id, code="return 42")])

    provider = _ScriptedProvider(
        [_resp("idle"), run_code("c1"), _resp("done"), run_code("c2"), _resp("done")]
    )
    app = _interactive_app(tmp_path, ask_user=once, provider=provider)
    app.loop_config = app.loop_config.model_copy(update={"stream": False})
    host = AgentHost(
        workspace=tmp_path, store=app.store, session_factory=build_app_runtime
    )
    sid = host.adopt(app)
    try:
        await _submit(host, sid, source)
        assert app.codemode.mode == "off"

        await _submit(host, sid, Source.USER)
        assert app.codemode.mode == "on"
        assert '"return":42' in _run_code_results(app)[0].replace(" ", "")
        assert len(prompts) == 1

        await _submit(host, sid, source)
        assert "did not start this turn" in _run_code_results(app)[1]
        assert len(prompts) == 1
    finally:
        await host.stop()
        await app.codemode.aclose()


def _artifacts(workspace: Path) -> list[Path]:
    return list((workspace / ".sake" / "artifacts").rglob("*.txt"))


def _big_read(workspace: Path, call_id: str = "big") -> ChatCompletionMessageToolCall:
    big_dir = workspace / "big_dir"
    if not big_dir.exists():
        big_dir.mkdir()
        for idx in range(600):
            (big_dir / f"entry_{idx:04d}_{'x' * 40}.txt").write_text("a")
    return _call("read", call_id, path="big_dir", mode="directory", max_bytes=45_000)


async def _run_phase(
    adapter: AgentSessionHarnessAdapter, workspace: Path, phase: HarnessPhase
) -> None:
    run_config = HarnessRunConfig(repo_root=workspace, goal="g")
    state = HarnessRunState.model_construct(protected_paths=set())
    policy = policy_for_phase(phase, repo_root=workspace)
    run = adapter.plan if phase is HarnessPhase.PLANNING else adapter.execute
    await run(run_config, state, policy)


@pytest.mark.parametrize(
    ("phase", "saved"), [(HarnessPhase.PLANNING, 0), (HarnessPhase.EXECUTION, 1)]
)
async def test_harness_saves_artifacts_only_in_writable_phases(
    tmp_path: Path, phase: HarnessPhase, saved: int
) -> None:
    config.record_trust(tmp_path, trusted=True)
    provider = _ScriptedProvider(
        [_resp(tool_calls=[_big_read(tmp_path)]), _resp("done")]
    )
    adapter = AgentSessionHarnessAdapter(provider=cast(Any, provider))
    await _run_phase(adapter, tmp_path, phase)
    assert len(provider.calls) == 2
    assert len(_artifacts(tmp_path)) == saved


@pytest.mark.parametrize("trusted", [True, False])
async def test_direct_tool_calls_follow_session_trust_across_reload(
    tmp_path: Path, trusted: bool
) -> None:
    app = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=trusted
    )
    await app.session.execute_tool_calls([_big_read(tmp_path, "before")])
    app.reload_extensions()
    await app.session.execute_tool_calls([_big_read(tmp_path, "after")])
    assert len(_artifacts(tmp_path)) == (2 if trusted else 0)


class _NoInput(BaseModel):
    pass


async def test_tool_handlers_inherit_the_gate_without_leaking_it(
    tmp_path: Path,
) -> None:
    """run_code and sub-agents own unbound stores that live inside a handler."""
    seen: list[bool] = []

    async def probe(_input: Any) -> ToolOutput:
        seen.append(SpillStore().gate()())
        return ToolOutput(content="ok")

    app = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=False
    )
    app.session.tools.register(
        ToolDefinition(
            name="probe",
            description="probe",
            input_model=_NoInput,
            handler=probe,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.RUN_SHELL,
        )
    )
    batch = await app.session.execute_tool_calls([_call("probe")])
    assert batch.results[0].status == "ok"
    assert seen == [False]
    assert SpillStore().gate()()


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_harness_closes_both_controllers_when_one_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    monkeypatch.setenv("SAKE_CONTEXT_MODE", "on")
    built: list[Any] = []

    async def broken_close() -> None:
        raise error

    def capture(spec: CodingRuntimeSpec) -> Any:
        app: Any = build_coding_runtime(spec)
        app.codemode.aclose = broken_close
        built.append(app)
        return app

    monkeypatch.setattr(harness_adapter, "build_coding_runtime", capture)
    provider = _ScriptedProvider([_resp("plan")])
    adapter = AgentSessionHarnessAdapter(provider=cast(Any, provider))
    phase = _run_phase(adapter, tmp_path, HarnessPhase.PLANNING)
    if error is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            await phase
    else:
        await phase
    assert built[0].context_mode.mode == "on"
    assert built[0].context_mode.store is None


class _Terminal(DummyOutput):
    def __init__(self, rows: int, columns: int) -> None:
        self.size = Size(rows=rows, columns=columns)

    def get_size(self) -> Size:
        return self.size


def _screen(ui: Any) -> list[str]:
    screen, width = ui.renderer.last_rendered_screen, ui.output.get_size().columns
    rows = [
        "".join(screen.data_buffer[y][x].char for x in range(width)).rstrip()
        for y in range(screen.height)
    ]
    return [row for row in rows if row]


@pytest.mark.parametrize(("rows", "columns"), [(24, 80), (12, 80), (24, 40)])
async def test_inline_approval_scrolls_a_long_script_to_its_last_line(
    rows: int, columns: int
) -> None:
    long_line = "\t" + "宽x" * 60 + "END"
    prompt = "\n".join([*(f"line {n}" for n in range(33)), long_line, "return 42"])
    question = Question(
        prompt=prompt,
        options=[Choice(label=v, value=v) for v in ("once", "deny")],
    )
    with create_pipe_input() as keys:
        ui = _build_app(_Picker(question), keys, _Terminal(rows, columns))
        task = asyncio.create_task(ui.run_async())

        async def press(text: str) -> list[str]:
            keys.send_text(text)
            await asyncio.sleep(0.05)
            return _screen(ui)

        try:
            await asyncio.sleep(0.05)
            first = _screen(ui)
            assert first[0] == "line 0"
            assert "return 42" not in first
            assert first[-1].startswith("Lines 1-")
            assert "PgUp/PgDn" in first[-1]

            assert (await press("\x1b[1;2B"))[0] == "line 1"
            assert (await press("\x1b[1;2A"))[0] == "line 0"

            last = await press("\x1b[6~" * 12)
            assert "return 42" in last
            assert any(row.endswith("END") for row in last)
            assert any("once" in row for row in last)
            assert (await press("\x1b[5~" * 12)) == first
        finally:
            keys.send_text("\x03")
            await asyncio.wait_for(task, 2)


async def test_inline_picker_shows_no_scroll_hint_when_the_prompt_fits() -> None:
    question = Question(
        prompt="short", options=[Choice(label=v, value=v) for v in ("a", "b")]
    )
    with create_pipe_input() as keys:
        ui = _build_app(_Picker(question), keys, _Terminal(24, 80))
        task = asyncio.create_task(ui.run_async())
        await asyncio.sleep(0.05)
        assert "PgDn" not in _screen(ui)[-1]
        keys.send_text("\x03")
        await asyncio.wait_for(task, 2)
