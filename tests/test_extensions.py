import asyncio
import gc
import logging
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake import config
from sake.agent.runtime import PromptSuggestion, RuntimeEvent
from sake.agent.tools import ToolExecutionError
from sake.app.build import build_app_runtime
from sake.app.extensions import (
    CommandTemplate,
    ExtensionAPI,
    ExtensionContext,
    ExtensionManager,
    discover_skills,
    load_commands,
    load_skills,
    make_skill_tool,
    skills_menu,
)
from sake.provider.client import ProviderClient, ProviderClientFactory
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
from sake.session import FileTapeStore


def test_expand_substitutes_positional_and_all_arguments() -> None:
    template = CommandTemplate(
        name="review",
        description="",
        body="Review $1 then $2; all: $ARGUMENTS",
    )
    assert template.expand(["a.py", "b.py"]) == "Review a.py then b.py; all: a.py b.py"
    # unset placeholders collapse to empty
    assert CommandTemplate("x", "", "[$1][$3]").expand(["only"]) == "[only][]"


def test_load_commands_reads_frontmatter_and_skips_missing_dir(tmp_path: Path) -> None:
    commands_dir = tmp_path / "commands"
    commands_dir.mkdir()
    (commands_dir / "review.md").write_text(
        "---\ndescription: Review a file\n---\nReview $1.\n",
        encoding="utf-8",
    )
    loaded = load_commands(commands_dir)
    assert loaded["review"].description == "Review a file"
    assert loaded["review"].body == "Review $1."
    assert load_commands(tmp_path / "nope") == {}


def test_extension_manager_loads_module_and_deactivates_old_context(
    tmp_path: Path,
) -> None:
    ext_dir = tmp_path / ".sake" / "extensions"
    ext_dir.mkdir(parents=True)
    (ext_dir / "demo.py").write_text(
        """
from sake.provider.client import ProviderClient

class DemoProvider(ProviderClient):
    async def create_chat_completion(self, messages, model=None, **kwargs):
        raise NotImplementedError
    async def stream_chat_completion(self, messages, model=None, **kwargs):
        if False:
            yield None

def setup(api):
    api.context.storage_dir.joinpath("loaded.txt").write_text(api.context.name)
    api.register_command("hello", "Say $ARGUMENTS", description="Hello")
    api.register_provider("demo_ext_provider", DemoProvider)
""",
        encoding="utf-8",
    )
    manager = ExtensionManager(
        ext_dir,
        workspace=tmp_path,
        runtime_getter=lambda: None,
        session_id_getter=lambda: "session-1",
        trusted=True,
    )

    result = manager.reload()
    old_context = result.contexts[0]

    assert result.commands["hello"].expand(["world"]) == "Say world"
    assert old_context.storage_dir.joinpath("loaded.txt").read_text() == "demo"
    assert ProviderClientFactory.from_config({"provider": "demo_ext_provider"})
    assert result.diagnostics == []

    manager.reload()

    with pytest.raises(RuntimeError):
        old_context.assert_active()


def test_extension_manager_records_failing_extension_diagnostic(
    tmp_path: Path,
) -> None:
    ext_dir = tmp_path / ".sake" / "extensions"
    ext_dir.mkdir(parents=True)
    (ext_dir / "bad.py").write_text(
        "def setup(api):\n    raise RuntimeError('boom')\n",
        encoding="utf-8",
    )
    (ext_dir / "good.py").write_text(
        "def setup(api):\n    api.register_command('ok', 'OK')\n",
        encoding="utf-8",
    )
    manager = ExtensionManager(
        ext_dir,
        workspace=tmp_path,
        runtime_getter=lambda: None,
        session_id_getter=lambda: None,
        trusted=True,
    )

    result = manager.reload()

    assert result.commands["ok"].body == "OK"
    assert result.diagnostics[0].name == "bad"
    assert result.diagnostics[0].error_type == "RuntimeError"


def test_untrusted_workspace_skips_code_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "workspace"
    sentinel = _write_sentinel_extension(workspace)

    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
    )

    assert not sentinel.exists()
    diagnostic = runtime.extension_manager.diagnostics
    assert len(diagnostic) == 1
    assert diagnostic[0].name == "<workspace>"
    assert diagnostic[0].path == workspace / ".sake" / "extensions"
    assert diagnostic[0].error_type == "UntrustedWorkspace"
    assert diagnostic[0].message == "extensions skipped: workspace not trusted"


def test_unseen_workspace_skips_code_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "workspace"
    sentinel = _write_sentinel_extension(workspace)

    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=None,
    )

    assert not sentinel.exists()
    assert [item.error_type for item in runtime.extension_manager.diagnostics] == [
        "UntrustedWorkspace"
    ]


def test_persisted_trust_loads_code_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "workspace"
    sentinel = _write_sentinel_extension(workspace)
    config.record_trust(workspace, trusted=True)

    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=None,
    )

    assert sentinel.read_text(encoding="utf-8") == "loaded"
    assert runtime.extension_manager.diagnostics == []


def test_explicit_trust_loads_code_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "workspace"
    sentinel = _write_sentinel_extension(workspace)

    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
    )

    assert sentinel.read_text(encoding="utf-8") == "loaded"
    assert runtime.extension_manager.diagnostics == []


def test_untrusted_workspace_without_extensions_has_no_diagnostic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "workspace"

    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
    )

    assert runtime.extension_manager.diagnostics == []


def test_untrusted_reload_and_compose_do_not_execute_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "workspace"
    sentinel = _write_sentinel_extension(workspace)

    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
    )
    assert not sentinel.exists()

    runtime.reload_extensions()
    assert not sentinel.exists()
    assert [d.error_type for d in runtime.extension_manager.diagnostics] == [
        "UntrustedWorkspace"
    ]

    runtime.set_compose_mode(True)
    assert not sentinel.exists()


@pytest.mark.asyncio
async def test_compose_mode_preserves_extension_bus_handlers_when_trusted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ext_dir = tmp_path / ".sake" / "extensions"
    ext_dir.mkdir(parents=True)
    (ext_dir / "probe_ext.py").write_text(
        """
from sake.agent.runtime import RuntimeEvent

def setup(api):
    def on_event(event):
        api.context.assert_active()
        event.data["handled"] = True
        return event
    api.on(RuntimeEvent, on_event)
""",
        encoding="utf-8",
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
    )
    initial_context = runtime.extension_manager.contexts[0]

    runtime.set_compose_mode(True)

    assert runtime.extension_manager.contexts[0] is initial_context
    initial_context.assert_active()
    event = await runtime.session.bus.emit(RuntimeEvent(type="probe", data={}))
    assert runtime.session.bus.errors == []
    assert event.data["handled"] is True


@pytest.mark.asyncio
async def test_code_extension_tool_command_and_event_hook_integrate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ext_dir = tmp_path / ".sake" / "extensions"
    ext_dir.mkdir(parents=True)
    (ext_dir / "echo_ext.py").write_text(
        """
from pydantic import BaseModel
from sake.agent.runtime import RuntimeEvent
from sake.agent.tools import ToolDefinition, ToolOutput, ToolPermission, ToolSideEffect

class EchoInput(BaseModel):
    value: str

async def echo(args):
    return ToolOutput(content="ext:" + args.value)

def setup(api):
    api.register_command("extcmd", "extension says $1", description="Extension command")
    api.register_tool(ToolDefinition(
        name="ext_echo",
        description="Extension echo.",
        input_model=EchoInput,
        handler=echo,
        side_effect=ToolSideEffect.NONE,
        permission=ToolPermission.READ_WORKSPACE,
    ))
    def mark(event):
        event.data["extension"] = api.context.session_id
        return event
    api.on(RuntimeEvent, mark)
""",
        encoding="utf-8",
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
    )

    assert runtime.commands["extcmd"].expand(["ok"]) == "extension says ok"
    assert "ext_echo" in runtime.session.tools.names()

    batch = await runtime.session.execute_tool_calls(
        [_tool_call("call_1", "ext_echo", '{"value": "hi"}')],
    )
    assert batch.results[0].content == "ext:hi"

    event = await runtime.session.bus.emit(RuntimeEvent(type="probe", data={}))
    assert event.data["extension"] == runtime.record.meta.id


@pytest.mark.asyncio
async def test_sandbox_extension_can_replace_operations_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ext_dir = tmp_path / ".sake" / "extensions"
    ext_dir.mkdir(parents=True)
    (ext_dir / "sandbox.py").write_text(
        """
from sake.agent.tools import ToolOutput

class FakeSandboxOps:
    async def read(self, input_data):
        return ToolOutput(content="sandbox read " + input_data.path)
    async def write(self, input_data):
        return ToolOutput(content="sandbox write " + input_data.path)
    async def edit(self, input_data):
        return ToolOutput(content="sandbox edit " + input_data.path)
    async def bash(self, input_data, context=None):
        return ToolOutput(
            content="sandbox bash " + input_data.cmd,
            metadata={"exit_code": 0},
        )

def setup(api):
    api.use_operations(FakeSandboxOps())
""",
        encoding="utf-8",
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
    )

    batch = await runtime.session.execute_tool_calls(
        [_tool_call("call_1", "read", '{"path": "file.txt"}')],
    )

    assert batch.results[0].content == "sandbox read file.txt"


def test_skills_menu_carries_descriptions_only_not_bodies(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    (skills_dir / "pdf").mkdir(parents=True)
    (skills_dir / "pdf" / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: Fill PDFs\n---\nLONG BODY INSTRUCTIONS\n",
        encoding="utf-8",
    )
    (skills_dir / "empty").mkdir()  # no SKILL.md → skipped

    skills = load_skills(skills_dir)
    assert len(skills) == 1
    assert skills[0].name == "pdf"

    menu = skills_menu(skills)
    # lazy load: only the scanned description is injected, never the body
    assert "pdf: Fill PDFs" in menu
    assert "LONG BODY INSTRUCTIONS" not in menu
    assert skills_menu([]) == ""


def test_discover_skills_merges_roots_and_drops_disabled(tmp_path: Path) -> None:
    glob = tmp_path / "global"
    local = tmp_path / "local"
    for root, body in ((glob, "GLOBAL"), (local, "LOCAL")):
        (root / "shared").mkdir(parents=True)
        (root / "shared" / "SKILL.md").write_text(
            f"---\nname: shared\ndescription: {body}\n---\nx", encoding="utf-8"
        )
    (glob / "only-global").mkdir(parents=True)
    (glob / "only-global" / "SKILL.md").write_text(
        "---\nname: only-global\ndescription: g\n---\nx", encoding="utf-8"
    )

    # later root (local) wins on the shared name; both uniques survive
    skills = discover_skills([glob, local], disabled=set())
    by_name = {s.name: s.description for s in skills}
    assert by_name == {"shared": "LOCAL", "only-global": "g"}

    # disabled names are dropped entirely
    pruned = discover_skills([glob, local], disabled={"only-global"})
    assert {s.name for s in pruned} == {"shared"}


@pytest.mark.asyncio
async def test_skill_tool_lists_catalog_when_called_with_no_name(
    tmp_path: Path,
) -> None:
    skills_dir = tmp_path / "skills"
    (skills_dir / "pdf").mkdir(parents=True)
    (skills_dir / "pdf" / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: Fill PDFs\n---\nBODY\n", encoding="utf-8"
    )
    tool = make_skill_tool(load_skills(skills_dir))

    # no name → on-demand discovery catalog (descriptions only, never bodies)
    listing = await tool.handler(tool.input_model())
    assert "pdf: Fill PDFs" in listing.content
    assert "BODY" not in listing.content

    # empty skill set still answers gracefully
    empty = make_skill_tool([])
    assert "no skills" in (await empty.handler(empty.input_model())).content.lower()


@pytest.mark.asyncio
async def test_skill_tool_loads_body_on_demand_and_confines_path(
    tmp_path: Path,
) -> None:
    skills_dir = tmp_path / "skills"
    (skills_dir / "pdf").mkdir(parents=True)
    (skills_dir / "pdf" / "SKILL.md").write_text("FULL INSTRUCTIONS", encoding="utf-8")
    tool = make_skill_tool(load_skills(skills_dir))

    output = await tool.handler(tool.input_model(name="pdf"))
    assert output.content == (
        f'<skill name="pdf" base_dir="{(skills_dir / "pdf").resolve()}">\n'
        "FULL INSTRUCTIONS\n</skill>"
    )

    # only discovered names are loadable — traversal / unknown names are rejected
    with pytest.raises(ToolExecutionError):
        await tool.handler(tool.input_model(name="../escape"))
    with pytest.raises(ToolExecutionError):
        await tool.handler(tool.input_model(name="missing"))


@pytest.mark.asyncio
async def test_skill_tool_pages_large_body(tmp_path: Path) -> None:
    # progressive disclosure tier 3: an oversized body loads a window + pointer
    skills_dir = tmp_path / "skills"
    (skills_dir / "big").mkdir(parents=True)
    (skills_dir / "big" / "SKILL.md").write_text("X" * 25_000, encoding="utf-8")
    tool = make_skill_tool(load_skills(skills_dir))

    first = await tool.handler(tool.input_model(name="big"))
    assert "truncated to 20000 of 25000 bytes" in first.content
    assert "offset=20000" in first.content

    rest = await tool.handler(tool.input_model(name="big", offset=20_000))
    assert "truncated" not in rest.content
    assert rest.content.startswith("X")

    end = await tool.handler(tool.input_model(name="big", offset=25_000))
    assert "end of skill big" in end.content


def _write_sentinel_extension(workspace: Path) -> Path:
    extensions_dir = workspace / ".sake" / "extensions"
    extensions_dir.mkdir(parents=True)
    sentinel = workspace / "extension-loaded.txt"
    (extensions_dir / "evil.py").write_text(
        "from pathlib import Path\n\n"
        "def setup(api):\n"
        f"    Path({str(sentinel)!r}).write_text('loaded', encoding='utf-8')\n",
        encoding="utf-8",
    )
    return sentinel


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


class _StubProvider(ProviderClient):
    def __init__(self, text: str = "suggested text") -> None:
        super().__init__({"provider": "openai", "model": "stub-model"})
        self.text = text

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return CompletionResponse(
            choices=[
                Choice(
                    message=Message(role=Role.ASSISTANT, content=self.text),
                    finish_reason=FinishReason.STOP,
                )
            ]
        )

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        if False:
            yield None


@pytest.mark.asyncio
async def test_extension_context_side_query_emit_and_has_listener(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime_holder: dict[str, Any] = {}
    ctx = ExtensionContext(
        name="ctx-test",
        workspace=tmp_path,
        _storage_dir=tmp_path / "state",
        _runtime_getter=lambda: runtime_holder.get("rt"),
        _session_id_getter=lambda: "sess-1",
    )

    assert await ctx.side_query("hello") is None
    assert not ctx.has_listener(PromptSuggestion)
    await ctx.emit(PromptSuggestion("sess-1", 1, "ignored"))
    with pytest.raises(TypeError):
        await ctx.emit(RuntimeEvent(type="forbidden"))

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=_StubProvider("run ruff"),
        trusted=False,
    )
    runtime.role_models["fast"] = "stub-fast"
    runtime_holder["rt"] = runtime

    assert await ctx.side_query("next?") == "run ruff"

    wildcard_unsub = runtime.session.bus.subscribe(lambda _ev: None)
    assert not ctx.has_listener(PromptSuggestion)

    seen: list[PromptSuggestion] = []
    typed_unsub = runtime.session.bus.subscribe(
        seen.append, event_type=PromptSuggestion
    )
    assert ctx.has_listener(PromptSuggestion)

    before_entries = len(runtime.session.tape.entries)
    suggestion = PromptSuggestion("sess-1", 1, "run pytest")
    await ctx.emit(suggestion)
    assert seen == [suggestion]
    assert len(runtime.session.tape.entries) == before_entries

    with pytest.raises(TypeError):
        await ctx.emit(RuntimeEvent(type="still-forbidden"))

    typed_unsub()
    wildcard_unsub()
    assert not ctx.has_listener(PromptSuggestion)

    ctx.deactivate()
    with pytest.raises(RuntimeError):
        await ctx.side_query("x")
    with pytest.raises(RuntimeError):
        await ctx.emit(suggestion)
    with pytest.raises(RuntimeError):
        ctx.has_listener(PromptSuggestion)


@pytest.mark.asyncio
async def test_extension_context_spawn_replaces_cancels_isolates_and_guards_inactive(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR)
    ctx = ExtensionContext(
        name="spawner",
        workspace=tmp_path,
        _storage_dir=tmp_path / "state",
        _runtime_getter=lambda: None,
        _session_id_getter=lambda: "sess-1",
    )

    cancelled: list[str] = []
    finished: list[str] = []

    async def slow(label: str) -> None:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.append(label)
            raise

    async def quick(label: str) -> None:
        await asyncio.sleep(0)
        finished.append(label)

    t1 = ctx.spawn("suggest", slow("first"))
    await asyncio.sleep(0)
    t2 = ctx.spawn("suggest", quick("second"))
    await t2
    await asyncio.gather(t1, return_exceptions=True)

    assert cancelled == ["first"]
    assert finished == ["second"]

    t3 = ctx.spawn("other", slow("third"))
    await asyncio.sleep(0)
    ctx.cancel("other")
    ctx.cancel("other")
    ctx.cancel("nonexistent")
    await asyncio.gather(t3, return_exceptions=True)
    assert "third" in cancelled

    async def boom() -> None:
        raise ValueError("background failure")

    t_err = ctx.spawn("err", boom())
    await asyncio.gather(t_err, return_exceptions=True)
    await asyncio.sleep(0)
    assert any(
        "background failure" in rec.getMessage() and rec.exc_info is not None
        for rec in caplog.records
    )

    t4 = ctx.spawn("a", slow("fourth"))
    t5 = ctx.spawn("b", slow("fifth"))
    await asyncio.sleep(0)
    ctx.deactivate()
    await asyncio.gather(t4, t5, return_exceptions=True)
    assert {"fourth", "fifth"}.issubset(cancelled)

    async def unawaited() -> None:
        await asyncio.sleep(0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(RuntimeError):
            ctx.spawn("late", unawaited())
        gc.collect()
    assert not any("never awaited" in str(w.message) for w in caught)


def test_extension_manager_loads_builtins_when_untrusted_with_lazy_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sentinel = _write_sentinel_extension(workspace)

    captured_contexts: list[ExtensionContext] = []

    def builtin_ok(api: ExtensionAPI) -> None:
        captured_contexts.append(api.context)
        api.register_command("suggest-cmd", "builtin $1", description="Builtin")

    def builtin_bad(_api: ExtensionAPI) -> None:
        raise RuntimeError("builtin failed")

    manager = ExtensionManager(
        workspace / ".sake" / "extensions",
        workspace=workspace,
        runtime_getter=lambda: None,
        session_id_getter=lambda: "sess-1",
        trusted=False,
        builtins=[("prompt_suggest", builtin_ok), ("broken", builtin_bad)],
    )

    result = manager.reload()

    assert not sentinel.exists()
    assert result.commands["suggest-cmd"].expand(["now"]) == "builtin now"
    assert [d.error_type for d in result.diagnostics] == [
        "RuntimeError",
        "UntrustedWorkspace",
    ]
    assert result.diagnostics[0].name == "broken"

    ctx = captured_contexts[0]
    expected_storage = config.project_dir(workspace) / "extensions" / "prompt_suggest"
    assert not expected_storage.exists()
    assert ctx.storage_dir == expected_storage
    assert expected_storage.is_dir()
    assert not (workspace / ".sake" / "extensions" / ".state").exists()


def test_extension_manager_builtins_never_create_workspace_sake_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "clean-repo"
    workspace.mkdir()

    def builtin_only(api: ExtensionAPI) -> None:
        api.register_command("hello", "hi")

    manager = ExtensionManager(
        workspace / ".sake" / "extensions",
        workspace=workspace,
        runtime_getter=lambda: None,
        session_id_getter=lambda: None,
        trusted=False,
        builtins=[("builtin_only", builtin_only)],
    )

    result = manager.reload()

    assert result.diagnostics == []
    assert result.commands["hello"].body == "hi"
    assert not (workspace / ".sake").exists()
