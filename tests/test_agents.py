"""Tests for named sub-agent definitions + the subagent tool's agent resolution."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from sake.agent.agents import AgentRegistry, _split_frontmatter
from sake.agent.tools import ToolExecutionError, ToolSideEffect
from sake.app.extensions import make_subagent_tool
from sake.capability.tools import create_core_registry


def test_builtins_present() -> None:
    reg = AgentRegistry.load()
    assert set(reg.names()) >= {"explore", "general"}
    explore = reg.get("explore")
    assert explore is not None
    assert explore.tools == ("read", "bash")  # shell keeps rg/rtk-style search useful
    assert "never modify files" in explore.prompt.lower()
    assert explore.model == "fast"  # references the FAST role slot
    general = reg.get("general")
    assert general is not None and general.tools is None  # full registry


def test_explore_builtin_keeps_shell_but_not_direct_edit_tools(
    tmp_path: Path,
) -> None:
    reg = AgentRegistry.load()
    explore = reg.get("explore")
    assert explore is not None and explore.tools is not None
    registry = create_core_registry(tmp_path)

    filtered = registry.allowed(set(explore.tools))

    assert filtered.names() == ["read", "bash"]
    assert {"write", "edit"}.isdisjoint(filtered.names())
    assert filtered.get("bash").side_effect == ToolSideEffect.WRITE


def test_frontmatter_parse_inline_list_and_quotes() -> None:
    fm, body = _split_frontmatter(
        '---\nname: x\ndescription: "hi there"\n'
        "tools: [read, 'bash']\nmodel: cheap@gpt-4o-mini\n---\nBody line.\n"
    )
    assert fm["name"] == "x"
    assert fm["description"] == "hi there"
    assert fm["tools"] == ["read", "bash"]
    assert fm["model"] == "cheap@gpt-4o-mini"
    assert body.strip() == "Body line."


def test_description_with_quotes_round_trips(tmp_path: Path) -> None:
    # write_agent_def escapes " -> \"; the reader must unescape symmetrically,
    # else embedded quotes come back with a stray backslash.
    from sake.agent.agents import AgentDef, write_agent_def

    d = tmp_path / "agents"
    write_agent_def(d, AgentDef(name="quoter", description='Say "hello" now'))
    reloaded = AgentRegistry.load(d).get("quoter")
    assert reloaded is not None
    assert reloaded.description == 'Say "hello" now'


def test_description_newline_does_not_corrupt_frontmatter(tmp_path: Path) -> None:
    # A stray newline in a description must not break the line-oriented block:
    # the writer collapses it to a space so other fields stay readable.
    from sake.agent.agents import AgentDef, write_agent_def

    d = tmp_path / "agents"
    write_agent_def(
        d, AgentDef(name="multi", description="line one\nline two", prompt="P")
    )
    reloaded = AgentRegistry.load(d).get("multi")
    assert reloaded is not None
    assert reloaded.description == "line one line two"
    assert reloaded.prompt == "P"


def test_no_frontmatter_returns_body_unchanged() -> None:
    fm, body = _split_frontmatter("just a body, no frontmatter")
    assert fm == {}
    assert body == "just a body, no frontmatter"


def test_file_overrides_builtin_and_loads_new(tmp_path: Path) -> None:
    d = tmp_path / "agents"
    d.mkdir()
    (d / "explore.md").write_text(
        "---\nmodel: sonnet\ntools: [read]\n---\nCustom explore prompt.\n",
        encoding="utf-8",
    )
    (d / "docwriter.md").write_text(
        "---\ndescription: edits docs\nmodel: cheap@gpt-4o-mini\n"
        "tools: [read, write, edit]\n---\nYou edit docs.\n",
        encoding="utf-8",
    )
    reg = AgentRegistry.load(d)
    explore = reg.get("explore")
    assert explore is not None
    assert explore.model == "sonnet"  # file overrode the built-in
    assert explore.tools == ("read",)
    assert explore.prompt == "Custom explore prompt."
    dw = reg.get("docwriter")
    assert dw is not None
    assert dw.name == "docwriter"  # name defaulted from filename
    assert dw.tools == ("read", "write", "edit")
    assert dw.model == "cheap@gpt-4o-mini"


def test_project_dir_overrides_user_dir(tmp_path: Path) -> None:
    user = tmp_path / "user"
    proj = tmp_path / "proj"
    user.mkdir()
    proj.mkdir()
    (user / "a.md").write_text("---\nmodel: opus\n---\nu\n", encoding="utf-8")
    (proj / "a.md").write_text("---\nmodel: sonnet\n---\np\n", encoding="utf-8")
    reg = AgentRegistry.load(user, proj)  # later dir wins
    a = reg.get("a")
    assert a is not None and a.model == "sonnet"


@pytest.mark.asyncio
async def test_subagent_tool_resolves_agent_def() -> None:
    calls: list[dict] = []

    async def fake_spawner(task, *, model, tools, prompt, context="partial"):
        calls.append(
            {"model": model, "tools": tools, "prompt": prompt, "context": context}
        )
        return "done"

    tool = make_subagent_tool(fake_spawner, AgentRegistry.load())
    out = await tool.handler(tool.input_model(task="find X", agent="explore"))
    assert out.content == "done"
    assert calls[0]["tools"] == ["read", "bash"]
    assert "never modify files" in calls[0]["prompt"].lower()
    assert calls[0]["model"] == "fast"  # explore references the FAST slot
    assert calls[0]["context"] == "fresh"  # explore uses fresh context projection


@pytest.mark.asyncio
async def test_subagent_tool_model_override_beats_agent_default() -> None:
    calls: list[str | None] = []

    async def fake_spawner(task, *, model, tools, prompt, context="partial"):
        calls.append(model)
        return "ok"

    tool = make_subagent_tool(fake_spawner, AgentRegistry.load())
    await tool.handler(tool.input_model(task="t", agent="explore", model="sonnet"))
    assert calls[0] == "sonnet"


@pytest.mark.asyncio
async def test_subagent_tool_defaults_to_general() -> None:
    calls: list[dict] = []

    async def fake_spawner(task, *, model, tools, prompt, context="partial"):
        calls.append({"tools": tools})
        return "ok"

    tool = make_subagent_tool(fake_spawner, AgentRegistry.load())
    await tool.handler(tool.input_model(task="t"))  # no agent → general
    assert calls[0]["tools"] is None  # general = full sub-registry


@pytest.mark.asyncio
async def test_subagent_tool_default_does_not_bypass_disabled_general(
    tmp_path: Path,
) -> None:
    d = tmp_path / "agents"
    d.mkdir()
    (d / "general.md").write_text(
        "---\nname: general\nenabled: false\n---\n",
        encoding="utf-8",
    )
    calls: list[dict] = []

    async def fake_spawner(task, *, model, tools, prompt, context="partial"):
        calls.append({"tools": tools})
        return "ok"

    tool = make_subagent_tool(fake_spawner, AgentRegistry.load(d))

    with pytest.raises(ToolExecutionError):
        await tool.handler(tool.input_model(task="t"))
    assert calls == []


@pytest.mark.asyncio
async def test_subagent_tool_unknown_agent_errors() -> None:
    async def fake_spawner(task, *, model, tools, prompt, context="partial"):
        return "x"

    tool = make_subagent_tool(fake_spawner, AgentRegistry.load())
    # Schema-level rejection: the Literal enum now catches unknown names at
    # input_model construction time, before the handler is ever called.
    with pytest.raises(ValidationError):
        tool.input_model(task="t", agent="nope")


def test_subagent_input_model_enum_includes_builtin_names() -> None:
    """agent field schema lists all known agent names as an enum/const."""
    tool = make_subagent_tool(lambda *a, **kw: ..., AgentRegistry.load())  # type: ignore[arg-type]
    schema = tool.input_model.model_json_schema()
    agent_prop = schema["properties"]["agent"]
    # Collect all string values reachable under the agent property.
    # Pydantic renders Literal["a","b"] | None as anyOf with enum/const nodes.
    allowed: set[str] = set()
    nodes = [agent_prop]
    while nodes:
        node = nodes.pop()
        if isinstance(node, dict):
            if "enum" in node:
                allowed.update(v for v in node["enum"] if isinstance(v, str))
            if "const" in node and isinstance(node["const"], str):
                allowed.add(node["const"])
            nodes.extend(node.get("anyOf", []))
            nodes.extend(node.get("oneOf", []))
    assert "explore" in allowed
    assert "general" in allowed


def test_subagent_input_model_rejects_unknown_agent() -> None:
    """Pydantic rejects an out-of-enum agent name at model-construction time."""
    tool = make_subagent_tool(lambda *a, **kw: ..., AgentRegistry.load())  # type: ignore[arg-type]
    tool.input_model(task="t", agent="explore")  # valid — must not raise
    with pytest.raises(ValidationError):
        tool.input_model(task="t", agent="nope")


def test_subagent_input_model_reload_reflects_new_agent(tmp_path: Path) -> None:
    """Rebuilding the tool after a /reload picks up newly added agent names."""
    d = tmp_path / "agents"
    d.mkdir()
    reg_before = AgentRegistry.load()
    tool_before = make_subagent_tool(lambda *a, **kw: ..., reg_before)  # type: ignore[arg-type]

    # Add a brand-new agent and reload
    (d / "myagent.md").write_text(
        "---\ndescription: a test agent\n---\nDo stuff.\n",
        encoding="utf-8",
    )
    reg_after = AgentRegistry.load(d)
    tool_after = make_subagent_tool(lambda *a, **kw: ..., reg_after)  # type: ignore[arg-type]

    # "myagent" must not validate on the old tool
    with pytest.raises(ValidationError):
        tool_before.input_model(task="t", agent="myagent")

    # but must be valid on the rebuilt tool
    tool_after.input_model(task="t", agent="myagent")  # must not raise

    # and must appear in the schema
    schema = tool_after.input_model.model_json_schema()
    agent_prop = schema["properties"]["agent"]
    allowed: set[str] = set()
    nodes = [agent_prop]
    while nodes:
        node = nodes.pop()
        if isinstance(node, dict):
            if "enum" in node:
                allowed.update(v for v in node["enum"] if isinstance(v, str))
            if "const" in node and isinstance(node["const"], str):
                allowed.add(node["const"])
            nodes.extend(node.get("anyOf", []))
            nodes.extend(node.get("oneOf", []))
    assert "myagent" in allowed


def test_subagent_input_model_rejects_string_when_all_agents_disabled(
    tmp_path: Path,
) -> None:
    d = tmp_path / "agents"
    d.mkdir()
    (d / "explore.md").write_text(
        "---\nname: explore\nenabled: false\n---\n",
        encoding="utf-8",
    )
    (d / "general.md").write_text(
        "---\nname: general\nenabled: false\n---\n",
        encoding="utf-8",
    )
    tool = make_subagent_tool(lambda *a, **kw: ..., AgentRegistry.load(d))  # type: ignore[arg-type]

    tool.input_model(task="t")  # None is still structurally valid.
    with pytest.raises(ValidationError):
        tool.input_model(task="t", agent="anything")
