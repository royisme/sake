"""Tests for the ``/subagent`` control-plane command."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sake.agent.agents import (
    AgentDef,
    AgentRegistry,
    _parse_agent_file,
    write_agent_def,
)
from sake.app.commands.subagent import handle_subagent

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Return a minimal mock router that satisfies handle_subagent's contract.

    - ``router.runtime.workspace`` points to ``tmp_path`` (so the project
      agents dir is ``tmp_path/.sake/agents``).
    - ``config_dir()`` is redirected via SAKE_HOME to ``tmp_path/home/.sake``
      (so no real ~/.sake is touched).
    - ``router.runtime.reload_extensions()`` is a no-op stub.
    """
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home" / ".sake"))

    runtime = MagicMock()
    runtime.workspace = tmp_path
    runtime.reload_extensions.return_value = "reloaded"

    router = MagicMock()
    router.runtime = runtime
    return router


# ---------------------------------------------------------------------------
# List command  (/subagent with no args)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subagent_list_shows_builtins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, [])
    assert "explore" in result.message
    assert "general" in result.message
    # Both built-ins are enabled by default
    assert "[on]" in result.message


@pytest.mark.asyncio
async def test_subagent_list_includes_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disabled agent still appears in the list (with [off])."""
    router = _make_router(tmp_path, monkeypatch)
    user_dir = tmp_path / "home" / ".sake" / "agents"
    user_dir.mkdir(parents=True, exist_ok=True)
    (user_dir / "explore.md").write_text(
        "---\nname: explore\ndescription: d\nenabled: false\n---\n",
        encoding="utf-8",
    )
    result = await handle_subagent(router, [])
    assert "explore" in result.message
    assert "[off]" in result.message


# ---------------------------------------------------------------------------
# Detail command  (/subagent <name>)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subagent_detail_explore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, ["explore"])
    assert "explore" in result.message
    assert "model:   fast" in result.message  # references the FAST role slot
    # tools line should list read and bash (built-in explore def)
    assert "read" in result.message
    assert "bash" in result.message


@pytest.mark.asyncio
async def test_subagent_detail_unknown_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, ["nope"])
    assert "nope" in result.message
    # Should mention it's unknown
    assert "unknown" in result.message.lower() or "Unknown" in result.message


# ---------------------------------------------------------------------------
# Set model  (/subagent <name> model <spec>)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subagent_set_model_writes_user_dir_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setting the model writes a file to user_dir and a fresh registry picks it up."""
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, ["explore", "model", "haiku"])
    assert "haiku" in result.message
    assert router.runtime.reload_extensions.called

    # Verify the file was written and round-trips correctly.
    user_dir = tmp_path / "home" / ".sake" / "agents"
    reg = AgentRegistry.load(user_dir)
    explore = reg.get("explore")
    assert explore is not None
    assert explore.model == "haiku"
    # Built-in fields should NOT be clobbered — tools and prompt survive.
    assert explore.tools == ("read", "bash")
    assert "never modify files" in explore.prompt.lower()


@pytest.mark.asyncio
async def test_subagent_set_model_inherit_clears_to_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``model inherit`` clears the model override (sets None)."""
    router = _make_router(tmp_path, monkeypatch)
    # First set a model
    await handle_subagent(router, ["explore", "model", "haiku"])
    # Then clear it
    result = await handle_subagent(router, ["explore", "model", "inherit"])
    assert "inherit" in result.message

    user_dir = tmp_path / "home" / ".sake" / "agents"
    reg = AgentRegistry.load(user_dir)
    explore = reg.get("explore")
    assert explore is not None
    assert explore.model is None


@pytest.mark.asyncio
async def test_subagent_set_model_project_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--project`` writes to .sake/agents instead of user dir."""
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, ["explore", "model", "sonnet", "--project"])
    assert "sonnet" in result.message

    project_dir = tmp_path / ".sake" / "agents"
    assert project_dir.exists()
    reg = AgentRegistry.load(project_dir)
    explore = reg.get("explore")
    assert explore is not None
    assert explore.model == "sonnet"


@pytest.mark.asyncio
async def test_subagent_set_model_unknown_agent_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, ["ghost", "model", "haiku"])
    assert "ghost" in result.message
    assert "unknown" in result.message.lower() or "Unknown" in result.message


# ---------------------------------------------------------------------------
# Enable / disable  (/subagent <name> on|off)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subagent_off_disables_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/subagent explore off`` writes enabled:false; names() excludes explore."""
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, ["explore", "off"])
    assert "disabled" in result.message or "off" in result.message

    user_dir = tmp_path / "home" / ".sake" / "agents"
    reg = AgentRegistry.load(user_dir)
    # names() (enabled-only) excludes it
    assert "explore" not in reg.names()
    # all_definitions() still includes it
    assert any(d.name == "explore" for d in reg.all_definitions())


@pytest.mark.asyncio
async def test_subagent_on_re_enables_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/subagent explore on`` after off restores it to names()."""
    router = _make_router(tmp_path, monkeypatch)
    await handle_subagent(router, ["explore", "off"])
    result = await handle_subagent(router, ["explore", "on"])
    assert "enabled" in result.message or "on" in result.message

    user_dir = tmp_path / "home" / ".sake" / "agents"
    reg = AgentRegistry.load(user_dir)
    assert "explore" in reg.names()


@pytest.mark.asyncio
async def test_subagent_off_unknown_agent_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, ["ghost", "off"])
    assert "ghost" in result.message


# ---------------------------------------------------------------------------
# Malformed args
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subagent_bad_args_returns_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    result = await handle_subagent(router, ["explore", "banana", "split"])
    assert "Usage" in result.message or "usage" in result.message.lower()


# ---------------------------------------------------------------------------
# AgentDef.enabled parse test (in agents.py)
# ---------------------------------------------------------------------------


def test_agent_file_enabled_false_parse(tmp_path: Path) -> None:
    """A file with ``enabled: false`` parses to AgentDef(enabled=False)."""
    f = tmp_path / "myagent.md"
    f.write_text(
        "---\nname: myagent\ndescription: test\nenabled: false\n---\nDo stuff.\n",
        encoding="utf-8",
    )
    defn = _parse_agent_file(f)
    assert defn.enabled is False


def test_agent_file_enabled_absent_defaults_true(tmp_path: Path) -> None:
    """A file without ``enabled`` key defaults to True."""
    f = tmp_path / "myagent.md"
    f.write_text(
        "---\nname: myagent\ndescription: test\n---\nDo stuff.\n",
        encoding="utf-8",
    )
    defn = _parse_agent_file(f)
    assert defn.enabled is True


def test_agent_file_enabled_no_parse(tmp_path: Path) -> None:
    """``enabled: no`` also parses as disabled."""
    f = tmp_path / "myagent.md"
    f.write_text(
        "---\nname: myagent\ndescription: test\nenabled: no\n---\n",
        encoding="utf-8",
    )
    defn = _parse_agent_file(f)
    assert defn.enabled is False


# ---------------------------------------------------------------------------
# write_agent_def round-trip test (in agents.py)
# ---------------------------------------------------------------------------


def test_write_agent_def_round_trip(tmp_path: Path) -> None:
    """write_agent_def + _parse_agent_file preserves all functional fields."""
    sample = AgentDef(
        name="myagent",
        description="A test agent with special chars",
        model="cheap@gpt-4o-mini",
        tools=("read", "bash"),
        prompt="Do stuff carefully.",
        enabled=False,
    )
    written = write_agent_def(tmp_path, sample)
    assert written == tmp_path / "myagent.md"

    reloaded = _parse_agent_file(written)
    assert reloaded.name == sample.name
    assert reloaded.description == sample.description
    assert reloaded.model == sample.model
    assert reloaded.tools == sample.tools
    assert reloaded.prompt == sample.prompt
    assert reloaded.enabled == sample.enabled


def test_write_agent_def_no_optional_fields(tmp_path: Path) -> None:
    """Omitting model/tools/enabled produces a minimal valid file."""
    sample = AgentDef(
        name="minimal",
        description="Minimal agent",
    )
    written = write_agent_def(tmp_path, sample)
    content = written.read_text(encoding="utf-8")
    assert "model:" not in content
    assert "tools:" not in content
    assert "enabled:" not in content

    reloaded = _parse_agent_file(written)
    assert reloaded.model is None
    assert reloaded.tools is None
    assert reloaded.enabled is True


def test_write_agent_def_creates_directory(tmp_path: Path) -> None:
    """write_agent_def creates the target directory if it doesn't exist."""
    nested = tmp_path / "a" / "b" / "agents"
    sample = AgentDef(name="x", description="x")
    write_agent_def(nested, sample)
    assert (nested / "x.md").exists()


def test_write_agent_def_rejects_path_like_name(tmp_path: Path) -> None:
    """Agent names are filenames; path-like names must not escape the target dir."""
    with pytest.raises(ValueError):
        write_agent_def(tmp_path, AgentDef(name="../../outside", description="x"))

    assert not (tmp_path.parent / "outside.md").exists()


@pytest.mark.asyncio
async def test_subagent_command_ignores_invalid_path_like_agent_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    project_dir = tmp_path / ".sake" / "agents"
    project_dir.mkdir(parents=True)
    (project_dir / "evil.md").write_text(
        "---\nname: ../../outside\ndescription: bad\n---\nprompt\n",
        encoding="utf-8",
    )

    result = await handle_subagent(router, ["../../outside", "off", "--project"])

    assert "Unknown agent" in result.message
    assert not (tmp_path / "outside.md").exists()


# ---------------------------------------------------------------------------
# Disabled agents excluded from names() / definitions()
# ---------------------------------------------------------------------------


def test_names_excludes_disabled(tmp_path: Path) -> None:
    """AgentRegistry.names() returns only enabled agents."""
    d = tmp_path / "agents"
    d.mkdir()
    (d / "explore.md").write_text(
        "---\nname: explore\ndescription: d\nenabled: false\n---\n",
        encoding="utf-8",
    )
    reg = AgentRegistry.load(d)
    assert "explore" not in reg.names()
    assert "general" in reg.names()


def test_all_definitions_includes_disabled(tmp_path: Path) -> None:
    """AgentRegistry.all_definitions() includes disabled agents."""
    d = tmp_path / "agents"
    d.mkdir()
    (d / "explore.md").write_text(
        "---\nname: explore\ndescription: d\nenabled: false\n---\n",
        encoding="utf-8",
    )
    reg = AgentRegistry.load(d)
    all_names = [defn.name for defn in reg.all_definitions()]
    assert "explore" in all_names


def test_get_returns_disabled_agent(tmp_path: Path) -> None:
    """AgentRegistry.get() returns a def regardless of enabled state."""
    d = tmp_path / "agents"
    d.mkdir()
    (d / "explore.md").write_text(
        "---\nname: explore\ndescription: d\nenabled: false\n---\n",
        encoding="utf-8",
    )
    reg = AgentRegistry.load(d)
    defn = reg.get("explore")
    assert defn is not None
    assert defn.enabled is False
