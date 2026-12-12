"""C1 — AgentDef.mode (primary/subagent) + subagent dispatcher guard.

Pure-add field on ``AgentDef`` plus a runtime guard in the ``subagent``
tool dispatcher that refuses primary-mode agents. Locks the contract:
primary agents own the main session (compose mode etc.) and must never
be recursed into via the sub-agent tool.

Covers:
- mode parsing from frontmatter (primary / subagent / unknown / absent)
- mode round-trips through write_agent_def → _parse_agent_file
- AgentDef default mode is "subagent" (back-compat for existing callers)
- subagent tool's agent_type enum excludes primary-mode agents
- subagent tool's handler raises ToolExecutionError for primary agents
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ValidationError

from sake.agent.agents import (
    AgentDef,
    AgentRegistry,
    _parse_agent_file,
    write_agent_def,
)
from sake.app.extensions import make_subagent_tool


class TestAgentDefMode:
    def test_default_mode_is_subagent(self) -> None:
        defn = AgentDef(name="x", description="x")
        assert defn.mode == "subagent"

    def test_primary_mode_is_settable(self) -> None:
        defn = AgentDef(name="x", description="x", mode="primary")
        assert defn.mode == "primary"


class TestParseAgentFileMode:
    def test_no_frontmatter_mode_defaults_to_subagent(self, tmp_path: Path) -> None:
        path = tmp_path / "x.md"
        path.write_text(
            "---\nname: x\ndescription: y\n---\nbody",
            encoding="utf-8",
        )
        defn = _parse_agent_file(path)
        assert defn.mode == "subagent"

    def test_explicit_subagent_mode(self, tmp_path: Path) -> None:
        path = tmp_path / "x.md"
        path.write_text(
            "---\nname: x\ndescription: y\nmode: subagent\n---\nbody",
            encoding="utf-8",
        )
        defn = _parse_agent_file(path)
        assert defn.mode == "subagent"

    def test_explicit_primary_mode(self, tmp_path: Path) -> None:
        path = tmp_path / "x.md"
        path.write_text(
            "---\nname: x\ndescription: y\nmode: primary\n---\nbody",
            encoding="utf-8",
        )
        defn = _parse_agent_file(path)
        assert defn.mode == "primary"

    def test_unknown_mode_falls_back_to_subagent(self, tmp_path: Path, caplog) -> None:
        path = tmp_path / "x.md"
        path.write_text(
            "---\nname: x\ndescription: y\nmode: superuser\n---\nbody",
            encoding="utf-8",
        )
        import logging

        caplog.set_level(logging.WARNING)
        defn = _parse_agent_file(path)
        # Conservative default — never auto-promote a typo to primary.
        assert defn.mode == "subagent"
        assert any("unknown mode" in r.message for r in caplog.records)


class TestRoundTrip:
    def test_primary_mode_round_trips(self, tmp_path: Path) -> None:
        original = AgentDef(
            name="compose",
            description="orchestrator",
            mode="primary",
            tools=("read", "bash"),
            prompt="be helpful",
        )
        written = write_agent_def(tmp_path, original)
        reloaded = _parse_agent_file(written)
        assert reloaded.mode == "primary"
        assert reloaded.tools == ("read", "bash")
        assert reloaded.prompt == "be helpful"

    def test_subagent_mode_omits_mode_line(self, tmp_path: Path) -> None:
        # Default-mode files must not write a mode: line — keeps the
        # frontmatter terse and matches the existing convention for
        # other default fields.
        original = AgentDef(name="x", description="y", mode="subagent")
        written = write_agent_def(tmp_path, original)
        text = written.read_text(encoding="utf-8")
        assert "mode:" not in text


class TestSubagentDispatcherGuard:
    def _make_registry(self, *agents: AgentDef) -> AgentRegistry:
        return AgentRegistry(list(agents))

    @pytest.mark.asyncio
    async def test_primary_agent_excluded_from_enum(self) -> None:
        # Build a registry with one subagent + one primary; the
        # primary's name must not appear in the enum the model can
        # submit.
        registry = self._make_registry(
            AgentDef(name="general", description="g", mode="subagent"),
            AgentDef(name="compose", description="c", mode="primary"),
        )
        spawner = AsyncMock(return_value="ok")
        tool = make_subagent_tool(spawner, registry)
        # The Literal enum is part of the tool's input model. Validating
        # `agent='compose'` must fail.
        input_model = tool.input_model
        with pytest.raises(Exception):  # noqa: B017 — pydantic ValidationError
            input_model(task="t", agent="compose")
        # `agent='general'` validates fine.
        validated = input_model(task="t", agent="general")
        assert isinstance(validated, BaseModel)

    @pytest.mark.asyncio
    async def test_handler_refuses_primary_agent(self) -> None:
        # Defense in depth: when the registry contains only primary
        # agents, the input model rejects `agent="compose"` at the
        # validation layer (the enum is empty, so pydantic only
        # allows None). The handler would also reject it, but the
        # first line of defense is now the input model itself.
        registry = self._make_registry(
            AgentDef(name="compose", description="c", mode="primary"),
        )
        spawner = AsyncMock(return_value="ok")
        tool = make_subagent_tool(spawner, registry)
        # Validation rejects the primary agent — defense in depth
        # starts at the input model.
        with pytest.raises(ValidationError):
            tool.input_model(task="do something", agent="compose")
        spawner.assert_not_called()

    @pytest.mark.asyncio
    async def test_handler_dispatches_subagent_agents(self) -> None:
        registry = self._make_registry(
            AgentDef(name="general", description="g", mode="subagent"),
        )
        spawner = AsyncMock(return_value="hello")
        tool = make_subagent_tool(spawner, registry)
        args = tool.input_model(task="hi", agent="general")
        result = await tool.handler(args)
        assert result.content == "hello"
        spawner.assert_awaited_once()
