"""A-P6 — Context-projection knob for sub-agents.

Covers:
- ``subagent_context_preamble`` ``tail_turns`` parameter (truncation vs. full)
- ``run_subagent`` branches: fresh / partial / forked context seeding
- ``AgentDef.context`` defaults and built-in values
- ``_parse_agent_file`` / ``write_agent_def`` round-trip for ``context``
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sake.agent.agents import (
    AgentDef,
    AgentRegistry,
    _parse_agent_file,
    write_agent_def,
)
from sake.agent.harness.subagents import (
    _SUBAGENT_TAIL_TURNS,
    subagent_context_preamble,
)
from sake.agent.loop import LoopResult, LoopStatus
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_owner(tape: InMemoryTape) -> Any:
    """Return a minimal fake SubagentHost backed by a real InMemoryTape."""
    session = SimpleNamespace(tape=tape)
    return SimpleNamespace(
        session=session,
        goal=None,
        provider=None,  # unused by preamble
    )


def _add_turns(tape: InMemoryTape, n_pairs: int) -> None:
    """Append n_pairs of USER + ASSISTANT (text-only) turns."""
    for i in range(n_pairs):
        tape.append_user(f"user turn {i}")
        tape.append(
            TapeEntryKind.ASSISTANT,
            {"message": {"content": f"assistant turn {i}"}},
        )


# ---------------------------------------------------------------------------
# subagent_context_preamble — tail_turns parameter
# ---------------------------------------------------------------------------


class TestSubagentContextPreamble:
    def test_fewer_than_two_entries_returns_empty(self) -> None:
        tape = InMemoryTape()
        tape.append_user("only one")
        owner = _make_owner(tape)
        assert subagent_context_preamble(owner) == ""

    def test_tail_turns_4_truncates_to_last_4(self) -> None:
        tape = InMemoryTape()
        _add_turns(tape, 6)  # 12 provider entries (6 user + 6 assistant)
        owner = _make_owner(tape)

        preamble = subagent_context_preamble(owner, tail_turns=4)
        lines = preamble.splitlines()
        # Header + 4 context lines
        assert lines[0] == "[Context from the parent session — recent turns:]"
        context_lines = lines[1:]
        assert len(context_lines) == 4
        # Last 4 entries: turns 4+5 (user+assistant each)
        assert "user turn 4" in context_lines[0]
        assert "assistant turn 4" in context_lines[1]
        assert "user turn 5" in context_lines[2]
        assert "assistant turn 5" in context_lines[3]

    def test_tail_turns_none_includes_all_turns(self) -> None:
        tape = InMemoryTape()
        _add_turns(tape, 6)  # 12 provider entries
        owner = _make_owner(tape)

        preamble = subagent_context_preamble(owner, tail_turns=None)
        lines = preamble.splitlines()
        # Header + all 12 lines
        assert lines[0] == "[Context from the parent session — recent turns:]"
        context_lines = lines[1:]
        assert len(context_lines) == 12

    def test_default_tail_turns_matches_constant(self) -> None:
        """Default behaviour (4 turns) is unchanged."""
        tape = InMemoryTape()
        _add_turns(tape, 8)  # 16 entries
        owner = _make_owner(tape)

        default_preamble = subagent_context_preamble(owner)
        explicit_preamble = subagent_context_preamble(
            owner, tail_turns=_SUBAGENT_TAIL_TURNS
        )
        assert default_preamble == explicit_preamble

    def test_fewer_than_two_guard_with_tail_turns_none(self) -> None:
        tape = InMemoryTape()
        tape.append_user("solo")
        owner = _make_owner(tape)
        assert subagent_context_preamble(owner, tail_turns=None) == ""


# ---------------------------------------------------------------------------
# run_subagent — context projection branches
# ---------------------------------------------------------------------------


def _make_loop_result(text: str = "done") -> LoopResult:
    return LoopResult(
        status=LoopStatus.COMPLETED,
        steps=[],
        assistant_text=text,
    )


class TestRunSubagentContextProjection:
    """Verify that run_subagent seeds the fork tape correctly per context mode."""

    def _setup_runtime(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_pairs: int
    ) -> Any:
        """Build a runtime with a fake provider and n_pairs of parent turns."""
        from sake.app.build import build_app_runtime
        from sake.provider.types.provider_config import ProviderConfig
        from sake.session import FileTapeStore

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        runtime = build_app_runtime(
            tmp_path, store=FileTapeStore(tmp_path / "sessions")
        )
        for i in range(n_pairs):
            runtime.session.tape.append_user(f"user {i}")
            runtime.session.tape.append(
                TapeEntryKind.ASSISTANT,
                {"message": {"content": f"assistant {i}"}},
            )
        # provider lives on AgentSession, not on RuntimeSession
        runtime.provider = SimpleNamespace(
            config=ProviderConfig(),
            request_options=lambda **_: {},
        )
        runtime.role_models = {}
        runtime.profile = None
        runtime.model = None
        runtime.client_for_profile_fn = None
        return runtime

    def _install_spy(
        self, monkeypatch: pytest.MonkeyPatch, result_text: str
    ) -> list[list[Any]]:
        """Monkeypatch AgentLoop to capture fork-tape entries before run()."""
        from sake.agent.harness import subagents as _subagents_mod

        captured: list[list[Any]] = []
        original_init = _subagents_mod.AgentLoop.__init__

        def spy_init(self: Any, *args: Any, **kwargs: Any) -> None:
            original_init(self, *args, **kwargs)
            captured.append(list(self.runtime.tape.entries))

        monkeypatch.setattr(_subagents_mod.AgentLoop, "__init__", spy_init)
        monkeypatch.setattr(
            _subagents_mod.AgentLoop,
            "run",
            AsyncMock(return_value=_make_loop_result(result_text)),
        )
        return captured

    @pytest.mark.asyncio
    async def test_fresh_seeds_only_task(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """fresh → the fork tape contains only the task (no preamble entry)."""
        from sake.agent.tools import ToolRegistry

        runtime = self._setup_runtime(tmp_path, monkeypatch, n_pairs=4)
        captured = self._install_spy(monkeypatch, "fresh result")

        await runtime._run_subagent("my task", ToolRegistry(), None, context="fresh")

        assert captured, "AgentLoop.__init__ was never called"
        user_entries = [e for e in captured[0] if e.kind == TapeEntryKind.USER]
        assert len(user_entries) == 1
        assert user_entries[0].payload["content"] == "my task"

    @pytest.mark.asyncio
    async def test_partial_adds_preamble_then_task(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """partial → preamble user entry precedes the task entry in the fork."""
        from sake.agent.tools import ToolRegistry

        runtime = self._setup_runtime(tmp_path, monkeypatch, n_pairs=4)
        captured = self._install_spy(monkeypatch, "partial result")

        await runtime._run_subagent("my task", ToolRegistry(), None, context="partial")

        assert captured
        user_entries = [e for e in captured[0] if e.kind == TapeEntryKind.USER]
        assert len(user_entries) == 2
        assert "[Context from the parent session" in user_entries[0].payload["content"]
        assert user_entries[1].payload["content"] == "my task"

    @pytest.mark.asyncio
    async def test_forked_preamble_includes_all_turns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """forked → preamble includes turns beyond the last 4."""
        from sake.agent.tools import ToolRegistry

        # 6 pairs → 12 lines; partial would only include the last 4
        runtime = self._setup_runtime(tmp_path, monkeypatch, n_pairs=6)
        captured = self._install_spy(monkeypatch, "forked result")

        await runtime._run_subagent("my task", ToolRegistry(), None, context="forked")

        assert captured
        user_entries = [e for e in captured[0] if e.kind == TapeEntryKind.USER]
        assert len(user_entries) == 2  # preamble + task
        preamble_text = user_entries[0].payload["content"]
        # forked: all 12 context lines (6 user + 6 assistant) in preamble
        assert "user 0" in preamble_text  # first turn is included
        assert "user 5" in preamble_text  # last turn is included
        assert user_entries[1].payload["content"] == "my task"


# ---------------------------------------------------------------------------
# AgentDef.context defaults and built-ins
# ---------------------------------------------------------------------------


class TestAgentDefContextDefaults:
    def test_default_context_is_partial(self) -> None:
        defn = AgentDef(name="x", description="x")
        assert defn.context == "partial"

    def test_explore_builtin_is_fresh(self) -> None:
        reg = AgentRegistry.load()
        explore = reg.get("explore")
        assert explore is not None
        assert explore.context == "fresh"

    def test_general_builtin_is_partial(self) -> None:
        reg = AgentRegistry.load()
        general = reg.get("general")
        assert general is not None
        assert general.context == "partial"


# ---------------------------------------------------------------------------
# _parse_agent_file / write_agent_def round-trip
# ---------------------------------------------------------------------------


class TestContextFrontmatterRoundTrip:
    def test_forked_round_trips(self, tmp_path: Path) -> None:
        original = AgentDef(
            name="advisor",
            description="advisor agent",
            context="forked",
        )
        written = write_agent_def(tmp_path, original)
        reloaded = _parse_agent_file(written)
        assert reloaded.context == "forked"

    def test_fresh_round_trips(self, tmp_path: Path) -> None:
        original = AgentDef(name="searcher", description="a searcher", context="fresh")
        written = write_agent_def(tmp_path, original)
        reloaded = _parse_agent_file(written)
        assert reloaded.context == "fresh"

    def test_partial_context_omitted_from_written_file(self, tmp_path: Path) -> None:
        """Default context must not write a context: line (keep frontmatter terse)."""
        original = AgentDef(name="x", description="y", context="partial")
        written = write_agent_def(tmp_path, original)
        text = written.read_text(encoding="utf-8")
        assert "context:" not in text

    def test_absent_context_in_file_defaults_to_partial(self, tmp_path: Path) -> None:
        path = tmp_path / "x.md"
        path.write_text(
            "---\nname: x\ndescription: d\n---\nbody",
            encoding="utf-8",
        )
        defn = _parse_agent_file(path)
        assert defn.context == "partial"

    def test_unknown_context_falls_back_to_partial_with_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = tmp_path / "x.md"
        path.write_text(
            "---\nname: x\ndescription: d\ncontext: bogus\n---\nbody",
            encoding="utf-8",
        )
        caplog.set_level(logging.WARNING)
        defn = _parse_agent_file(path)
        assert defn.context == "partial"
        assert any("unknown context" in r.message for r in caplog.records)

    def test_explicit_partial_in_file_parses_correctly(self, tmp_path: Path) -> None:
        path = tmp_path / "x.md"
        path.write_text(
            "---\nname: x\ndescription: d\ncontext: partial\n---\nbody",
            encoding="utf-8",
        )
        defn = _parse_agent_file(path)
        assert defn.context == "partial"

    def test_context_case_insensitive(self, tmp_path: Path) -> None:
        path = tmp_path / "x.md"
        path.write_text(
            "---\nname: x\ndescription: d\ncontext: FORKED\n---\nbody",
            encoding="utf-8",
        )
        defn = _parse_agent_file(path)
        assert defn.context == "forked"
