"""C6 — /compose slash command + active-mode injection.

Exercises the command grammar (/compose / /compose <task> / /compose off)
against a stubbed runtime, plus the AgentSession.set_compose_mode
toggle's effect on the system prompt rebuild.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from sake.agent.harness.run_state import RunState
from sake.app.commands.compose import handle_compose


def _make_router(*, compose_active: bool = False, goal: object | None = None) -> object:
    """Build a stub router with a stub runtime that tracks the toggle."""
    runtime = SimpleNamespace()
    runtime.run_state = RunState(compose_active=compose_active)
    runtime.goal = goal
    runtime.refresh_goal_context = MagicMock()
    runtime.set_compose_mode = MagicMock(
        side_effect=lambda enabled: setattr(
            runtime.run_state, "compose_active", enabled
        )
    )
    runtime.session = SimpleNamespace(
        tape=SimpleNamespace(
            events=[],
            append_event=lambda kind, payload=None: runtime.session.tape.events.append(
                {"kind": kind, **(payload or {})}
            ),
        )
    )
    return SimpleNamespace(runtime=runtime, ask_user=AsyncMock())


class TestComposeOn:
    @pytest.mark.asyncio
    async def test_bare_compose_toggles_on(self) -> None:
        router = _make_router(compose_active=False)
        result = await handle_compose(router, [])  # type: ignore[arg-type]
        assert "on" in result.message.lower()
        router.runtime.set_compose_mode.assert_called_once_with(True)
        # No prompt dispatched (the user didn't pass one).
        assert result.prompt is None

    @pytest.mark.asyncio
    async def test_compose_already_on_shows_status(self) -> None:
        router = _make_router(compose_active=True)
        result = await handle_compose(router, [])  # type: ignore[arg-type]
        # Should NOT toggle again (idempotent).
        router.runtime.set_compose_mode.assert_not_called()
        assert "compose mode is on" in result.message.lower()


class TestComposeWithTask:
    @pytest.mark.asyncio
    async def test_with_task_when_off_turns_on_and_dispatches(self) -> None:
        router = _make_router(compose_active=False)
        result = await handle_compose(  # type: ignore[arg-type]
            router, ["write", "a", "feature"]
        )
        router.runtime.set_compose_mode.assert_called_once_with(True)
        assert result.prompt == "write a feature"
        # Tape records the task as part of the activation event.
        events = router.runtime.session.tape.events
        on_events = [e for e in events if e.get("action") == "on"]
        assert on_events[0]["task"] == "write a feature"

    @pytest.mark.asyncio
    async def test_with_task_when_already_on_just_dispatches(self) -> None:
        router = _make_router(compose_active=True)
        result = await handle_compose(  # type: ignore[arg-type]
            router, ["another", "task"]
        )
        router.runtime.set_compose_mode.assert_not_called()
        assert result.prompt == "another task"


class TestComposeOff:
    @pytest.mark.asyncio
    async def test_off_when_on_toggles_off(self) -> None:
        router = _make_router(compose_active=True)
        result = await handle_compose(router, ["off"])  # type: ignore[arg-type]
        router.runtime.set_compose_mode.assert_called_once_with(False)
        assert "off" in result.message.lower()

    @pytest.mark.asyncio
    async def test_off_when_already_off_is_noop(self) -> None:
        router = _make_router(compose_active=False)
        result = await handle_compose(router, ["off"])  # type: ignore[arg-type]
        router.runtime.set_compose_mode.assert_not_called()
        assert "already off" in result.message.lower()


class TestSetComposeMode:
    """The AgentSession.set_compose_mode method."""

    def test_idempotent_no_rebuild_on_same_value(self) -> None:
        from sake.agent.harness.session import AgentSession

        session = AgentSession.__new__(AgentSession)
        session.run_state = RunState()
        session.rebuild_prompt = MagicMock()
        session.skills = []
        session.session = SimpleNamespace(config=SimpleNamespace(system_prompt="x"))
        # Toggle to the same value: no rebuild.
        session.set_compose_mode(False)
        session.rebuild_prompt.assert_not_called()

    def test_toggle_triggers_rebuild_and_assigns(self) -> None:
        from sake.agent.harness.session import AgentSession

        session = AgentSession.__new__(AgentSession)
        session.run_state = RunState()
        rebuild = MagicMock(return_value="NEW PROMPT")
        session.rebuild_prompt = rebuild
        session.skills = []
        session.session = SimpleNamespace(
            config=SimpleNamespace(system_prompt="OLD PROMPT")
        )
        session.set_compose_mode(True)
        rebuild.assert_called_once()
        assert session.run_state.compose_active is True
        assert session.session.config.system_prompt == "NEW PROMPT"

    def test_no_rebuild_when_factory_unset(self) -> None:
        # A bare test session has rebuild_prompt=None — toggling must
        # not crash; the flag still flips for any future rebuild.
        from sake.agent.harness.session import AgentSession

        session = AgentSession.__new__(AgentSession)
        session.run_state = RunState()
        session.rebuild_prompt = None
        session.set_compose_mode(True)
        assert session.run_state.compose_active is True


class TestCoderSystemPromptComposeBlock:
    """The composition root's _capability_system_prompt appends the compose
    block when compose_mode=True."""

    def test_compose_block_absent_when_inactive(self, tmp_path) -> None:
        from sake.app.build import _capability_system_prompt

        prompt = _capability_system_prompt(tmp_path, compose_mode=False, skills=[])
        assert "Compose Agent" not in prompt

    def test_compose_block_appended_when_active(self, tmp_path) -> None:
        from sake.app.build import _capability_system_prompt

        prompt = _capability_system_prompt(tmp_path, compose_mode=True, skills=[])
        # The compose orchestrator framing appears after the regular prompt.
        assert "Compose Agent" in prompt


class TestComposeGoalJudgeCrossFeature:
    """C8: /compose <task> auto-sets a judge goal so the compose
    'verification before completion' clause is enforced, not advisory."""

    @pytest.mark.asyncio
    async def test_compose_with_task_sets_judge_goal(self) -> None:
        from sake.agent.harness import Goal

        router = _make_router(compose_active=False, goal=None)
        result = await handle_compose(  # type: ignore[arg-type]
            router, ["write", "a", "feature"]
        )
        # A judge goal was auto-set with the task + verification suffix.
        goal = router.runtime.goal  # type: ignore[union-attr]
        assert isinstance(goal, Goal)
        assert goal.gate_kind == "judge"
        assert "write a feature" in goal.objective
        assert "verification evidence" in goal.objective
        # The tape records the auto_goal action.
        events = router.runtime.session.tape.events  # type: ignore[union-attr]
        auto_goal_events = [e for e in events if e.get("action") == "auto_goal"]
        assert len(auto_goal_events) == 1
        # The task is still dispatched as the prompt.
        assert result.prompt == "write a feature"

    @pytest.mark.asyncio
    async def test_existing_active_goal_is_not_clobbered(self) -> None:
        from sake.agent.harness import Goal

        existing = Goal(objective="my custom goal", gate_kind="judge", status="active")
        router = _make_router(compose_active=False, goal=existing)
        await handle_compose(router, ["new task"])  # type: ignore[arg-type]
        # The existing goal is preserved — /compose must not overwrite
        # a user-set goal.
        assert router.runtime.goal is existing  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_bare_compose_does_not_set_goal(self) -> None:
        # /compose with no task just toggles mode — no goal to enforce.
        router = _make_router(compose_active=False, goal=None)
        await handle_compose(router, [])  # type: ignore[arg-type]
        assert router.runtime.goal is None  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_compose_off_does_not_set_goal(self) -> None:
        router = _make_router(compose_active=True, goal=None)
        await handle_compose(router, ["off"])  # type: ignore[arg-type]
        assert router.runtime.goal is None  # type: ignore[union-attr]
