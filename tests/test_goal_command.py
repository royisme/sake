"""G4 — /goal command UX (judge default, --shell opt-in, --no-gate, dispatch).

Exercises the new /goal grammar against a stubbed runtime. The judge
default is the headline: setting a goal no longer asks the user for a
shell gate; it sets gate_kind='judge' and dispatches the objective as
the user prompt (mirrors MiMo's $ARGUMENTS template).

Covers:
- /goal (no args) renders status for each gate_kind.
- /goal <text> → judge gate, returns prompt=objective.
- /goal --no-gate <text> → gate_kind='none', returns prompt.
- /goal --shell <text> with proposed+accepted gate → shell gate + prompt.
- /goal --shell <text> declined → falls back to no-gate.
- /goal reset == /goal clear (MiMo alias).
- /goal complete on a judge goal → explains automatic completion.
- /goal complete on a shell goal → runs the gate.
- Setting a goal always dispatches prompt (so the agent starts immediately).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sake.agent.harness import Goal
from sake.agent.harness.run_state import RunState
from sake.app.commands.goal import _render_goal_status, handle_goal


def _make_router(
    *,
    goal: Goal | None = None,
    propose_gate_return: str | None = None,
    ask_user_return: str = "accept",
    gate_result: tuple[bool, str] = (True, ""),
) -> object:
    """Build a stub router with a stub runtime."""
    runtime = SimpleNamespace()
    runtime.run_state = RunState()
    runtime.goal = goal
    runtime.refresh_goal_context = lambda: None
    runtime.propose_gate = AsyncMock(return_value=propose_gate_return)
    runtime.check_goal_gate = AsyncMock(return_value=gate_result)
    # The tape is a SimpleNamespace that records events.
    runtime.session = SimpleNamespace(
        tape=SimpleNamespace(
            events=[],
            append_event=lambda kind, payload=None: runtime.session.tape.events.append(
                {"kind": kind, **(payload or {})}
            ),
        )
    )
    ask_user = AsyncMock(return_value=ask_user_return)
    router = SimpleNamespace(runtime=runtime, ask_user=ask_user)
    return router


class TestRenderGoalStatus:
    def test_no_goal(self) -> None:
        assert _render_goal_status(None) == "No active goal."

    def test_judge_goal(self) -> None:
        goal = Goal(objective="write foo.txt", gate_kind="judge", react=2)
        text = _render_goal_status(goal)
        assert "judge" in text
        assert "write foo.txt" in text
        assert "judge re-entries: 2" in text

    def test_shell_goal_with_gate(self) -> None:
        goal = Goal(objective="x", gate_kind="shell", shell_gate="pytest -q")
        text = _render_goal_status(goal)
        assert "shell" in text
        assert "pytest -q" in text

    def test_none_goal(self) -> None:
        goal = Goal(objective="x", gate_kind="none")
        text = _render_goal_status(goal)
        assert "none" in text
        assert "judge re-entries" not in text


class TestSetDefaultsToJudge:
    @pytest.mark.asyncio
    async def test_bare_set_uses_judge_gate_and_dispatches_prompt(self) -> None:
        router = _make_router()
        result = await handle_goal(router, ["write", "foo.txt"])  # type: ignore[arg-type]
        assert result.prompt == "write foo.txt"
        assert router.runtime.goal.gate_kind == "judge"  # type: ignore[union-attr]
        assert router.runtime.goal.objective == "write foo.txt"  # type: ignore[union-attr]
        assert router.runtime.goal.react == 0  # type: ignore[union-attr]
        # No AskUser round-trip for the default path.
        router.ask_user.assert_not_called()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_no_gate_flag_sets_none_kind(self) -> None:
        router = _make_router()
        result = await handle_goal(  # type: ignore[arg-type]
            router, ["--no-gate", "do", "the", "thing"]
        )
        assert result.prompt == "do the thing"
        assert router.runtime.goal.gate_kind == "none"  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_set_records_tape_event_with_gate_kind(self) -> None:
        router = _make_router()
        await handle_goal(router, ["my goal"])  # type: ignore[arg-type]
        events = router.runtime.session.tape.events  # type: ignore[union-attr]
        set_events = [e for e in events if e.get("action") == "set"]
        assert len(set_events) == 1
        assert set_events[0]["gate_kind"] == "judge"


class TestShellFlag:
    @pytest.mark.asyncio
    async def test_shell_flag_with_accepted_gate(self) -> None:
        router = _make_router(propose_gate_return="pytest -q", ask_user_return="accept")
        result = await handle_goal(  # type: ignore[arg-type]
            router, ["--shell", "make", "tests", "pass"]
        )
        assert router.runtime.goal.gate_kind == "shell"  # type: ignore[union-attr]
        assert router.runtime.goal.shell_gate == "pytest -q"  # type: ignore[union-attr]
        # Still dispatches the objective as prompt.
        assert result.prompt == "make tests pass"

    @pytest.mark.asyncio
    async def test_shell_flag_declined_falls_back_to_no_gate(self) -> None:
        # Pre-G4 the declined path set gate='' (none). G4 keeps the
        # same outcome (no-gate) so the agent still moves forward.
        router = _make_router(propose_gate_return="some-cmd", ask_user_return="nogate")
        result = await handle_goal(  # type: ignore[arg-type]
            router, ["--shell", "objective"]
        )
        assert router.runtime.goal.gate_kind == "none"  # type: ignore[union-attr]
        assert router.runtime.goal.shell_gate == ""  # type: ignore[union-attr]
        assert result.prompt == "objective"

    @pytest.mark.asyncio
    async def test_shell_flag_no_gate_derivable_asks_user(self) -> None:
        router = _make_router(propose_gate_return=None, ask_user_return="nogate")
        await handle_goal(router, ["--shell", "vague task"])  # type: ignore[arg-type]
        assert router.runtime.goal.gate_kind == "none"  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_shell_flag_cancel_does_not_set_goal(self) -> None:
        router = _make_router(propose_gate_return="cmd", ask_user_return="cancel")
        # Pre-existing goal from the stub setup is None here.
        result = await handle_goal(router, ["--shell", "x"])  # type: ignore[arg-type]
        assert "not set" in result.message.lower()
        assert router.runtime.goal is None  # type: ignore[union-attr]


class TestClearResetAlias:
    @pytest.mark.asyncio
    async def test_clear_removes_goal(self) -> None:
        router = _make_router(goal=Goal(objective="x", gate_kind="judge"))
        result = await handle_goal(router, ["clear"])  # type: ignore[arg-type]
        assert "cleared" in result.message.lower()
        assert router.runtime.goal is None  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_reset_is_alias_for_clear(self) -> None:
        router = _make_router(goal=Goal(objective="x", gate_kind="judge"))
        result = await handle_goal(router, ["reset"])  # type: ignore[arg-type]
        assert "cleared" in result.message.lower()
        assert router.runtime.goal is None  # type: ignore[union-attr]


class TestComplete:
    @pytest.mark.asyncio
    async def test_complete_judge_goal_explains_automatic(self) -> None:
        router = _make_router(goal=Goal(objective="x", gate_kind="judge"))
        result = await handle_goal(router, ["complete"])  # type: ignore[arg-type]
        assert (
            "automatic" in result.message.lower() or "judge" in result.message.lower()
        )
        # The goal is NOT cleared — judge goals complete at stop time.
        assert router.runtime.goal is not None  # type: ignore[union-attr]
        # The gate is NOT run.
        router.runtime.check_goal_gate.assert_not_called()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_complete_no_gate_goal_marks_complete(self) -> None:
        router = _make_router(goal=Goal(objective="x", gate_kind="none"))
        result = await handle_goal(router, ["complete"])  # type: ignore[arg-type]
        assert "complete" in result.message.lower()
        assert router.runtime.goal.status == "complete"  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_complete_shell_goal_runs_gate(self) -> None:
        router = _make_router(
            goal=Goal(objective="x", gate_kind="shell", shell_gate="pytest -q"),
            gate_result=(True, "all passed"),
        )
        result = await handle_goal(router, ["complete"])  # type: ignore[arg-type]
        router.runtime.check_goal_gate.assert_awaited_once()  # type: ignore[attr-defined]
        assert "passed" in result.message.lower()
        assert router.runtime.goal.status == "complete"  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_complete_shell_gate_failed_keeps_goal_active(self) -> None:
        router = _make_router(
            goal=Goal(objective="x", gate_kind="shell", shell_gate="pytest -q"),
            gate_result=(False, "1 test failed"),
        )
        result = await handle_goal(router, ["complete"])  # type: ignore[arg-type]
        assert "failed" in result.message.lower()
        assert router.runtime.goal.status == "active"  # type: ignore[union-attr]


class TestNoGoalGuards:
    @pytest.mark.asyncio
    async def test_complete_with_no_goal(self) -> None:
        router = _make_router(goal=None)
        result = await handle_goal(router, ["complete"])  # type: ignore[arg-type]
        assert "no active goal" in result.message.lower()

    @pytest.mark.asyncio
    async def test_pause_with_no_goal(self) -> None:
        router = _make_router(goal=None)
        result = await handle_goal(router, ["pause"])  # type: ignore[arg-type]
        assert "no active goal" in result.message.lower()
