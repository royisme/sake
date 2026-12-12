"""Goal stop-gate behavior against a real runtime bus and tape."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sake.agent.harness import Goal
from sake.agent.harness.run_state import RunState
from sake.agent.harness.session import AgentSession
from sake.agent.judge import Verdict
from sake.agent.runtime import RuntimeSession
from sake.agent.runtime.types import RuntimeConfig
from tests.test_app_runtime import _response


def _verdict_events(session):
    return [
        {"kind": e.payload["type"], **e.payload["data"]}
        for e in session.session.tape.entries
        if e.payload.get("type") == "goal.verdict"
    ]


def _make_session(
    *,
    goal: Goal | None,
    judge: object | None,
    max_goal_react: int = 12,
    has_assistant_turn: bool = True,
) -> AgentSession:
    """Build a thin AgentSession wired for the gate tests."""
    session = AgentSession.__new__(AgentSession)
    session.run_state = RunState()
    config = RuntimeConfig(workspace=".", max_goal_react=max_goal_react)
    session.session = RuntimeSession(config)
    session.session.bus.emitted = []
    session.session.bus.subscribe(session.session.bus.emitted.append)
    session.goal = goal
    session._judge = judge  # type: ignore[assignment]
    session.provider = object()  # truthy, so the gate proceeds
    # Seed the tape with at least one assistant turn so the transcript
    # is non-empty (otherwise the gate short-circuits).
    if has_assistant_turn:
        session.session.tape.append_assistant_response(
            _response("I think we are done.")
        )
    # Tasks are empty by default so the task gate stays out of the way.
    session.tasks = SimpleNamespace(open_tasks=lambda: [])
    return session


def _stub_judge(verdict: Verdict) -> object:
    """A stub JudgeService whose ``evaluate`` returns ``verdict``."""
    judge = AsyncMock()
    judge.evaluate = AsyncMock(return_value=verdict)
    return judge


class TestNoActiveGoal:
    @pytest.mark.asyncio
    async def test_no_goal_returns_none_without_calling_judge(self) -> None:
        judge = _stub_judge(Verdict(ok=True, reason="x"))
        session = _make_session(goal=None, judge=judge)
        assert await session._goal_judge_gate() is None
        judge.evaluate.assert_not_called()


class TestNonJudgeGateKinds:
    @pytest.mark.asyncio
    async def test_shell_gate_does_not_invoke_judge(self) -> None:
        judge = _stub_judge(Verdict(ok=True, reason="x"))
        goal = Goal(objective="x", gate_kind="shell", shell_gate="true")
        session = _make_session(goal=goal, judge=judge)
        assert await session._goal_judge_gate() is None
        judge.evaluate.assert_not_called()

    @pytest.mark.asyncio
    async def test_none_gate_does_not_invoke_judge(self) -> None:
        judge = _stub_judge(Verdict(ok=True, reason="x"))
        goal = Goal(objective="x", gate_kind="none")
        session = _make_session(goal=goal, judge=judge)
        assert await session._goal_judge_gate() is None
        judge.evaluate.assert_not_called()


class TestJudgeVerdicts:
    @pytest.mark.asyncio
    async def test_satisfied_verdict_completes_goal_and_allows_stop(self) -> None:
        judge = _stub_judge(Verdict(ok=True, reason="done"))
        goal = Goal(objective="x", gate_kind="judge", react=2)
        session = _make_session(goal=goal, judge=judge)
        result = await session._goal_judge_gate()
        assert result is None
        assert session.goal.status == "complete"
        # The final verdict is recorded with attempt=2 (the pre-bump value).
        verdict_events = [
            e for e in _verdict_events(session) if e["kind"] == "goal.verdict"
        ]
        assert len(verdict_events) == 1
        assert verdict_events[0]["ok"] is True
        assert verdict_events[0]["final"] is True
        assert verdict_events[0]["attempt"] == 2

    @pytest.mark.asyncio
    async def test_impossible_verdict_pauses_goal_and_allows_stop(self) -> None:
        judge = _stub_judge(Verdict(ok=False, impossible=True, reason="no internet"))
        goal = Goal(objective="x", gate_kind="judge")
        session = _make_session(goal=goal, judge=judge)
        result = await session._goal_judge_gate()
        assert result is None
        assert session.goal.status == "paused"

    @pytest.mark.asyncio
    async def test_not_satisfied_returns_nudge_and_bumps_react(self) -> None:
        judge = _stub_judge(Verdict(ok=False, reason="file foo.txt not written yet"))
        goal = Goal(objective="write foo.txt", gate_kind="judge", react=0)
        session = _make_session(goal=goal, judge=judge)
        result = await session._goal_judge_gate()
        assert result is not None
        assert "write foo.txt" in result
        assert "file foo.txt not written yet" in result
        assert "<system-reminder>" in result
        assert session.goal.react == 1
        assert session.goal.status == "active"

    @pytest.mark.asyncio
    async def test_react_cap_allows_stop_with_capped_marker(self) -> None:
        judge = _stub_judge(Verdict(ok=False, reason="still missing"))
        # react=12, max_goal_react=12 → 12 > 12 is False on this attempt,
        # so the nudge still fires. Use react=12 with max=11 to test the
        # cap path: bump → 13 > 12 → stop.
        goal = Goal(objective="x", gate_kind="judge", react=12)
        session = _make_session(goal=goal, judge=judge, max_goal_react=12)
        result = await session._goal_judge_gate()
        assert result is None
        assert session.goal.status == "paused"
        verdict_events = [
            e for e in _verdict_events(session) if e["kind"] == "goal.verdict"
        ]
        assert verdict_events[0]["capped"] is True
        assert verdict_events[0]["final"] is True

    @pytest.mark.asyncio
    async def test_judge_below_cap_still_nudges(self) -> None:
        # Boundary: react == max - 1 should still nudge (bump to max,
        # max > max is False, not yet over).
        judge = _stub_judge(Verdict(ok=False, reason="missing"))
        goal = Goal(objective="x", gate_kind="judge", react=11)
        session = _make_session(goal=goal, judge=judge, max_goal_react=12)
        result = await session._goal_judge_gate()
        assert result is not None
        assert session.goal.react == 12


class TestUnverified:
    @pytest.mark.asyncio
    async def test_no_judge_wired_pauses_goal(self) -> None:
        goal = Goal(objective="x", gate_kind="judge")
        session = _make_session(goal=goal, judge=None)
        # Missing verification pauses the goal for explicit recovery.
        assert await session._goal_judge_gate() is None
        assert session.goal.status == "paused"

    @pytest.mark.asyncio
    async def test_legacy_fail_open_verdict_pauses_unverified_goal(
        self,
    ) -> None:
        # Tolerate older integrations emitting ok=True alongside judge_failed.
        # Failure takes precedence and must never produce success.
        judge = _stub_judge(
            Verdict(ok=True, judge_failed=True, reason="judge call failed: boom")
        )
        goal = Goal(objective="x", gate_kind="judge")
        session = _make_session(goal=goal, judge=judge)
        result = await session._goal_judge_gate()
        assert result is None
        assert session.goal.status == "paused"
        # The judge_failed flag is preserved in the tape entry.
        verdict_events = [
            e for e in _verdict_events(session) if e["kind"] == "goal.verdict"
        ]
        assert verdict_events[0]["judge_failed"] is True


class TestPreStopChain:
    @pytest.mark.asyncio
    async def test_chain_runs_task_gate_before_judge_gate(self) -> None:
        # Open tasks → task gate nudges first; judge gate never called.
        judge = _stub_judge(Verdict(ok=True, reason="x"))
        goal = Goal(objective="x", gate_kind="judge")
        session = _make_session(goal=goal, judge=judge)
        # The real _task_stop_gate walks each open task for .id/.status/
        # .summary — give it a stub object that satisfies that surface.
        session.tasks = SimpleNamespace(
            open_tasks=lambda: [
                SimpleNamespace(id="t1", status="open", summary="do the thing")
            ]
        )
        result = await session._pre_stop_chain()
        # Task gate's nudge fires (non-None); judge not consulted.
        assert result is not None
        judge.evaluate.assert_not_called()

    @pytest.mark.asyncio
    async def test_chain_falls_through_to_judge_when_tasks_settled(
        self,
    ) -> None:
        judge = _stub_judge(Verdict(ok=False, reason="not yet"))
        goal = Goal(objective="x", gate_kind="judge")
        session = _make_session(goal=goal, judge=judge)
        result = await session._pre_stop_chain()
        # Task gate returned None; judge gate ran and nudged.
        assert result is not None
        judge.evaluate.assert_awaited_once()


class TestReminderText:
    def test_reminder_is_verbatim_port_of_mimo(self) -> None:
        text = AgentSession._render_goal_reminder("my condition", "the specific reason")
        # The exact phrases MiMo uses — load-bearing for the agent's
        # interpretation of the nudge.
        assert "<system-reminder>" in text
        assert "</system-reminder>" in text
        assert 'Your goal is not yet satisfied: "my condition".' in text
        assert "A judge reviewed the transcript" in text
        assert "the specific reason" in text
        assert "Keep working toward the goal" in text


class TestBusEmit:
    """G5: every recorded verdict is also emitted on the bus as a
    RuntimeEvent, so live subscribers (CLI banner, future TUI) see it
    without scraping the tape."""

    @pytest.mark.asyncio
    async def test_satisfied_verdict_emits_bus_event(self) -> None:
        judge = _stub_judge(Verdict(ok=True, reason="done"))
        goal = Goal(objective="x", gate_kind="judge", react=1)
        session = _make_session(goal=goal, judge=judge)
        await session._goal_judge_gate()
        bus_events = [
            e
            for e in session.session.bus.emitted
            if getattr(e, "type", None) == "goal.verdict"
        ]
        assert len(bus_events) == 1
        assert bus_events[0].data["ok"] is True
        assert bus_events[0].data["attempt"] == 1
        assert bus_events[0].data["final"] is True

    @pytest.mark.asyncio
    async def test_capped_verdict_emits_with_capped_flag(self) -> None:
        judge = _stub_judge(Verdict(ok=False, reason="missing"))
        goal = Goal(objective="x", gate_kind="judge", react=12)
        session = _make_session(goal=goal, judge=judge, max_goal_react=12)
        await session._goal_judge_gate()
        bus_events = [
            e
            for e in session.session.bus.emitted
            if getattr(e, "type", None) == "goal.verdict"
        ]
        assert bus_events[0].data["capped"] is True
        assert bus_events[0].data["final"] is True

    @pytest.mark.asyncio
    async def test_not_satisfied_verdict_emits_non_final(self) -> None:
        judge = _stub_judge(Verdict(ok=False, reason="not yet"))
        goal = Goal(objective="x", gate_kind="judge", react=0)
        session = _make_session(goal=goal, judge=judge)
        await session._goal_judge_gate()
        bus_events = [
            e
            for e in session.session.bus.emitted
            if getattr(e, "type", None) == "goal.verdict"
        ]
        assert bus_events[0].data["final"] is False
        assert bus_events[0].data["ok"] is False
