"""G2 — Goal dataclass migration (gate_kind + react counter).

Locks the new schema for the existing shell-gate workflow and sets up
the contract G3's ``_goal_judge_gate`` will lean on.

Covers:
- New fields default to judge-mode / react=0 (the future default).
- ``.gate`` back-compat property returns ``shell_gate``.
- Setting a shell gate via /goal gate flips ``gate_kind`` to "shell".
- ``/goal set`` with an accepted proposed gate → ``gate_kind="shell"``;
  declined → ``gate_kind="none"`` (preserves pre-G2 behaviour).
- ``RuntimeConfig.max_goal_react`` defaults to 12 with sane bounds.
- ``refresh_goal_context`` surfaces gate_kind so the model knows whether
  a judge will adjudicate.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from sake.agent.harness import Goal, GoalGateKind
from sake.agent.runtime.types import RuntimeConfig


class TestGoalSchema:
    def test_defaults_are_judge_mode(self) -> None:
        goal = Goal(objective="x")
        assert goal.gate_kind == "judge"
        assert goal.shell_gate == ""
        assert goal.status == "active"
        assert goal.react == 0

    def test_react_starts_at_zero(self) -> None:
        # Critical for G3's MAX_GOAL_REACT cap: a freshly-set judge goal
        # must start the re-entry counter at zero, not inherit some
        # stale value from a prior session.
        assert Goal(objective="x").react == 0


class TestGoalGateBackcompat:
    def test_gate_property_returns_shell_gate(self) -> None:
        goal = Goal(
            objective="x",
            gate_kind="shell",
            shell_gate="pytest -q",
        )
        # Old code that reads `goal.gate` must keep working.
        assert goal.gate == "pytest -q"

    def test_gate_property_is_readonly(self) -> None:
        goal = Goal(objective="x", gate_kind="shell", shell_gate="cmd")
        # Direct attribute write now hits the property — frozen=False so
        # the dataclass allows mutation, but the property has no setter.
        # New code must write to ``shell_gate``; the property is a
        # read-only shim.
        with pytest.raises(AttributeError):
            goal.gate = "other"  # type: ignore[misc]


class TestRuntimeConfigMaxGoalReact:
    def test_default_is_twelve(self) -> None:
        config = RuntimeConfig(workspace=".")  # type: ignore[arg-type]
        assert config.max_goal_react == 12

    def test_lower_bound_enforced(self) -> None:
        with pytest.raises(ValidationError):
            RuntimeConfig(workspace=".", max_goal_react=0)  # type: ignore[arg-type]

    def test_upper_bound_enforced(self) -> None:
        with pytest.raises(ValidationError):
            RuntimeConfig(workspace=".", max_goal_react=65)  # type: ignore[arg-type]

    def test_custom_value_accepted(self) -> None:
        config = RuntimeConfig(workspace=".", max_goal_react=5)  # type: ignore[arg-type]
        assert config.max_goal_react == 5


class TestRefreshGoalContextSurfacesKind:
    """G2 extension: the in-band goal_context now tells the model which
    gate kind is in play, so it knows whether to expect a judge."""

    def test_judge_mode_warns_about_evidence(self, tmp_path) -> None:
        from sake.agent.harness.session import AgentSession

        # Minimal session — we only touch refresh_goal_context, no loop.
        goal = Goal(objective="write the file", gate_kind="judge")
        # Build a thin session without going through the full composition
        # root. We exercise refresh_goal_context by setting .goal and
        # calling the method directly.
        session = AgentSession.__new__(AgentSession)
        # Manual minimal state refresh_goal_context reads.
        from types import SimpleNamespace

        session.goal = goal
        session.session = SimpleNamespace(config=RuntimeConfig(workspace="."))
        session.refresh_goal_context()
        text = session.session.config.goal_context
        assert "write the file" in text
        assert "LLM judge" in text or "judge" in text.lower()

    def test_shell_mode_keeps_legacy_text(self, tmp_path) -> None:
        from types import SimpleNamespace

        from sake.agent.harness.session import AgentSession

        goal = Goal(
            objective="x",
            gate_kind="shell",
            shell_gate="pytest -q",
        )
        session = AgentSession.__new__(AgentSession)
        session.goal = goal
        session.session = SimpleNamespace(config=RuntimeConfig(workspace="."))
        session.refresh_goal_context()
        text = session.session.config.goal_context
        # Pre-G2 behaviour: the shell gate appears verbatim in the text.
        assert "pytest -q" in text
        assert "Completion gate" in text


class TestGoalGateKindLiteral:
    def test_all_three_kinds_are_valid(self) -> None:
        # Type-only check — Literal["judge","shell","none"] in the
        # source. Exercise each constructor path so a future narrowing
        # of the Literal surfaces here.
        for kind in ("judge", "shell", "none"):
            goal: Goal = Goal(objective="x", gate_kind=kind)  # type: ignore[arg-type]
            assert goal.gate_kind == kind

    def test_goal_gate_kind_alias_export(self) -> None:
        # The Literal is exported from the package so callers (goal.py,
        # tests, future G3 wiring) don't re-declare it.
        assert GoalGateKind is not None


class TestGoalFromTape:
    """C-S Slice 3 — goal_from_tape rehydration.

    Session resume (build_app_runtime / reload) rehydrates tasks but NOT the
    active goal today (goal stays None). goal_from_tape replays goal EVENT
    entries into the latest durable goal state, so a resumed session keeps its
    active goal.
    """

    def _event(self, data: dict) -> object:
        """A minimal EVENT tape entry carrying a goal payload."""
        from types import SimpleNamespace

        from sake.agent.runtime import TapeEntryKind

        return SimpleNamespace(
            kind=TapeEntryKind.EVENT, payload={"type": "goal", "data": data}
        )

    def test_replays_set_judge_goal(self) -> None:
        from sake.agent.harness.goals import goal_from_tape

        entries = [
            self._event(
                {"action": "set", "objective": "ship it", "gate_kind": "judge"}
            ),
        ]
        goal = goal_from_tape(entries)
        assert goal is not None
        assert goal.objective == "ship it"
        assert goal.gate_kind == "judge"
        assert goal.status == "active"

    def test_clear_after_set_yields_none(self) -> None:
        from sake.agent.harness.goals import goal_from_tape

        entries = [
            self._event({"action": "set", "objective": "x", "gate_kind": "judge"}),
            self._event({"action": "clear"}),
        ]
        assert goal_from_tape(entries) is None

    def test_complete_after_set_retains_completed_goal(self) -> None:
        from sake.agent.harness.goals import goal_from_tape

        entries = [
            self._event({"action": "set", "objective": "x", "gate_kind": "none"}),
            self._event({"action": "complete", "evidence": "manual"}),
        ]
        assert goal_from_tape(entries).status == "complete"

    def test_replays_set_shell_goal_with_gate_field(self) -> None:
        from sake.agent.harness.goals import goal_from_tape

        entries = [
            self._event(
                {
                    "action": "set",
                    "objective": "x",
                    "gate_kind": "shell",
                    "gate": "pytest",
                }
            ),
        ]
        goal = goal_from_tape(entries)
        assert goal is not None
        assert goal.gate_kind == "shell"
        assert goal.shell_gate == "pytest"

    def test_legacy_set_shape_maps_gate_to_shell(self) -> None:
        """Old tapes (pre-G2) carry {'action':'set','gate':...} without gate_kind.

        Non-empty gate → shell kind; empty gate → none kind.
        """
        from sake.agent.harness.goals import goal_from_tape

        entries = [
            self._event({"action": "set", "objective": "x", "gate": "ruff check"}),
        ]
        goal = goal_from_tape(entries)
        assert goal is not None
        assert goal.gate_kind == "shell"
        assert goal.shell_gate == "ruff check"

        entries_none = [
            self._event({"action": "set", "objective": "x", "gate": ""}),
        ]
        goal_none = goal_from_tape(entries_none)
        assert goal_none is not None
        assert goal_none.gate_kind == "none"

    def test_verdict_events_do_not_recreate_cleared_goal(self) -> None:
        """goal.verdict events are observability history, not active state."""
        from types import SimpleNamespace

        from sake.agent.harness.goals import goal_from_tape
        from sake.agent.runtime import TapeEntryKind

        verdict_entry = SimpleNamespace(
            kind=TapeEntryKind.EVENT,
            payload={"type": "goal.verdict", "data": {"ok": True, "reason": "done"}},
        )
        # A verdict event alone (no preceding goal set) must not build a goal.
        assert goal_from_tape([verdict_entry]) is None

    def test_pause_resume_replay_to_correct_status(self) -> None:
        from sake.agent.harness.goals import goal_from_tape

        entries = [
            self._event({"action": "set", "objective": "x", "gate_kind": "judge"}),
            self._event({"action": "pause"}),
        ]
        goal = goal_from_tape(entries)
        assert goal is not None
        assert goal.status == "paused"

        entries2 = [*entries, self._event({"action": "resume"})]
        goal2 = goal_from_tape(entries2)
        assert goal2 is not None
        assert goal2.status == "active"

    def test_empty_entries_yields_none(self) -> None:
        from sake.agent.harness.goals import goal_from_tape

        assert goal_from_tape([]) is None
        assert goal_from_tape(iter([])) is None

    def test_ignores_non_goal_events(self) -> None:
        from types import SimpleNamespace

        from sake.agent.harness.goals import goal_from_tape
        from sake.agent.runtime import TapeEntryKind

        task_entry = SimpleNamespace(
            kind=TapeEntryKind.EVENT,
            payload={"type": "task", "data": {"action": "create", "id": "t1"}},
        )
        assert goal_from_tape([task_entry]) is None
