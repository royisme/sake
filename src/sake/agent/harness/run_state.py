"""Mutable per-session turn state shared by the harness flow helpers."""

from dataclasses import dataclass, field
from enum import StrEnum

from sake.agent.harness.side_query import SideQueryLedger


class GoalOutcome(StrEnum):
    """Evidence outcome of the current turn, independent of loop termination."""

    MET = "goal_met"
    BLOCKED = "goal_blocked"
    UNVERIFIED = "goal_unverified"
    REACTION_BUDGET = "goal_reaction_budget_exhausted"


@dataclass
class MidTurnState:
    """Mid-turn compaction bookkeeping for one user submission.

    ``step`` counts provider steps across loop re-runs: the loop's own turn restarts
    at 1 when the overflow ladder re-runs it.
    """

    off: bool = False
    step: int = 0
    last_compact_step: int | None = None
    rapid_refills: int = 0


@dataclass
class RunState:
    """Turn-scoped mutable flags the flow modules read and write.

    One explicit object instead of private attributes scattered on the
    session facade - Host Protocols declare ``run_state: RunState`` and
    nothing else about each other's internals.
    """

    run_active: bool = False
    task_gate_count: int = 0
    fired_thresholds: set[float] = field(default_factory=set)
    compose_active: bool = False
    goal_outcome: GoalOutcome | None = None
    side_query_ledger: SideQueryLedger = field(default_factory=SideQueryLedger)
    mid_turn: MidTurnState = field(default_factory=MidTurnState)
    skip_idle_compact: bool = False
