"""Harness layer — the shared composition root + turn engine.

Sits between the **Runtime engine** (tape/loop/tools/context) and the
**front-ends** (TUI, server channels). ``AgentSession`` is the composed session
all front-ends drive: generic turn orchestration + context-budget + goal
lifecycle, with the domain (tool registry, system prompt, gate prompt, shell
runner) *injected* so this package imports neither ``sake.capability`` nor
``sake.app``. See ``docs/design/harness-layer.md``.
"""

from sake.agent.harness.ask import AskUser, Choice, Question, auto_deny
from sake.agent.harness.goals import Goal, GoalGateKind
from sake.agent.harness.queues import BusyMode, PendingSnapshot, PoppedQueueItem
from sake.agent.harness.run_state import RunState
from sake.agent.harness.session import AgentSession
from sake.agent.harness.turn import AdmissionDecision, TurnAdmission, TurnManager

__all__ = [
    "AdmissionDecision",
    "AgentSession",
    "AskUser",
    "BusyMode",
    "Choice",
    "Goal",
    "GoalGateKind",
    "PendingSnapshot",
    "PoppedQueueItem",
    "Question",
    "RunState",
    "TurnAdmission",
    "TurnManager",
    "auto_deny",
]
