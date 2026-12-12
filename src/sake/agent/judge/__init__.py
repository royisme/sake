"""Goal-judge subsystem: stop-condition evaluation by an LLM.

When the agent emits a stop signal with an active goal, the judge reads
the conversation transcript and decides whether the goal is satisfied.
A non-satisfied verdict feeds back into the loop as a synthetic user
turn (``<system-reminder>``), telling the agent what's still missing.

See ``docs/tasks/goal-judge-plan.md`` and
``docs/design/mimo-feature-comparison.md`` §1.
"""

from sake.agent.judge.banner import render_verdict_banner, verdict_shape
from sake.agent.judge.prompts import JUDGE_SYSTEM, judge_user
from sake.agent.judge.service import JudgeService, Verdict

__all__ = [
    "JUDGE_SYSTEM",
    "JudgeService",
    "Verdict",
    "judge_user",
    "render_verdict_banner",
    "verdict_shape",
]
