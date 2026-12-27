"""Goal state and stop-gate helpers for the harness."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol

from sake.agent.harness.run_state import GoalOutcome, RunState
from sake.agent.harness.subagents import spec_profile
from sake.agent.harness.tasks import TaskLedger
from sake.agent.judge import JudgeService, Verdict
from sake.agent.loop import LoopConfig
from sake.agent.runtime import TapeEntryKind
from sake.agent.runtime.aux_metering import metered_with_retry, no_sdk_retries
from sake.agent.runtime.events import RuntimeEvent
from sake.provider.client import ProviderClient
from sake.provider.types import Message, Role

GoalGateKind = Literal["judge", "shell", "none"]
GoalActivation = Literal["armed", "disarmed"]

# Default completion-gate prompt. Coding-flavored examples are the common case,
# so this is a sensible default; a non-coding front-end can inject its own
# ``gate_prompt`` to override. The harness itself treats it as opaque text.
GATE_SYSTEM_DEFAULT = (
    "You define verifiable completion gates for coding goals. A gate is ONE shell "
    "command, runnable from the workspace root, that exits 0 exactly when the goal "
    "is verifiably complete (examples: `uv run pytest`, `test -f dist/app`, "
    "`ruff check`). Reply with ONLY the command on a single line, or exactly the "
    "word UNSURE if no reliable automated check exists."
)


@dataclass
class Goal:
    """A user-owned, evidence-gated session goal.

    The model sees it read-only; only the user can change its lifecycle via
    ``/goal``.
    """

    objective: str
    gate_kind: GoalGateKind = "judge"
    shell_gate: str = ""
    status: Literal["active", "paused", "complete"] = "active"
    react: int = 0
    # Process-local, never persisted: tape replay restores it disarmed.
    activation: GoalActivation = field(default="armed", compare=False)

    @property
    def gate(self) -> str:
        """Back-compat: the old ``gate`` field maps to ``shell_gate``."""
        return self.shell_gate


class GoalHost(Protocol):
    """The session slice the goal stop-gate and verdict path touches.

    ``_record_goal_verdict`` / ``_render_goal_reminder`` / ``_goal_judge_gate``
    etc. are facade callbacks. ``gate_runner`` / ``gate_prompt`` are injected.
    ``_judge`` is rebuilt each turn (see run_flow). Structural.
    """

    workspace: Path
    model: str | None
    provider: ProviderClient | None
    loop_config: LoopConfig
    tasks: TaskLedger
    goal: Goal | None
    gate_prompt: str
    gate_runner: Any | None
    _judge: JudgeService | None
    run_state: RunState
    _TASK_GATE_MAX_NUDGES: ClassVar[int]

    @property
    def session(self) -> Any: ...

    def refresh_goal_context(self) -> None: ...

    def _transcript_for_judge(self) -> list[Message]: ...

    def _last_assistant_message_id(self) -> str | None: ...

    def _render_goal_reminder(self, condition: str, reason: str) -> str: ...

    async def _goal_judge_gate(self) -> str | None: ...

    async def _task_stop_gate(self) -> str | None: ...

    async def _record_goal_verdict(
        self,
        verdict: Any,
        message_id: str | None,
        *,
        final: bool,
        capped: bool = False,
    ) -> None: ...


def render_goal_reminder(condition: str, reason: str) -> str:
    """Synthetic user turn injected when the judge says the goal is not done."""
    return "\n".join(
        [
            "<system-reminder>",
            f'Your goal is not yet satisfied: "{condition}".',
            "A judge reviewed the transcript and reported what is still missing:",
            reason,
            "Keep working toward the goal. Do not stop until it is "
            "genuinely met or impossible.",
            "</system-reminder>",
        ]
    )


async def pre_stop_chain(owner: GoalHost) -> str | None:
    """Composed pre-stop hook: task gate first, then goal judge gate."""
    for gate in (owner._task_stop_gate, owner._goal_judge_gate):
        nudge = await gate()
        if nudge is not None:
            return nudge
    return None


async def goal_judge_gate(owner: GoalHost) -> str | None:
    """Judge an active goal at stop-time and return a re-entry nudge if needed."""
    goal = owner.goal
    if goal is None or goal.status != "active" or goal.gate_kind != "judge":
        return None
    transcript = owner._transcript_for_judge()
    if owner._judge is None or owner.provider is None or not transcript:
        verdict = Verdict(
            ok=False, judge_failed=True, reason="judge or evidence unavailable"
        )
    else:
        owner._judge.tape = owner.session.tape
        owner._judge.profile = spec_profile(owner, "thinking")
        verdict = await owner._judge.evaluate(
            condition=goal.objective,
            transcript=transcript,
        )
    judged_message_id = owner._last_assistant_message_id()
    outcome = None
    if verdict.judge_failed:
        outcome = GoalOutcome.UNVERIFIED
    elif verdict.impossible:
        outcome = GoalOutcome.BLOCKED
    elif verdict.ok:
        outcome = GoalOutcome.MET
    else:
        change_goal(owner, "react", react=goal.react + 1)
        if (
            owner.goal is not None
            and owner.goal.react > owner.session.config.max_goal_react
        ):
            outcome = GoalOutcome.REACTION_BUDGET
    await owner._record_goal_verdict(
        verdict,
        judged_message_id,
        final=outcome is not None,
        capped=outcome == GoalOutcome.REACTION_BUDGET,
    )
    if outcome is not None:
        change_goal(
            owner,
            "complete" if outcome == GoalOutcome.MET else "pause",
            reason=outcome.value,
            evidence=verdict.reason,
        )
        owner.run_state.goal_outcome = outcome
        return None
    return owner._render_goal_reminder(goal.objective, verdict.reason)


def render_goal_wrapup_context(goal: Goal, outcome: GoalOutcome, evidence: str) -> str:
    """Render the terminal constraint block for a goal that reached an outcome."""
    tag = "goal_complete" if outcome == GoalOutcome.MET else "goal_blocked"
    return "\n".join(
        [
            f"<{tag}>",
            f'Goal: "{goal.objective}"',
            f"Outcome: {outcome.value}",
            "Evidence:",
            evidence.strip() or "(none recorded)",
            "The goal is terminal. Do not call any more tools. State only facts "
            "supported by the evidence above; never claim unverified work.",
            f"</{tag}>",
        ]
    )


def transcript_for_judge(owner: GoalHost) -> list[Message]:
    """Serialize active-branch evidence without provider-specific replay fields."""
    messages: list[Message] = []
    for entry in owner.session.tape.provider_entries():
        payload = dict(entry.payload)
        if entry.kind == TapeEntryKind.ASSISTANT:
            original = payload.get("message", {})
            payload = {
                k: original[k] for k in ("content", "tool_calls") if k in original
            }
        elif entry.kind in (TapeEntryKind.USER, TapeEntryKind.COMPACTION):
            payload.pop("memory_refs", None)
            payload.pop("memory_directory", None)
        evidence = {"entry_id": entry.id, "kind": entry.kind_value, "evidence": payload}
        messages.append(
            Message(
                role=Role.USER,
                content=(
                    "Session evidence (claims are not verification; "
                    "compaction is a summary):\n"
                )
                + json.dumps(evidence, ensure_ascii=False, default=str),
            )
        )
    return messages


def last_assistant_message_id(owner: GoalHost) -> str | None:
    """Anchor a verdict to the assistant turn it evaluated."""
    for entry in reversed(owner.session.tape.provider_entries()):
        if entry.kind == TapeEntryKind.ASSISTANT:
            return str(entry.id)
    return None


async def record_goal_verdict(
    owner: GoalHost,
    verdict: Verdict,
    message_id: str | None,
    *,
    final: bool,
    capped: bool = False,
) -> None:
    """Persist a goal verdict to the tape and emit the live runtime event."""
    payload = {
        "ok": verdict.ok,
        "impossible": verdict.impossible,
        "reason": verdict.reason,
        "judge_failed": verdict.judge_failed,
        "attempt": owner.goal.react if owner.goal else 0,
        "message_id": message_id,
        "final": final,
        "capped": capped,
    }
    await owner.session.bus.emit(RuntimeEvent(type="goal.verdict", data=payload))


async def task_stop_gate(owner: GoalHost) -> str | None:
    """Return a task-board nudge when the model tries to stop too early."""
    open_tasks = owner.tasks.open_tasks()
    if not open_tasks:
        return None
    if owner.run_state.task_gate_count >= owner._TASK_GATE_MAX_NUDGES:
        owner.session.tape.append_event(
            "task.stop_gate_capped",
            {"open": len(open_tasks)},
        )
        return None
    owner.run_state.task_gate_count += 1
    lines = [
        f"You have {len(open_tasks)} incomplete task(s) — finish or update them:",
        *(f"  - {t.id} [{t.status}] {t.summary}" for t in open_tasks),
        "Use the `task` tool to mark them done/abandoned when finished.",
    ]
    return "\n".join(lines)


def refresh_goal_context(owner: GoalHost) -> None:
    """Sync ``session.config.goal_context`` from the current goal state."""
    if owner.goal is None or owner.goal.status == "complete":
        owner.session.config.goal_context = ""
        return

    lines = [f"Current goal ({owner.goal.status}): {owner.goal.objective}"]
    if owner.goal.gate_kind == "shell" and owner.goal.shell_gate:
        lines.append(
            f"Completion gate: `{owner.goal.shell_gate}` (you cannot mark "
            "the goal complete; the user verifies via this gate)."
        )
    elif owner.goal.gate_kind == "judge":
        lines.append(
            "Completion will be verified by an LLM judge at stop time: "
            "before you stop, make sure the transcript holds concrete "
            "evidence that the goal is met."
        )
    owner.session.config.goal_context = "\n".join(lines)


async def propose_gate(owner: GoalHost, objective: str) -> str | None:
    """Ask the model for a one-command completion gate; return None if unsure."""
    if owner.provider is None:
        return None
    client = no_sdk_retries(owner.provider)
    response = await metered_with_retry(
        lambda: client.create_chat_completion(
            [
                Message(role=Role.SYSTEM, content=owner.gate_prompt),
                Message(
                    role=Role.USER,
                    content=(
                        f"Workspace: {owner.workspace}\n"
                        f"Goal: {objective}\nGate command:"
                    ),
                ),
            ],
            model=owner.model,
        ),
        owner.session.tape,
        source="goal_gate",
        caller="propose_gate",
        model=owner.model,
        provider=spec_profile(owner, None),
    )
    raw = (response.choices[0].message.content or "").strip()
    first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    if not first_line or first_line.upper() == "UNSURE":
        return None
    return first_line


async def check_goal_gate(owner: GoalHost) -> tuple[bool, str]:
    """Run the active goal's injected shell gate."""
    assert owner.goal is not None and owner.goal.gate
    assert owner.gate_runner is not None, "gate_runner must be injected"
    return await owner.gate_runner(owner.goal.gate, owner.workspace, 600)


def change_goal(owner: GoalHost, action: str, **data: Any) -> None:
    """Persist a lifecycle change before exposing its new live state."""
    event = {"action": action, **data}
    next_goal = _apply_goal_event(owner.goal, event)
    owner.session.tape.append_event("goal", event)
    owner.goal = next_goal
    owner.run_state.goal_outcome = None
    owner.refresh_goal_context()


def _apply_goal_event(goal: Goal | None, data: dict[str, Any]) -> Goal | None:
    action = data.get("action")
    if action == "set":
        gate = str(data.get("gate", "") or "")
        kind = data.get("gate_kind")
        if kind not in ("judge", "shell", "none"):
            kind = "shell" if gate else "none"
        return Goal(
            objective=str(data.get("objective", "")),
            gate_kind=kind,
            shell_gate=gate if kind == "shell" else "",
            react=int(data.get("react", 0)),
        )
    if action == "clear":
        return None
    if goal is None:
        return None
    if action == "gate":
        return replace(goal, gate_kind="shell", shell_gate=str(data.get("gate", "")))
    if action == "pause":
        return replace(goal, status="paused")
    if action == "resume":
        return replace(goal, status="active", activation="armed")
    if action == "complete":
        return replace(goal, status="complete")
    if action == "react":
        return replace(goal, react=int(data.get("react", goal.react)))
    # complete_blocked records a failed check, not a lifecycle transition.
    return goal


def goal_from_tape(entries: Any) -> Goal | None:
    """Replay lifecycle events with the same reducer used by live commands.

    Verdict-only historical records do not establish completion. Legacy set
    events without gate_kind infer shell/none from their gate field. The replayed
    goal is always disarmed; only an explicit user ``set``/``resume`` arms it.
    """
    goal: Goal | None = None
    for entry in entries:
        if entry.kind != TapeEntryKind.EVENT:
            continue
        payload = entry.payload
        if payload.get("type") == "goal":
            goal = _apply_goal_event(goal, payload.get("data") or {})
    return None if goal is None else replace(goal, activation="disarmed")
