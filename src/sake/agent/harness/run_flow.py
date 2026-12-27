"""Top-level turn execution flow for an agent session."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Any, Literal, Protocol

from sake.agent.harness import queues as _queues
from sake.agent.harness.compaction_flow import CompactionFlowHost
from sake.agent.harness.goals import render_goal_wrapup_context
from sake.agent.harness.memory_flow import (
    auto_memory_eligible,
    has_frozen_directory,
    recall_query,
    recall_refs_payload,
    refreeze_directory_after_compaction,
    render_directory,
)
from sake.agent.harness.mid_turn_compact import maybe_mid_turn_compact
from sake.agent.harness.run_state import GoalOutcome, MidTurnState, RunState
from sake.agent.loop import AgentLoop, LoopConfig, LoopResult, LoopStatus, TurnSnapshot
from sake.agent.loop.types import UserQueueItem
from sake.agent.memory import MemoryEntry
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.provider.client import ProviderClient
from sake.provider.types import ImageAttachment
from sake.session import SessionRecord

# Set by the host around a turn the user did not start (cron, heartbeat, swarm wake).
# Such a turn may share an interactive session, so the session cannot tell.
UNATTENDED_TURN: ContextVar[bool] = ContextVar("sake_unattended_turn", default=False)


class RunFlowHost(CompactionFlowHost, Protocol):
    """The session slice a single turn touches — the widest of the host
    protocols, by design: ``submit_user`` / ``run_agent_once`` orchestrate a
    whole turn and therefore reach into the compaction, goal, queue, and
    provider seams via the facade's bound methods.

    Every member below is named by call-site need. Structural: ``AgentSession``
    satisfies it without declaring so.
    """

    provider: ProviderClient | None
    model: str | None
    loop_config: LoopConfig
    record: SessionRecord
    skills: list[Any]
    memory_store: Any | None
    memory_provider: Any | None
    trusted: bool
    _trust_decision_fn: Callable[[], bool | None] | None
    run_state: RunState
    _judge: Any | None
    _rebuild_judge: Any | None

    @property
    def session(self) -> Any: ...

    # Injected factories / facade callbacks into sibling helpers.
    rebuild_prompt: Callable[..., str] | None

    async def _maybe_preflight_compact(self) -> None: ...
    async def _run_agent_once(self) -> LoopResult: ...
    async def _retry_after_context_overflow(self, result: LoopResult) -> LoopResult: ...
    async def _maybe_idle_compact(self) -> None: ...
    def _maybe_threshold_checkpoints(self) -> None: ...
    async def _drain_steering(self) -> list[UserQueueItem]: ...
    async def _drain_follow_up(self) -> list[UserQueueItem]: ...
    async def _prepare_next_turn(self, turn: int, snapshot: Any) -> Any: ...
    async def _pre_stop_chain(self) -> str | None: ...
    def _provider_request_kwargs(self) -> dict[str, Any]: ...


def set_compose_mode(owner: RunFlowHost, enabled: bool) -> None:
    """Toggle compose orchestrator mode and rebuild the prompt if needed."""
    if owner.run_state.compose_active == enabled:
        return
    owner.run_state.compose_active = enabled
    if owner.rebuild_prompt is not None:
        new_prompt = owner.rebuild_prompt(owner, owner.skills)
        owner.session.config.system_prompt = new_prompt


def _reset_turn_guards(session: Any) -> None:
    reset = getattr(getattr(session, "executor", None), "reset_turn_guards", None)
    if reset is not None:
        reset()


def _terminal_goal_evidence(tape: InMemoryTape) -> str:
    for entry in reversed(tape.entries):
        if entry.kind is TapeEntryKind.EVENT and entry.payload.get("type") == "goal":
            evidence = (entry.payload.get("data") or {}).get("evidence")
            if evidence is not None:
                return str(evidence)
    return ""


def _record_goal_wrapup(owner: RunFlowHost, outcome: GoalOutcome) -> None:
    goal = getattr(owner, "goal", None)
    if goal is None:
        return
    tape = owner.session.tape
    context = render_goal_wrapup_context(goal, outcome, _terminal_goal_evidence(tape))
    tape.append_event("goal.wrapup", {"outcome": outcome.value, "context": context})


async def submit_user(
    owner: RunFlowHost,
    text: str,
    *,
    images: Sequence[ImageAttachment] | None = None,
) -> LoopResult:
    """Append user text/images and run one agent loop turn."""
    _reset_turn_guards(owner.session)
    owner.run_state.task_gate_count = 0
    owner.run_state.goal_outcome = None
    owner.run_state.mid_turn = MidTurnState()
    if (ensure_ready := getattr(owner, "ensure_mcp_ready", None)) is not None:
        await ensure_ready()
    if (ensure_modes := getattr(owner, "ensure_modes_ready", None)) is not None:
        await ensure_modes()
    if owner.provider is None:
        return LoopResult(
            status=LoopStatus.PROVIDER_ERROR,
            steps=[],
            assistant_text="",
            stop_reason="missing_provider",
            error="No model selected; run /login or /switch first.",
            error_type="MissingProvider",
        )

    query = recall_query(text, images)

    if owner._rebuild_judge is not None:
        owner._judge = owner._rebuild_judge(owner)
    memory_refs_payload: list[dict[str, Any]] | None = None
    memory_directory = ""
    memory_on = owner.memory_provider is not None and auto_memory_eligible(owner)
    if memory_on:
        visible = owner.session.tape.provider_entries()
        memory_refs_payload = await recall_refs_payload(owner, query, visible)
        if not has_frozen_directory(visible):
            memory_directory = await render_directory(owner)

    checkpoint = owner.session.tape.active_leaf_id or 0
    owner.session.tape.append_event(
        "checkpoint.auto",
        {"entry_id": checkpoint, "label": "before_user_message"},
    )
    owner.session.tape.append_label("before_user_message", checkpoint)
    user_entry = owner.session.tape.append_user(
        text,
        images=images or None,
        memory_refs=memory_refs_payload,
        memory_directory=memory_directory,
    )

    await owner._maybe_preflight_compact()
    if memory_on:
        await refreeze_directory_after_compaction(owner, user_entry)
    result = await owner._run_agent_once()

    # A cancelled run was aborted: rerunning the loop, recording memory, or
    # compacting would issue side effects the user stopped.
    if result.status is not LoopStatus.CANCELLED and (
        result.error_type == "ContextLengthError"
    ):
        result = await owner._retry_after_context_overflow(result)
    if result.status is LoopStatus.CANCELLED:
        await owner.session.tape.flush()
        return result

    if owner.run_state.goal_outcome is not None:
        _record_goal_wrapup(owner, owner.run_state.goal_outcome)

    if (
        owner.memory_store is not None
        and result.assistant_text
        and auto_memory_eligible(owner)
    ):
        try:
            await owner.memory_store.record(
                MemoryEntry(
                    run_id=owner.record.meta.id,
                    objective=query,
                    note=result.assistant_text,
                ),
            )
        except (OSError, ValueError) as exc:
            owner.session.tape.append_event(
                "memory.record_failed",
                {"error_type": type(exc).__name__},
            )

    if not owner.run_state.skip_idle_compact:
        await owner._maybe_idle_compact()
    owner._maybe_threshold_checkpoints()
    await owner.session.tape.flush()
    return result


async def run_agent_once(owner: RunFlowHost) -> LoopResult:
    """Run one loop attempt without appending another user message."""
    if owner.provider is None:
        msg = "provider not configured"
        raise RuntimeError(msg)
    only_missing = getattr(getattr(owner, "codemode", None), "only_mode_missing", None)
    if only_missing is not None and only_missing():
        raise RuntimeError(
            "Code Mode 'only' is not active. The turn was paused instead of "
            "offering the full tool surface; resend, or run `/codemode off`."
        )

    def _requeue(
        source: Literal["steering", "follow_up"],
        items: Sequence[UserQueueItem],
    ) -> None:
        _queues.requeue_source(owner, source, items)  # type: ignore[arg-type]

    async def _prepare_next_turn(
        turn: int, snapshot: TurnSnapshot
    ) -> TurnSnapshot | None:
        owner.run_state.mid_turn.step += 1
        prepared = await owner._prepare_next_turn(turn, snapshot)
        await maybe_mid_turn_compact(owner, turn)
        return prepared

    owner.run_state.run_active = True
    try:
        return await AgentLoop(
            owner.provider,
            owner.session,
            owner.loop_config,
            model=owner.model,
            get_steering=owner._drain_steering,
            get_follow_up=owner._drain_follow_up,
            requeue_pending=_requeue,
            prepare_next_turn=_prepare_next_turn,
            pre_stop=owner._pre_stop_chain,
            request_kwargs=owner._provider_request_kwargs(),
            propagate_cancel=True,
        ).run()
    finally:
        owner.run_state.run_active = False
