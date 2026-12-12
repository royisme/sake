"""Bounded goal continuation policy — pure decision matrix (C-H4 RED 1)."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sake.agent.harness import Goal
from sake.agent.harness.run_state import GoalOutcome, RunState
from sake.agent.judge import Verdict
from sake.agent.loop import LoopConfig
from sake.agent.loop.types import LoopResult, LoopStatus, LoopStep
from sake.app.build import build_app_runtime
from sake.host import AgentHost, HostTurnResult
from sake.host.continuation import (
    GOAL_CONTINUATION_PROMPT,
    ContinuationDecision,
    decide,
)
from sake.host.cycles import continue_goal
from sake.host.state import HostRunSnapshot, HostRunStatus
from sake.host.types import HostConfig, Source
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.session import FileTapeStore


@dataclass
class _Result:
    status: LoopStatus
    error_type: str | None = None


def _goal(status: str = "active", kind: str = "judge"):
    return SimpleNamespace(status=status, gate_kind=kind)


def _snap(status: HostRunStatus = HostRunStatus.RUNNING, cycle: int = 1):
    return SimpleNamespace(status=status, cycle=cycle)


# --- decision matrix ---------------------------------------------------------


def test_decision_completed_with_goal_active_completes() -> None:
    assert (
        decide(_Result(LoopStatus.COMPLETED), _goal(), _snap(), HostConfig())
        is ContinuationDecision.COMPLETE
    )


def test_decision_completed_no_goal_completes() -> None:
    assert (
        decide(_Result(LoopStatus.COMPLETED), None, _snap(), HostConfig())
        is ContinuationDecision.COMPLETE
    )


def test_decision_max_steps_active_judge_continues_within_budget() -> None:
    assert (
        decide(_Result(LoopStatus.MAX_STEPS), _goal(), _snap(cycle=2), HostConfig())
        is ContinuationDecision.CONTINUE_GOAL
    )


def test_decision_max_steps_active_judge_pauses_at_budget() -> None:
    cfg = HostConfig(max_goal_cycles=2)
    assert (
        decide(_Result(LoopStatus.MAX_STEPS), _goal(), _snap(cycle=2), cfg)
        is ContinuationDecision.PAUSE_BUDGET
    )


def test_decision_max_steps_shell_goal_does_not_continue() -> None:
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(kind="shell"),
            _snap(),
            HostConfig(),
        )
        is ContinuationDecision.COMPLETE
    )


def test_decision_max_steps_no_goal_does_not_continue() -> None:
    assert (
        decide(_Result(LoopStatus.MAX_STEPS), None, _snap(), HostConfig())
        is ContinuationDecision.COMPLETE
    )


def test_decision_max_steps_paused_goal_does_not_continue() -> None:
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(status="paused"),
            _snap(),
            HostConfig(),
        )
        is ContinuationDecision.COMPLETE
    )


def test_decision_provider_error_pauses() -> None:
    assert (
        decide(_Result(LoopStatus.PROVIDER_ERROR), _goal(), _snap(), HostConfig())
        is ContinuationDecision.PAUSE_PROVIDER
    )


def test_decision_context_length_error_fails_context() -> None:
    res = _Result(LoopStatus.PROVIDER_ERROR, error_type="ContextLengthError")
    assert (
        decide(res, _goal(), _snap(), HostConfig()) is ContinuationDecision.FAIL_CONTEXT
    )


def test_decision_tool_error_fails_tool() -> None:
    assert (
        decide(_Result(LoopStatus.TOOL_ERROR), _goal(), _snap(), HostConfig())
        is ContinuationDecision.FAIL_TOOL
    )


def test_decision_loop_cancelled_is_cancelled() -> None:
    assert (
        decide(_Result(LoopStatus.CANCELLED), _goal(), _snap(), HostConfig())
        is ContinuationDecision.CANCELLED
    )


def test_decision_cancel_requested_wins_over_continuation() -> None:
    """A user cancel landing mid-cycle wins over MAX_STEPS + active goal."""
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(),
            _snap(),
            HostConfig(),
            cancel_requested=True,
        )
        is ContinuationDecision.CANCELLED
    )


def test_decision_pause_requested_blocks_continuation() -> None:
    """A pause request prevents starting another cycle (PAUSED/user_pause)."""
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(),
            _snap(),
            HostConfig(),
            pause_requested=True,
        )
        is ContinuationDecision.PAUSE_USER
    )


def test_decision_pause_on_cancelled_loop_is_user_pause() -> None:
    """A pause cancels the in-flight loop; never persist it as a cancel."""
    assert (
        decide(
            _Result(LoopStatus.CANCELLED),
            _goal(),
            _snap(),
            HostConfig(),
            pause_requested=True,
        )
        is ContinuationDecision.PAUSE_USER
    )


def test_decision_cancel_wins_over_pause() -> None:
    """Cancel outranks pause when both controls land during the same cycle."""
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(),
            _snap(),
            HostConfig(),
            cancel_requested=True,
            pause_requested=True,
        )
        is ContinuationDecision.CANCELLED
    )


def test_decision_non_running_snapshot_does_not_continue() -> None:
    """A control already moved state off RUNNING; do not start another cycle."""
    paused = _snap(status=HostRunStatus.PAUSED)
    assert (
        decide(_Result(LoopStatus.MAX_STEPS), _goal(), paused, HostConfig())
        is ContinuationDecision.CANCELLED
    )


def test_decision_consecutive_failure_cap_pauses() -> None:
    """N consecutive failed cycles pause the run with a budget reason."""
    cfg = HostConfig(max_consecutive_cycle_failures=3)
    out = decide(
        _Result(LoopStatus.MAX_STEPS),
        _goal(),
        _snap(),
        cfg,
        consecutive_failures=3,
    )
    assert out is ContinuationDecision.PAUSE_BUDGET


def test_decision_none_result_is_cancelled() -> None:
    """A missing result (defensive) projects to CANCELLED, never silent COMPLETE."""
    assert (
        decide(None, _goal(), _snap(), HostConfig()) is ContinuationDecision.CANCELLED
    )


def test_decision_unknown_status_completes_safely() -> None:
    """An unrecognised loop status defaults to COMPLETE (do not auto-continue)."""

    class _Future:
        status = "teleported"
        error_type = None

    assert (
        decide(_Future(), _goal(), _snap(), HostConfig())
        is ContinuationDecision.COMPLETE
    )


def test_decision_config_one_preserves_single_run_behavior() -> None:
    """max_goal_cycles=1 means MAX_STEPS at cycle 1 stops (rollback knob)."""
    cfg = HostConfig(max_goal_cycles=1)
    out = decide(_Result(LoopStatus.MAX_STEPS), _goal(), _snap(cycle=1), cfg)
    assert out is ContinuationDecision.PAUSE_BUDGET


def test_continuation_prompt_is_fixed_application_text() -> None:
    """The continuation text is fixed prose — never LLM-generated planning."""
    assert "Continue the active goal" in GOAL_CONTINUATION_PROMPT
    assert (
        "tape" in GOAL_CONTINUATION_PROMPT.lower()
        or "ledger" in GOAL_CONTINUATION_PROMPT.lower()
    )


def test_decision_cron_source_does_not_continue_goal() -> None:
    """A cron-triggered turn never launches an autonomous multi-cycle run.

    Even with MAX_STEPS, an active judge goal, RUNNING snapshot, and budget
    remaining, a synthetic (cron/heartbeat/subagent) source returns COMPLETE
    before the goal-continuation logic. (C-R Slice 1, Model A skip-set.)
    """
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(),
            _snap(),
            HostConfig(),
            source=Source.CRON,
        )
        is ContinuationDecision.COMPLETE
    )


@pytest.mark.parametrize(
    "source",
    [Source.HEARTBEAT, Source.SUBAGENT],
)
def test_decision_synthetic_sources_do_not_continue(source: Source) -> None:
    """Every member of the skip-set gates the same way, not just cron."""
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(),
            _snap(),
            HostConfig(),
            source=source,
        )
        is ContinuationDecision.COMPLETE
    )


@pytest.mark.parametrize(
    ("status", "error_type", "expected"),
    [
        (
            LoopStatus.PROVIDER_ERROR,
            "RateLimitError",
            ContinuationDecision.PAUSE_PROVIDER,
        ),
        (
            LoopStatus.PROVIDER_ERROR,
            "ContextLengthError",
            ContinuationDecision.FAIL_CONTEXT,
        ),
        (LoopStatus.TOOL_ERROR, None, ContinuationDecision.FAIL_TOOL),
        (LoopStatus.CANCELLED, None, ContinuationDecision.CANCELLED),
        (LoopStatus.COMPLETED, None, ContinuationDecision.COMPLETE),
    ],
)
@pytest.mark.parametrize("source", [Source.CRON, Source.HEARTBEAT, Source.SUBAGENT])
def test_decision_synthetic_source_preserves_outcome(
    status: LoopStatus,
    error_type: str | None,
    expected: ContinuationDecision,
    source: Source,
) -> None:
    """Synthetic turns preserve errors without launching more goal cycles."""
    assert (
        decide(
            _Result(status, error_type), _goal(), _snap(), HostConfig(), source=source
        )
        is expected
    )


def test_decision_user_source_continues_goal() -> None:
    """user falls through the skip-set — same inputs that cron rejects continue.

    The contrast test for the skip-set: identical MAX_STEPS/active-judge/RUNNING/
    budget inputs that return COMPLETE under ``source=cron`` return
    CONTINUE_GOAL under ``source=user``. (C-R Slice 1, Model A.)
    """
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(),
            _snap(),
            HostConfig(),
            source=Source.USER,
        )
        is ContinuationDecision.CONTINUE_GOAL
    )


def test_decision_goal_source_continues_goal() -> None:
    """goal marks the host's own continuation turns — MUST be allowed to continue.

    This is the C-H4 multi-cycle invariant: the continuation turn itself submits
    with ``source=goal`` and must be able to return CONTINUE_GOAL again (up to the
    cycle budget), otherwise every goal is capped at one cycle. If ``goal`` ever
    lands in the skip-set, multi-cycle breaks.
    """
    assert (
        decide(
            _Result(LoopStatus.MAX_STEPS),
            _goal(),
            _snap(),
            HostConfig(),
            source=Source.GOAL,
        )
        is ContinuationDecision.CONTINUE_GOAL
    )


class _Tape:
    def __init__(self) -> None:
        self.entries: list[SimpleNamespace] = []

    def append_event(self, event_type: str, data: dict) -> None:
        self.entries.append(
            SimpleNamespace(
                kind_value="event",
                payload={"type": event_type, "data": data},
            )
        )


class _CyclingSession:
    def __init__(
        self,
        session_id: str,
        *,
        continuation_results: list[LoopResult] | None = None,
    ) -> None:
        self.record = SimpleNamespace(meta=SimpleNamespace(id=session_id, updated=""))
        self.session = SimpleNamespace(tape=_Tape(), stream_sinks=[])
        self.goal = _goal()
        self.run_state = RunState()
        self.steering_queue: deque[str] = deque()
        self.follow_up_queue: deque[str] = deque()
        self.continuations: list[str] = []
        self.continuation_results = deque(
            continuation_results
            or [
                LoopResult(
                    status=LoopStatus.COMPLETED,
                    steps=[],
                    assistant_text="done",
                )
            ]
        )

    def steer(self, text: str) -> None:
        self.steering_queue.append(text)

    def follow_up(self, text: str) -> None:
        self.follow_up_queue.append(text)

    async def submit_user(self, text: str) -> LoopResult:
        self.continuations.append(text)
        result = self.continuation_results.popleft()
        if result.status is LoopStatus.COMPLETED:
            self.goal.status = "complete"
            self.run_state.goal_outcome = GoalOutcome.MET
        return result


def _loop(status: LoopStatus, *, error_type: str | None = None) -> LoopResult:
    return LoopResult(
        status=status,
        steps=[],
        assistant_text="working",
        error_type=error_type,
    )


@pytest.mark.asyncio
async def test_continue_goal_marks_each_cycle_source_goal(tmp_path: Path) -> None:
    """Each continuation cycle carries source=goal (C-R Slice 1, Model A invariant).

    The host's own continuation turns must submit with ``source=goal`` so they
    are distinguishable from user turns on the tape, and so ``decide`` lets them
    continue (``goal`` is intentionally outside the skip-set). Asserts the
    ``host.goal_cycle`` tape events carry ``source=goal`` across two cycles and
    that the run actually chained (two continuation submissions).
    """
    session = _CyclingSession(
        "s1",
        continuation_results=[_loop(LoopStatus.MAX_STEPS), _loop(LoopStatus.COMPLETED)],
    )
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=_loop(LoopStatus.MAX_STEPS))

    await (await host.submit("s1", "start", on_turn=first_cycle)).wait()

    # Two continuation cycles chained (first MAX_STEPS + one more MAX_STEPS).
    assert len(session.continuations) == 2
    cycle_events = [
        entry.payload
        for entry in session.session.tape.entries
        if entry.payload.get("type") == "host.goal_cycle"
    ]
    assert [ev["data"]["source"] for ev in cycle_events] == ["goal", "goal"]


@pytest.mark.asyncio
async def test_continuation_completes_active_goal_across_cycles(
    tmp_path: Path,
) -> None:
    session = _CyclingSession("s1")
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(
            loop_result=LoopResult(
                status=LoopStatus.MAX_STEPS,
                steps=[],
                assistant_text="working",
            )
        )

    result = await (await host.submit("s1", "start", on_turn=first_cycle)).wait()

    assert result is not None
    assert result.loop_result.status is LoopStatus.COMPLETED
    assert session.continuations == [GOAL_CONTINUATION_PROMPT]
    cycle_events = [
        entry.payload
        for entry in session.session.tape.entries
        if entry.payload.get("type") == "host.goal_cycle"
    ]
    assert cycle_events == [
        {
            "type": "host.goal_cycle",
            "data": {
                "previous_status": "max_steps",
                "next_cycle": 2,
                "source": "goal",
            },
        }
    ]
    snapshot = host.snapshot("s1")
    assert snapshot.status is HostRunStatus.COMPLETED
    assert snapshot.reason == "goal_met"
    assert snapshot.cycle == 2
    assert snapshot.max_cycles == 6


@pytest.mark.asyncio
async def test_continuation_pauses_once_when_cycle_budget_is_exhausted(
    tmp_path: Path,
) -> None:
    session = _CyclingSession(
        "s1",
        continuation_results=[_loop(LoopStatus.MAX_STEPS) for _ in range(5)],
    )
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
        # High failure cap: this test pins the *cycle* budget, not the
        # consecutive-stall brake (see the stall-cap test below).
        config=HostConfig(max_consecutive_cycle_failures=10),
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=_loop(LoopStatus.MAX_STEPS))

    await (await host.submit("s1", "start", on_turn=first_cycle)).wait()

    assert len(session.continuations) == 5
    snapshot = host.snapshot("s1")
    assert snapshot.status is HostRunStatus.PAUSED
    assert snapshot.reason == "goal_cycle_budget_exhausted"
    assert snapshot.cycle == 6
    paused = [
        entry
        for entry in session.session.tape.entries
        if entry.payload.get("type") == "host.run_state"
        and entry.payload["data"]["status"] == "paused"
    ]
    assert len(paused) == 1


def _working_loop() -> LoopResult:
    """MAX_STEPS result that recorded a tool call (i.e. new evidence)."""
    return LoopResult(
        status=LoopStatus.MAX_STEPS,
        steps=[LoopStep(index=1, tool_call_count=1)],
        assistant_text="working",
    )


@pytest.mark.asyncio
async def test_continuation_stops_at_consecutive_stall_cap(tmp_path: Path) -> None:
    """Evidence-free MAX_STEPS cycles pause at the configured failure cap.

    Without the counter wired through ``decide`` a judge goal that ends every
    cycle at MAX_STEPS with zero progress burns the whole ``max_goal_cycles``
    budget. Two consecutive stalls must stop the run after two cycles.
    """
    session = _CyclingSession(
        "s1",
        continuation_results=[_loop(LoopStatus.MAX_STEPS) for _ in range(5)],
    )
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
        config=HostConfig(
            max_goal_cycles=6,
            max_consecutive_cycle_failures=2,
        ),
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=_loop(LoopStatus.MAX_STEPS))

    await (await host.submit("s1", "start", on_turn=first_cycle)).wait()

    # Two cycles ran (initial + one continuation); the third never started.
    assert len(session.continuations) == 1
    snapshot = host.snapshot("s1")
    assert snapshot.status is HostRunStatus.PAUSED
    assert snapshot.cycle == 2


@pytest.mark.asyncio
async def test_continuation_evidence_resets_the_stall_counter(tmp_path: Path) -> None:
    """A cycle that recorded tool/assistant evidence is not a stall.

    The brake must only fire on cycles that did no work; a goal whose cycles
    all end at MAX_STEPS after doing work still gets its full cycle budget.
    """
    session = _CyclingSession(
        "s1",
        continuation_results=[_working_loop() for _ in range(5)],
    )
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
        config=HostConfig(
            max_goal_cycles=6,
            max_consecutive_cycle_failures=2,
        ),
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=_working_loop())

    await (await host.submit("s1", "start", on_turn=first_cycle)).wait()

    assert len(session.continuations) == 5
    assert host.snapshot("s1").cycle == 6


class _ControlledSession(_CyclingSession):
    """Fake session that flips a host control flag inside a continuation cycle."""

    def __init__(self, session_id: str, flag: str) -> None:
        super().__init__(
            session_id,
            continuation_results=[_loop(LoopStatus.MAX_STEPS)],
        )
        self.flag = flag
        self.paused = False
        self.cancelled = False

    async def submit_user(self, text: str) -> LoopResult:
        result = await super().submit_user(text)
        setattr(self, self.flag, True)
        return result


def _snapshots() -> dict[str, HostRunSnapshot]:
    return {
        "s1": HostRunSnapshot(
            session_id="s1",
            status=HostRunStatus.RUNNING,
            cycle=1,
            max_cycles=6,
        )
    }


async def _run_controlled(session: _ControlledSession) -> dict[str, HostRunSnapshot]:
    snapshots = _snapshots()
    await continue_goal(
        session,
        HostTurnResult(loop_result=_loop(LoopStatus.MAX_STEPS)),
        config=HostConfig(),
        snapshots=snapshots,
        cancel_requested=lambda: session.cancelled,
        pause_requested=lambda: session.paused,
    )
    return snapshots


@pytest.mark.asyncio
async def test_pause_landing_during_cycle_is_persisted_as_user_pause() -> None:
    """A pause during a cycle stops continuation as PAUSED/user_pause."""
    session = _ControlledSession("s1", "paused")
    snapshots = await _run_controlled(session)

    assert session.continuations == [GOAL_CONTINUATION_PROMPT]
    assert snapshots["s1"].status is HostRunStatus.PAUSED
    assert snapshots["s1"].reason == "user_pause"


@pytest.mark.asyncio
async def test_cancel_landing_during_cycle_is_persisted_as_user_cancel() -> None:
    """A cancel during a cycle stops continuation as CANCELLED/user_cancel."""
    session = _ControlledSession("s1", "cancelled")
    snapshots = await _run_controlled(session)

    assert session.continuations == [GOAL_CONTINUATION_PROMPT]
    assert snapshots["s1"].status is HostRunStatus.CANCELLED
    assert snapshots["s1"].reason == "user_cancel"


@pytest.mark.asyncio
async def test_cancel_during_continuation_wins_without_orphan_task(
    tmp_path: Path,
) -> None:
    started = asyncio.Event()

    class BlockingSession(_CyclingSession):
        async def submit_user(self, text: str) -> LoopResult:
            self.continuations.append(text)
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    session = BlockingSession("s1")
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=_loop(LoopStatus.MAX_STEPS))

    submission = await host.submit("s1", "start", on_turn=first_cycle)
    await started.wait()
    await host.cancel("s1")

    assert submission.task.done()
    assert host.snapshot("s1").status is HostRunStatus.CANCELLED
    assert session.continuations == [GOAL_CONTINUATION_PROMPT]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "status", "reason"),
    [
        (_loop(LoopStatus.PROVIDER_ERROR), HostRunStatus.PAUSED, "provider_error"),
        (
            _loop(LoopStatus.PROVIDER_ERROR, error_type="ContextLengthError"),
            HostRunStatus.FAILED,
            "context_irreducible",
        ),
        (_loop(LoopStatus.TOOL_ERROR), HostRunStatus.FAILED, "tool_error"),
    ],
)
async def test_continuation_maps_terminal_failures(
    tmp_path: Path,
    result: LoopResult,
    status: HostRunStatus,
    reason: str,
) -> None:
    session = _CyclingSession("s1")
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=result)

    await (await host.submit("s1", "start", on_turn=first_cycle)).wait()

    snapshot = host.snapshot("s1")
    assert snapshot.status is status
    assert snapshot.reason == reason
    assert session.continuations == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "goal",
    [None, SimpleNamespace(status="active", gate_kind="shell")],
)
async def test_non_judge_work_never_continues(
    tmp_path: Path,
    goal: object | None,
) -> None:
    session = _CyclingSession("s1")
    session.goal = goal
    session.tasks = SimpleNamespace(open_tasks=lambda: ["still open"])
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=_loop(LoopStatus.MAX_STEPS))

    await (await host.submit("s1", "start", on_turn=first_cycle)).wait()

    assert session.continuations == []
    snapshot = host.snapshot("s1")
    assert snapshot.status is HostRunStatus.COMPLETED
    assert snapshot.max_cycles == 1


@pytest.mark.asyncio
async def test_max_goal_cycles_one_preserves_single_run_behavior(
    tmp_path: Path,
) -> None:
    session = _CyclingSession("s1")
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=lambda *_args, **_kwargs: session,
        config=HostConfig(max_goal_cycles=1),
    )
    host.open_session("s1")

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=_loop(LoopStatus.MAX_STEPS))

    await (await host.submit("s1", "start", on_turn=first_cycle)).wait()

    assert session.continuations == []
    snapshot = host.snapshot("s1")
    assert snapshot.status is HostRunStatus.PAUSED
    assert snapshot.reason == "goal_cycle_budget_exhausted"
    assert snapshot.cycle == 1


class _FakeProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        from sake.provider.types.provider_config import ProviderConfig

        self.responses = deque(responses)
        self.calls: list[list[MessageInput]] = []
        self.active = 0
        self.max_active = 0
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **_kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append(messages)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            return self.responses.popleft()
        finally:
            self.active -= 1

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        response = await self.create_chat_completion(messages, model, **kwargs)
        yield StreamEvent(type="done", response=response)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _response(
    content: str,
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=(
                    FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
                ),
                message=Message(
                    role=Role.ASSISTANT,
                    content=content,
                    tool_calls=tool_calls,
                ),
            )
        ]
    )


@pytest.mark.asyncio
async def test_continuation_runs_real_bounded_loops_with_fake_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    seed = tmp_path / "seed.txt"
    seed.write_text("evidence", encoding="utf-8")
    provider = _FakeProvider(
        [
            _response(
                "checking",
                tool_calls=[
                    ChatCompletionMessageToolCall(
                        id="read-1",
                        type="function",
                        function=Function(
                            name="read",
                            arguments='{"path":"seed.txt"}',
                        ),
                    )
                ],
            ),
            _response("done"),
        ]
    )
    store = FileTapeStore(tmp_path / "sessions")
    session = build_app_runtime(
        tmp_path,
        store=store,
        provider=provider,
        trusted=True,
    )
    session.loop_config = LoopConfig(max_steps=1, stream=False)
    session.goal = Goal(objective="finish", gate_kind="judge")
    judge = AsyncMock()
    judge.evaluate = AsyncMock(
        return_value=Verdict(ok=True, reason="done"),
    )
    session._rebuild_judge = lambda _session: judge
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=lambda *_args, **_kwargs: session,
    )
    sid = host.adopt(session)

    async def first_cycle(_ctx: object) -> HostTurnResult:
        return HostTurnResult(loop_result=await session.submit_user("start"))

    result = await (await host.submit(sid, "start", on_turn=first_cycle)).wait()

    assert result is not None
    assert result.loop_result.status is LoopStatus.COMPLETED
    assert provider.max_active == 1
    assert len(provider.calls) == 2
    continuation_entries = [
        entry
        for entry in session.session.tape.entries
        if entry.kind_value == "user"
        and entry.payload.get("content") == GOAL_CONTINUATION_PROMPT
    ]
    assert len(continuation_entries) == 1
    judge.evaluate.assert_awaited_once()
    assert host.snapshot(sid).reason == "goal_met"
