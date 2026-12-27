"""Runtime last-mile wiring, structured-output sealing, and sub-agent trees."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.harness import Goal
from sake.agent.harness.run_flow import submit_user
from sake.agent.harness.run_state import GoalOutcome, RunState
from sake.agent.harness.subagent_tree import (
    SealState,
    StructuredOutputSeal,
    SubagentDepthExceeded,
    SubagentTreeTracker,
    TreeWaitResult,
    UnknownSubagentParent,
)
from sake.agent.loop import LoopConfig, LoopResult, LoopStatus
from sake.agent.runtime.executor import ToolExecutor
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.types import RuntimeConfig, ToolPolicyRequest
from sake.agent.tools import ToolRegistry, ToolResult
from sake.agent.tools.policy import PolicyDecision
from tests.test_tool_pipeline_and_guards import call, echo_registry, ok_echo


def _completed(text: str = "done") -> LoopResult:
    return LoopResult(
        status=LoopStatus.COMPLETED,
        steps=[],
        assistant_text=text,
        stop_reason="end_turn",
    )


def _events(tape: InMemoryTape, event_type: str) -> list[dict[str, Any]]:
    return [
        e.payload["data"] for e in tape.entries if e.payload.get("type") == event_type
    ]


class _FlowHost:
    def __init__(self, on_run: Any = None) -> None:
        self.session = SimpleNamespace(tape=InMemoryTape())
        self.on_run = on_run
        self.provider = "fake"
        self.record = SimpleNamespace(meta=SimpleNamespace(id="run"))
        self.skills: list[Any] = []
        self.memory_store = None
        self.memory_provider = None
        self.run_state = RunState()
        self._rebuild_judge = None
        self._judge = None
        self.rebuild_prompt = None

    async def _run_agent_once(self) -> LoopResult:
        if self.on_run is not None:
            await self.on_run()
        return _completed()

    async def _retry_after_context_overflow(self, result: LoopResult) -> LoopResult:
        return result

    async def _maybe_preflight_compact(self) -> None: ...

    async def _maybe_idle_compact(self) -> None: ...

    def _maybe_threshold_checkpoints(self) -> None: ...


def _guard_executor(tmp_path: Any) -> ToolExecutor:
    def deny(request: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(allowed=False, reason="no")

    return ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        echo_registry(ok_echo),
        InMemoryTape(),
        policy=deny,
    )


async def _repeat(executor: ToolExecutor, n: int) -> list[ToolResult]:
    results: list[ToolResult] = []
    for i in range(n):
        batch = await executor.execute([call("echo", f"c{i}", value="x")])
        results.extend(batch.results)
    return results


async def test_repeat_guard_counts_reset_on_each_user_turn(tmp_path) -> None:
    executor = _guard_executor(tmp_path)
    host = _FlowHost()
    host.session.executor = executor

    async def first_turn() -> None:
        results = await _repeat(executor, 3)
        assert results[2].metadata["repeat_count"] == 3

    host.on_run = first_turn
    await submit_user(host, "one")  # type: ignore[arg-type]

    async def second_turn() -> None:
        first, second = await _repeat(executor, 2)
        assert "repeat_count" not in first.metadata
        assert second.metadata["repeat_count"] == 2

    host.on_run = second_turn
    await submit_user(host, "two")  # type: ignore[arg-type]

    (still_counting,) = await _repeat(executor, 1)
    assert still_counting.metadata["repeat_count"] == 3


async def test_flow_host_without_executor_still_runs() -> None:
    host = _FlowHost()
    result = await submit_user(host, "hi")  # type: ignore[arg-type]
    assert result.status is LoopStatus.COMPLETED
    assert "executor" not in vars(host.session)


async def test_mock_executor_guard_reset_is_called() -> None:
    from unittest.mock import MagicMock

    host = _FlowHost()
    executor = MagicMock()
    host.session.executor = executor
    await submit_user(host, "hi")  # type: ignore[arg-type]
    executor.reset_turn_guards.assert_called_once_with()


@pytest.mark.parametrize(
    ("outcome", "tag"),
    [
        (GoalOutcome.MET, "goal_complete"),
        (GoalOutcome.BLOCKED, "goal_blocked"),
        (GoalOutcome.UNVERIFIED, "goal_blocked"),
        (GoalOutcome.REACTION_BUDGET, "goal_blocked"),
    ],
)
async def test_goal_terminal_outcome_records_wrapup_event(
    outcome: GoalOutcome, tag: str
) -> None:
    host = _FlowHost()
    host.goal = Goal(objective="ship it", status="paused")

    async def finish() -> None:
        host.session.tape.append_event(
            "goal", {"action": "pause", "reason": outcome.value, "evidence": "  ran  "}
        )
        host.run_state.goal_outcome = outcome

    host.on_run = finish
    await submit_user(host, "work")  # type: ignore[arg-type]

    (wrapup,) = _events(host.session.tape, "goal.wrapup")
    assert wrapup["outcome"] == outcome.value
    assert wrapup["context"].startswith(f"<{tag}>")
    assert wrapup["context"].endswith(f"</{tag}>")
    assert 'Goal: "ship it"' in wrapup["context"]
    assert "Outcome: " + outcome.value in wrapup["context"]
    assert "Evidence:\nran\n" in wrapup["context"]


async def test_wrapup_without_evidence_and_without_goal_object() -> None:
    host = _FlowHost()
    host.goal = Goal(objective="ship it")

    async def finish() -> None:
        host.run_state.goal_outcome = GoalOutcome.MET

    host.on_run = finish
    await submit_user(host, "work")  # type: ignore[arg-type]
    (wrapup,) = _events(host.session.tape, "goal.wrapup")
    assert "Evidence:\n(none recorded)" in wrapup["context"]

    bare = _FlowHost()
    await submit_user(bare, "work")  # type: ignore[arg-type]
    assert _events(bare.session.tape, "goal.wrapup") == []


async def test_non_terminal_turn_records_no_wrapup() -> None:
    host = _FlowHost()
    host.goal = Goal(objective="ship it")
    await submit_user(host, "work")  # type: ignore[arg-type]
    assert _events(host.session.tape, "goal.wrapup") == []


class Finding(BaseModel):
    verdict: str
    score: int


async def test_seal_first_valid_commit_wins_under_concurrency() -> None:
    seal = StructuredOutputSeal()
    payloads = ['{"verdict":"a","score":1}', '{"verdict":"b","score":2}'] * 8
    results = await asyncio.gather(*(seal.try_commit(p, Finding) for p in payloads))

    winners = [r for r in results if r.committed]
    assert len(winners) == 1
    assert seal.state is SealState.COMMITTED
    assert seal.value is winners[0].value
    assert isinstance(seal.value, Finding)
    assert seal.value in (Finding(verdict="a", score=1), Finding(verdict="b", score=2))
    losers = [r for r in results if r is not winners[0]]
    assert len(losers) == 15
    assert all(r.already_sealed and r.value is None for r in losers)


async def test_seal_invalid_json_then_invalid_field_then_retry_commits() -> None:
    seal = StructuredOutputSeal()

    broken = await seal.try_commit("{not json", Finding)
    assert not broken.committed and not broken.already_sealed
    assert broken.state is SealState.OPEN
    assert broken.errors[0]["type"] == "json_invalid"

    wrong = await seal.try_commit('{"verdict":"a","score":"high"}', Finding)
    assert wrong.state is SealState.OPEN
    assert [e["loc"] for e in wrong.errors] == [("score",)]
    assert "- score: " in wrong.retry_prompt
    assert seal.value is None

    good = await seal.try_commit({"verdict": "a", "score": 3}, Finding)
    assert good.committed and good.value == Finding(verdict="a", score=3)


async def test_seal_accepts_instance_and_bytes() -> None:
    seal = StructuredOutputSeal()
    instance = await seal.try_commit(Finding(verdict="v", score=1), Finding)
    assert instance.committed and instance.value is not None
    other = StructuredOutputSeal()
    raw = await other.try_commit(b'{"verdict":"v","score":1}', Finding)
    assert raw.value == Finding(verdict="v", score=1)


def test_tree_depth_registration_and_rejection() -> None:
    tracker = SubagentTreeTracker(max_depth=3)
    assert tracker.register("a", task="root child") == 1
    assert tracker.register("b", parent_id="a") == 2
    assert tracker.register("c", parent_id="b") == 3
    assert tracker.children == {None: ("a",), "a": ("b",), "b": ("c",)}

    with pytest.raises(SubagentDepthExceeded) as info:
        tracker.register("d", parent_id="c")
    assert (info.value.depth, info.value.max_depth) == (4, 3)

    with pytest.raises(UnknownSubagentParent):
        tracker.register("e", parent_id="missing")
    with pytest.raises(ValueError):
        tracker.register("a")
    with pytest.raises(ValueError):
        SubagentTreeTracker(max_depth=0)
    with pytest.raises(KeyError):
        tracker.mark_done("zzz")


def test_active_descendants_excludes_root_and_done_nodes() -> None:
    tracker = SubagentTreeTracker()
    tracker.register("a")
    tracker.register("b", parent_id="a")
    tracker.register("c", parent_id="b")
    tracker.register("x")
    assert tracker.active_descendants("a") == ("b", "c")
    assert tracker.active_descendants("unknown-root") == ("a", "b", "c", "x")
    tracker.mark_done("b")
    assert tracker.active_descendants("a") == ("c",)
    tracker.mark_done("b")
    assert tracker.active_descendants("a") == ("c",)


async def test_wait_for_nested_tree_converges_concurrently() -> None:
    tracker = SubagentTreeTracker()
    tracker.register("a")
    tracker.register("b", parent_id="a")
    tracker.register("c", parent_id="b")
    tracker.register("x")

    async def finish(child_id: str, delay: float) -> None:
        await asyncio.sleep(delay)
        tracker.mark_done(child_id)

    async def converge():
        waiters = [
            asyncio.create_task(tracker.wait_for_tree_work("a")) for _ in range(5)
        ]
        await asyncio.sleep(0)
        assert tracker.active_descendants("a") == ("b", "c")
        await asyncio.gather(finish("c", 0.03), finish("a", 0.01), finish("b", 0.02))
        return await asyncio.gather(*waiters)

    results = await asyncio.gather(converge(), converge())
    assert [r for group in results for r in group] == [
        TreeWaitResult(complete=True)
    ] * 10

    still_open = SubagentTreeTracker()
    still_open.register("a")
    still_open.register("b", parent_id="a")
    still_open.mark_done("a")
    timed = await still_open.wait_for_tree_work("a", timeout=0.01)
    assert timed.timed_out and not timed.complete
    assert timed.pending == ("b",)


async def test_wait_for_tree_cancellation_leaves_tree_intact() -> None:
    tracker = SubagentTreeTracker()
    tracker.register("a")
    task = asyncio.create_task(tracker.wait_for_tree_work("root"))
    while not tracker._waiters:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tracker.active_descendants("root") == ("a",)
    tracker.mark_done("a")
    done = await tracker.wait_for_tree_work("root", timeout=0.01)
    assert done == TreeWaitResult(complete=True)


def _subagent_host(outputs: list[str]) -> tuple[SimpleNamespace, InMemoryTape]:
    tape = InMemoryTape()
    host = SimpleNamespace(
        provider=SimpleNamespace(
            config=SimpleNamespace(reasoning=None, max_tokens=None),
            request_options=lambda **_: {},
        ),
        profile=None,
        model=None,
        role_models={},
        client_for_profile_fn=None,
        goal=None,
        tasks=SimpleNamespace(render=lambda: ""),
        loop_config=LoopConfig(max_steps=60),
        _subagents_in_flight=0,
        _provider_request_kwargs=lambda: {},
    )
    host.session = SimpleNamespace(
        tape=tape,
        config=SimpleNamespace(
            system_prompt="sys", model_copy=lambda *, update: host.session.config
        ),
        executor=SimpleNamespace(policy=None),
        bus=SimpleNamespace(emit=None),
    )
    host.outputs = iter(outputs)
    return host, tape


def _fake_subagent_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from sake.agent.harness import subagents as mod

    class FakeLoop:
        def __init__(self, client: Any, sub: Any, *args: Any, **kwargs: Any) -> None:
            self.sub = sub

        async def run(self) -> LoopResult:
            owner = self.sub.config.owner
            return _completed(next(owner.outputs))

    class FakeSubSession:
        def __init__(self, config: Any, registry: Any, **kwargs: Any) -> None:
            self.config = config
            self.bus = SimpleNamespace(subscribe=lambda *a, **k: None)

    monkeypatch.setattr(mod, "AgentLoop", FakeLoop)
    monkeypatch.setattr(mod, "RuntimeSession", FakeSubSession)


async def test_run_subagent_tracks_tree_and_seals_output(monkeypatch) -> None:
    from sake.agent.harness import subagents as mod

    host, tape = _subagent_host(
        ["not json", '{"verdict":"ok","score":1}', '{"verdict":"late","score":9}']
    )
    host.session.config.owner = host
    _fake_subagent_runtime(monkeypatch)
    registry = ToolRegistry()
    typed_host = host  # type: ignore[assignment]

    seal = StructuredOutputSeal()
    first = await mod.run_structured_subagent(
        typed_host, "t1", registry, None, Finding, seal=seal, child_id="a"
    )
    second = await mod.run_structured_subagent(
        typed_host,
        "t2",
        registry,
        None,
        Finding,
        seal=seal,
        child_id="b",
        parent_id="a",
    )
    text = await mod.run_subagent(typed_host, "t3", registry, None)

    assert not first.commit.committed
    assert first.commit.errors[0]["type"] == "json_invalid"
    assert second.commit.committed
    assert second.value == Finding(verdict="ok", score=1)
    assert second.text == '{"verdict":"ok","score":1}'
    assert (first.depth, second.depth) == (1, 2)
    assert text == '{"verdict":"late","score":9}'
    assert host._subagents_in_flight == 0

    tree = host.subagent_tree
    assert isinstance(tree, SubagentTreeTracker)
    assert tree.active_descendants("a") == ()
    assert tree.children[None][0] == "a"
    assert await tree.wait_for_tree_work("root") == TreeWaitResult(complete=True)
    starts = _events(tape, "subagent.start")
    assert [(s["child_id"], s["depth"]) for s in starts] == [
        ("a", 1),
        ("b", 2),
        (starts[2]["child_id"], 1),
    ]
    seals = _events(tape, "subagent.output_seal")
    assert [(s["committed"], s["already_sealed"]) for s in seals] == [
        (False, False),
        (True, False),
    ]
    assert len(_events(tape, "subagent.finish")) == 3


async def test_cancelled_structured_subagent_leaves_seal_open(monkeypatch) -> None:
    from sake.agent.harness import subagents as mod

    host, tape = _subagent_host(["partial"])
    host.session.config.owner = host

    class CancellingLoop:
        def __init__(self, client: Any, sub: Any, *args: Any, **kwargs: Any) -> None:
            self.sub = sub

        async def run(self) -> LoopResult:
            return LoopResult(
                status=LoopStatus.CANCELLED,
                steps=[],
                assistant_text="partial",
                stop_reason="cancelled",
            )

    _fake_subagent_runtime(monkeypatch)
    monkeypatch.setattr(mod, "AgentLoop", CancellingLoop)
    seal = StructuredOutputSeal()

    out = await mod.run_structured_subagent(
        host,
        "t",
        ToolRegistry(),
        None,
        Finding,
        seal=seal,
        child_id="a",  # type: ignore[arg-type]
    )
    assert seal.state is SealState.OPEN and out.value is None
    assert out.text == "partial"
    assert _events(tape, "subagent.output_seal") == [
        {"child_id": "a", "committed": False, "already_sealed": False, "errors": []}
    ]
    assert host.subagent_tree.active_descendants("root") == ()


async def test_run_subagent_rejects_overdeep_delegation(monkeypatch) -> None:
    from sake.agent.harness import subagents as mod

    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("over-deep delegation must not start a loop")

    monkeypatch.setattr(mod, "AgentLoop", boom)
    host, tape = _subagent_host([])
    host.subagent_tree = SubagentTreeTracker(max_depth=1)
    host.subagent_tree.register("a")

    out = await mod.run_structured_subagent(
        host,
        "t",
        ToolRegistry(),
        None,
        Finding,
        child_id="b",
        parent_id="a",  # type: ignore[arg-type]
    )
    assert out.depth == 0 and not out.commit.committed
    assert out.text == (
        "Cannot spawn sub-agent: depth 2 exceeds max_depth 1 for 'b' under 'a'"
    )
    assert _events(tape, "subagent.rejected")[0]["reason"] == (
        "depth 2 exceeds max_depth 1 for 'b' under 'a'"
    )
    assert host._subagents_in_flight == 0


async def test_subagent_caps_unlimited_parent_at_sixty(monkeypatch: Any) -> None:
    from sake.agent.harness import subagents as mod

    host, _tape = _subagent_host(["ok"])
    host.session.config.owner = host
    host.loop_config = LoopConfig(max_steps=None)
    captured: dict[str, Any] = {}

    class CapturingLoop:
        def __init__(
            self, client: Any, sub: Any, config: Any = None, **kwargs: Any
        ) -> None:
            captured["config"] = config

        async def run(self) -> LoopResult:
            return _completed("ok")

    _fake_subagent_runtime(monkeypatch)
    monkeypatch.setattr(mod, "AgentLoop", CapturingLoop)

    text = await mod.run_subagent(host, "t", ToolRegistry(), None)  # type: ignore[arg-type]

    assert text == "ok"
    assert captured["config"].max_steps == 60
