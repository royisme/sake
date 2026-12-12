"""File-backed goal lifecycle and evidence through the real host/runtime."""

import json
from types import SimpleNamespace

import pytest

from sake.agent.harness.goals import goal_from_tape
from sake.agent.judge import JudgeService, Verdict
from sake.agent.loop import LoopConfig
from sake.agent.tools import ToolResult
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.host import AgentHost, HostTurnResult
from sake.provider.types import Role
from sake.session import FileTapeStore
from tests.test_app_runtime import FakeProvider, _response, _tool_call
from tests.test_subagent_contract import _tool_response


class Judge:
    def __init__(self, verdict):
        self.verdict = verdict
        self.transcript = []

    async def evaluate(self, *, condition, transcript):
        self.transcript = transcript
        return self.verdict


def build(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(
        tmp_path, store=store, provider=FakeProvider([_response("done")]), trusted=True
    )
    runtime.loop_config = LoopConfig(stream=False)
    runtime._rebuild_judge = None
    runtime.memory_provider = None
    runtime.memory_store = None
    return runtime, store, SlashCommandRouter(runtime)


@pytest.mark.parametrize(
    ("verdict", "status", "reason", "goal_status"),
    [
        (Verdict(ok=True, reason="verified"), "completed", "goal_met", "complete"),
        (
            Verdict(ok=False, impossible=True, reason="blocked"),
            "paused",
            "goal_blocked",
            "paused",
        ),
        (
            Verdict(ok=True, judge_failed=True, reason="outage"),
            "paused",
            "goal_unverified",
            "paused",
        ),
        (
            Verdict(ok=False, reason="missing"),
            "paused",
            "goal_reaction_budget_exhausted",
            "paused",
        ),
    ],
)
async def test_host_goal_outcome_matches_file_replay(
    tmp_path, monkeypatch, verdict, status, reason, goal_status
):
    runtime, store, router = build(tmp_path, monkeypatch)
    await router.run("/goal implement task")
    runtime._judge = Judge(verdict)
    if not verdict.ok and not verdict.impossible:
        runtime.goal.react = runtime.session.config.max_goal_react
    sid = runtime.record.meta.id
    host = AgentHost(
        workspace=tmp_path, store=store, session_factory=lambda *a, **kw: runtime
    )

    async def turn(_ctx):
        return HostTurnResult(loop_result=await runtime.submit_user("work"))

    submission = await host.submit(sid, "work", on_turn=turn)
    await submission.wait()
    assert host.snapshot(sid).status == status
    assert host.snapshot(sid).reason == reason
    assert runtime.goal.status == goal_status
    replayed = goal_from_tape(store.load(sid).tape.entries)
    assert replayed == runtime.goal
    verdicts = [
        e
        for e in store.load(sid).tape.entries
        if e.payload.get("type") == "goal.verdict"
    ]
    assert len(verdicts) == 1


async def test_judge_reads_active_branch_tool_evidence(tmp_path, monkeypatch):
    runtime, _, _ = build(tmp_path, monkeypatch)
    tape = runtime.session.tape
    tape.append_user("original request")
    root = tape.active_leaf_id
    tape.append_user("ABANDONED CLAIM")
    tape.rewind(root)
    tape.append_assistant_response(
        _tool_response(_tool_call("check", "bash", '{"cmd":"false"}'))
    )
    tape.append_tool_result(
        ToolResult(
            tool_call_id="check",
            tool_name="bash",
            status="error",
            content="ACTUAL FAILURE",
            metadata={"exit_code": 1},
        )
    )
    tape.append_assistant_response(_response("unsupported success claim"))
    evidence = runtime._transcript_for_judge()
    text = json.dumps([m.model_dump(mode="json") for m in evidence])
    assert "ABANDONED CLAIM" not in text
    assert "ACTUAL FAILURE" in text
    assert "check" in text and "exit_code" in text
    assert runtime._last_assistant_message_id() is not None


async def test_goal_reaction_and_manual_transitions_survive_reload(
    tmp_path, monkeypatch
):
    runtime, store, router = build(tmp_path, monkeypatch)
    await router.run("/goal do work")
    runtime.session.tape.append_user("work")
    runtime._judge = Judge(Verdict(ok=False, reason="more work"))
    await runtime._goal_judge_gate()
    assert goal_from_tape(store.load(runtime.record.meta.id).tape.entries).react == 1
    for command in (
        "/goal pause",
        "/goal resume",
        "/goal clear",
        "/goal --no-gate manual",
        "/goal complete",
    ):
        await router.run(command)
        assert (
            goal_from_tape(store.load(runtime.record.meta.id).tape.entries)
            == runtime.goal
        )


async def test_failed_shell_gate_remains_active_after_reload(tmp_path, monkeypatch):
    runtime, store, router = build(tmp_path, monkeypatch)
    await router.run("/goal --no-gate work")
    await router.run("/goal gate false")
    await router.run("/goal complete")
    assert runtime.goal.status == "active"
    assert (
        goal_from_tape(store.load(runtime.record.meta.id).tape.entries) == runtime.goal
    )


async def test_missing_judge_pauses_without_losing_goal(tmp_path, monkeypatch):
    runtime, store, router = build(tmp_path, monkeypatch)
    await router.run("/goal task")
    runtime._judge = None
    await runtime._goal_judge_gate()
    assert runtime.goal.status == "paused"
    assert runtime.run_state.goal_outcome == "goal_unverified"
    assert (
        goal_from_tape(store.load(runtime.record.meta.id).tape.entries) == runtime.goal
    )


async def test_judge_budget_failure_never_calls_provider(monkeypatch):
    from sake.provider import model_registry
    from sake.provider.types import Message

    monkeypatch.setattr(
        model_registry, "lookup", lambda _: SimpleNamespace(context_window=64)
    )
    provider = FakeProvider([_response('{"ok":true,"reason":"done"}')])
    judge = JudgeService(provider=provider, model="small-judge")
    verdict = await judge.evaluate(
        condition="verify", transcript=[Message(role=Role.USER, content="x" * 10000)]
    )
    assert verdict.judge_failed and not verdict.ok
    assert not provider.calls


async def test_judge_budget_counts_multibyte_text_as_tokens(monkeypatch):
    from sake.provider import model_registry
    from sake.provider.types import Message

    monkeypatch.setattr(
        model_registry, "lookup", lambda _: SimpleNamespace(context_window=4000)
    )
    provider = FakeProvider([_response('{"ok":true,"reason":"verified"}')])
    judge = JudgeService(provider=provider, model="test-model")
    verdict = await judge.evaluate(
        condition="verify", transcript=[Message(role=Role.USER, content="汉" * 1000)]
    )
    assert verdict.ok and not verdict.judge_failed
    assert len(provider.calls) == 1


async def test_judge_cancellation_propagates():
    import asyncio

    class CancelledProvider(FakeProvider):
        async def create_chat_completion(self, *args, **kwargs):
            raise asyncio.CancelledError

    judge = JudgeService(provider=CancelledProvider([]), model="test-model")
    with pytest.raises(asyncio.CancelledError):
        await judge.evaluate(condition="verify", transcript=[])


async def test_clear_removes_previous_turn_success_evidence(tmp_path, monkeypatch):
    from sake.agent.harness.run_state import GoalOutcome

    runtime, _, router = build(tmp_path, monkeypatch)
    await router.run("/goal task")
    runtime.run_state.goal_outcome = GoalOutcome.MET
    await router.run("/goal clear")
    assert runtime.goal is None
    assert runtime.run_state.goal_outcome is None
