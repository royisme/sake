"""Tool pipeline stages, repeat and file guards, and spill storage."""

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.loop.loop_gate import update_failure_streaks
from sake.agent.runtime.events import BeforeToolCall, EventBus
from sake.agent.runtime.executor import ToolExecutor
from sake.agent.runtime.pipeline import FrozenToolStep, ToolExecutionPipeline
from sake.agent.runtime.spill import ARTIFACTS_DIR, SpillPolicy, SpillStore
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.types import RuntimeConfig, ToolPolicyRequest
from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolResult,
    ToolSideEffect,
)
from sake.agent.tools.guard import FileObservationGuard, RepeatToolGuard
from sake.agent.tools.policy import PolicyDecision
from sake.capability.tools import create_core_registry
from sake.provider.types import ChatCompletionMessageToolCall, Function

RUNTIME = Path(__file__).resolve().parents[1] / "src" / "sake" / "agent" / "runtime"
TOOLS = RUNTIME.parent / "tools"


def call(name: str, call_id: str, **arguments: Any) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(arguments)),
    )


class EchoInput(BaseModel):
    value: str


def echo_registry(
    handler: Any,
    *,
    side_effect: ToolSideEffect = ToolSideEffect.NONE,
    max_output_bytes: int | None = None,
) -> ToolRegistry:
    return ToolRegistry([echo_tool(handler, side_effect, max_output_bytes)])


def echo_tool(
    handler: Any,
    side_effect: ToolSideEffect = ToolSideEffect.NONE,
    max_output_bytes: int | None = None,
    name: str = "echo",
) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=f"Echo a string as {name}.",
        input_model=EchoInput,
        handler=handler,
        side_effect=side_effect,
        permission=ToolPermission.READ_WORKSPACE,
        max_output_bytes=max_output_bytes,
    )


def late_tool() -> ToolDefinition:
    return echo_tool(ok_echo, name="late")


async def failing_echo(input_data: BaseModel) -> ToolOutput:
    raise ToolExecutionError("boom")


async def ok_echo(input_data: BaseModel) -> ToolOutput:
    return ToolOutput(content=EchoInput.model_validate(input_data).value)


async def run(executor: ToolExecutor, tool_calls: list[ChatCompletionMessageToolCall]):
    return (await executor.execute(tool_calls)).results


def core_session(tmp_path: Path, **config: Any) -> ToolExecutor:
    return ToolExecutor(
        RuntimeConfig(workspace=tmp_path, **config),
        create_core_registry(tmp_path),
        InMemoryTape(),
    )


@pytest.mark.parametrize(
    ("module", "budget"),
    [
        ("executor.py", 380),
        ("pipeline.py", 250),
        ("spill.py", 200),
    ],
)
def test_runtime_module_line_budgets(module: str, budget: int) -> None:
    assert len((RUNTIME / module).read_text(encoding="utf-8").splitlines()) <= budget


def test_guard_module_line_budget() -> None:
    assert len((TOOLS / "guard.py").read_text(encoding="utf-8").splitlines()) <= 220


@pytest.mark.asyncio
async def test_repeat_reminder_escalates_on_third_fifth_and_eighth(tmp_path) -> None:
    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        echo_registry(failing_echo),
        InMemoryTape(),
    )
    results = await run(
        executor,
        [call("echo", f"c{n}", value="same") for n in range(1, 10)],
    )

    for count, result in enumerate(results, start=1):
        assert result.status == "error"
        assert result.metadata.get("repeat_count") == (count if count > 1 else None)
    reminders = [
        r.content.split("<system-reminder>")[1]
        for r in results
        if r.metadata.get("repeat_reminder")
    ]
    assert [
        r.metadata["repeat_count"] for r in results if r.metadata.get("repeat_reminder")
    ] == [3, 5, 8]
    assert len(set(reminders)) == 3
    assert "hard loop gate" in reminders[2]


@pytest.mark.asyncio
async def test_repeat_guard_counts_rejected_calls_and_resets_per_turn(tmp_path) -> None:
    def deny(request: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(allowed=False, reason="no")

    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        echo_registry(ok_echo),
        InMemoryTape(),
        policy=deny,
    )
    denied = await run(executor, [call("echo", f"c{n}", value="x") for n in range(3)])
    assert [r.status for r in denied] == ["denied"] * 3
    assert "repeat_reminder" not in denied[1].metadata
    assert denied[2].metadata["repeat_reminder"] is True
    assert "<system-reminder>" in denied[2].content

    executor.reset_turn_guards()
    (again,) = await run(executor, [call("echo", "c9", value="x")])
    assert "repeat_count" not in again.metadata
    assert "repeat_reminder" not in again.metadata


def test_repeat_guard_distinguishes_arguments() -> None:
    guard = RepeatToolGuard()
    assert [guard.observe("echo", {"value": "a", "n": 1}) for _ in range(3)] == [
        1,
        2,
        3,
    ]
    assert guard.observe("echo", {"n": 1, "value": "a"}) == 4
    assert guard.observe("echo", {"value": "b", "n": 1}) == 1
    assert guard.observe("other", {"value": "a", "n": 1}) == 1
    guard.reset()
    assert guard.observe("echo", {"value": "a", "n": 1}) == 1


def test_soft_reminder_and_hard_loop_gate_are_independent(tmp_path) -> None:
    guard = RepeatToolGuard()
    results: list[ToolResult] = []
    for count in range(1, 4):
        result = ToolResult(
            tool_call_id=f"c{count}",
            tool_name="bash",
            status="error",
            content="fail",
        )
        results.append(guard.apply(result, guard.observe("bash", {"cmd": "x"})))
    assert results[2].metadata["repeat_reminder"] is True

    streaks: dict[str, int] = {}
    assert update_failure_streaks(results[:2], streaks, 3) is None
    tripped = update_failure_streaks(results[2:], streaks, 3)
    assert tripped is not None
    assert tripped[0].tool_name == "bash"
    assert tripped[1] == 3

    varying = [
        ToolResult(tool_call_id="v", tool_name="bash", status="error", content="f")
    ]
    streaks = {}
    for _ in range(2):
        update_failure_streaks(varying, streaks, 3)
    assert update_failure_streaks(varying, streaks, 3) is not None
    assert (
        guard.apply(varying[0], guard.observe("bash", {"cmd": "first"})).metadata == {}
    )


@pytest.mark.asyncio
async def test_edit_requires_a_prior_read(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("one\n", encoding="utf-8")
    executor = core_session(tmp_path, enable_fs_observation_guard=True)

    (unread,) = await run(
        executor,
        [call("edit", "e1", path=str(target), old="one", new="two")],
    )
    assert unread.status == "denied"
    assert unread.metadata["error_code"] == "FS_NOT_OBSERVED"
    assert target.read_text(encoding="utf-8") == "one\n"

    (read,) = await run(executor, [call("read", "r1", path=str(target))])
    assert read.status == "ok"
    (edited,) = await run(
        executor,
        [call("edit", "e2", path=str(target), old="one", new="two")],
    )
    assert edited.status == "ok"
    assert target.read_text(encoding="utf-8") == "two\n"


@pytest.mark.asyncio
async def test_edit_rejects_a_file_changed_outside_the_session(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("one\n", encoding="utf-8")
    executor = core_session(tmp_path, enable_fs_observation_guard=True)
    await run(executor, [call("read", "r1", path=str(target))])

    target.write_text("one!\n", encoding="utf-8")
    future = time.time_ns() + 10_000_000_000
    os.utime(target, ns=(future, future))
    (stale,) = await run(
        executor,
        [call("edit", "e1", path=str(target), old="one", new="two")],
    )
    assert stale.status == "denied"
    assert stale.metadata["error_code"] == "FS_VERSION_CONFLICT"

    await run(executor, [call("read", "r2", path=str(target))])
    (edited,) = await run(
        executor,
        [call("edit", "e2", path=str(target), old="one", new="two")],
    )
    assert edited.status == "ok"
    assert target.read_text(encoding="utf-8") == "two!\n"


@pytest.mark.asyncio
async def test_write_may_create_but_not_clobber_unread_files(tmp_path: Path) -> None:
    existing = tmp_path / "existing.txt"
    existing.write_text("keep\n", encoding="utf-8")
    executor = core_session(tmp_path, enable_fs_observation_guard=True)

    (clobber,) = await run(
        executor, [call("write", "w1", path=str(existing), content="new")]
    )
    assert clobber.metadata["error_code"] == "FS_NOT_OBSERVED"
    (created,) = await run(
        executor, [call("write", "w2", path=str(tmp_path / "fresh.txt"), content="new")]
    )
    assert created.status == "ok"
    assert (tmp_path / "fresh.txt").read_text(encoding="utf-8") == "new"
    assert existing.read_text(encoding="utf-8") == "keep\n"


@pytest.mark.asyncio
async def test_file_guard_is_off_by_default(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("one\n", encoding="utf-8")
    executor = core_session(tmp_path)
    (edited,) = await run(
        executor, [call("edit", "e1", path=str(target), old="one", new="two")]
    )
    assert edited.status == "ok"


def test_file_guard_ignores_directories_and_missing_files(tmp_path: Path) -> None:
    guard = FileObservationGuard()
    assert guard.check_write(tmp_path / "new.txt", allow_create=True) is None
    assert guard.check_write(tmp_path, allow_create=False) is None
    guard.record_read(tmp_path)
    assert guard.check_write(tmp_path, allow_create=False) is None
    assert guard.check_write(tmp_path / "new.txt", allow_create=False) is not None


@pytest.mark.asyncio
async def test_step_tool_table_is_frozen_per_batch(tmp_path: Path) -> None:
    registry = echo_registry(ok_echo, side_effect=ToolSideEffect.WRITE)
    bus = EventBus()

    def register_late(event: BeforeToolCall) -> BeforeToolCall:
        registry.register(late_tool())
        return event

    bus.subscribe(register_late, event_type=BeforeToolCall)
    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path), registry, InMemoryTape(), bus=bus
    )

    first, second = await run(
        executor,
        [call("echo", "c1", value="x"), call("late", "c2", value="y")],
    )
    assert (first.status, second.status) == ("ok", "unknown_tool")

    (known,) = await run(executor, [call("late", "c3", value="y")])
    assert (known.status, known.content) == ("ok", "y")


def test_frozen_step_copies_definitions() -> None:
    registry = echo_registry(ok_echo)
    step = FrozenToolStep.capture(registry)
    registry.register(
        ToolDefinition(
            name="extra",
            description="Extra.",
            input_model=EchoInput,
            handler=ok_echo,
            side_effect=ToolSideEffect.NONE,
            permission=ToolPermission.READ_WORKSPACE,
        )
    )
    assert step.tools.names() == ["echo"]
    assert registry.names() == ["echo", "extra"]


@pytest.mark.asyncio
async def test_spill_keeps_head_and_tail_and_writes_artifact(tmp_path: Path) -> None:
    text = "HEAD-" + "x" * 100 + "-TAIL\n" * 5000
    store = SpillStore(SpillPolicy(max_total_bytes=10_000_000))

    content, ref = await store.spill(
        tmp_path, "call/../1", text, session_id="s1", max_bytes=60
    )

    assert ref is not None
    assert content.startswith("HEAD-")
    assert content.rstrip().endswith("-TAIL")
    assert len(content.encode("utf-8")) > 60
    assert ref.session_id == "s1"
    assert ref.full_bytes == len(text.encode("utf-8"))
    assert ref.preview_bytes == len(content.encode("utf-8"))
    assert ref.line_count == len(text.splitlines())
    assert ref.truncated is True
    artifact = Path(ref.artifact_path)
    assert artifact == tmp_path / ARTIFACTS_DIR / "s1" / "call_.._1.txt"
    assert artifact.read_text(encoding="utf-8") == text

    (same, none) = await store.spill(tmp_path, "c2", "short", max_bytes=60)
    assert (same, none) == ("short", None)


@pytest.mark.asyncio
async def test_spill_degrades_when_artifact_write_fails(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    content, ref = await SpillStore().spill(
        tmp_path / "blocker" / "nested", "c1", "abcdef" * 10, max_bytes=20
    )

    assert ref is None
    assert content.startswith("abcdefabcdef")


@pytest.mark.asyncio
async def test_spill_gc_drops_expired_then_oldest_over_quota(tmp_path: Path) -> None:
    policy = SpillPolicy(max_total_bytes=25, max_age_seconds=100)
    store = SpillStore(policy)
    directory = tmp_path / ARTIFACTS_DIR / "default"
    directory.mkdir(parents=True)
    now = time.time()
    ages = {"a.txt": 500, "b.txt": 50, "c.txt": 10, "d.txt": 5}
    for name, age in ages.items():
        path = directory / name
        path.write_text("0123456789", encoding="utf-8")
        stamp = now - age
        os.utime(path, (stamp, stamp))

    stats = await store.gc(tmp_path)

    assert (stats.removed_files, stats.reclaimed_bytes, stats.remaining_bytes) == (
        2,
        20,
        20,
    )
    assert sorted(p.name for p in directory.iterdir()) == ["c.txt", "d.txt"]
    idle = await store.gc(tmp_path)
    assert (idle.removed_files, idle.remaining_bytes) == (0, 20)
    assert (await SpillStore().gc(tmp_path / "missing")).removed_files == 0


@pytest.mark.asyncio
async def test_executor_reports_spill_reference(tmp_path: Path) -> None:
    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        echo_registry(ok_echo, max_output_bytes=8),
        InMemoryTape(),
    )

    (result,) = await run(executor, [call("echo", "c1", value="abcdefghij")])

    metadata = result.metadata
    assert metadata["truncated"] is True
    assert metadata["max_bytes"] == 8
    assert metadata["full_bytes"] == 10
    assert metadata["artifact_path"] == str(
        tmp_path / ARTIFACTS_DIR / "default" / "c1.txt"
    )
    assert metadata["spill_ref"]["artifact_path"] == metadata["artifact_path"]
    assert metadata["spill_ref"]["full_bytes"] == 10
    assert result.content.startswith("abcd")
    assert result.content.rstrip().endswith("ij")
    assert "<system-reminder>" not in result.content


def test_pipeline_wires_guards_from_config() -> None:
    class Hooks:
        async def emit_update(self, *args: Any, **kwargs: Any) -> None: ...
        async def before_tool_call(self, *args: Any, **kwargs: Any) -> Any: ...
        async def policy_decision(self, *args: Any, **kwargs: Any) -> Any: ...

    config = RuntimeConfig(workspace=Path.cwd(), repeat_reminder_thresholds=(2,))
    pipeline = ToolExecutionPipeline(Hooks(), config, echo_registry(ok_echo))
    assert pipeline.repeats.thresholds == (2,)
    assert isinstance(pipeline.files, FileObservationGuard)
    assert pipeline.spill.policy.max_inline_bytes == config.max_tool_output_bytes
