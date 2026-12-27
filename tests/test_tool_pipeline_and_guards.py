"""Tool pipeline stages, repeat and file guards, and spill storage."""

import asyncio
import json
import os
import re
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
    assert artifact.parent == tmp_path / ARTIFACTS_DIR / "s1"
    assert re.fullmatch(r"call_\.\._1-[0-9a-f]{12}\.txt", artifact.name)
    assert artifact.read_text(encoding="utf-8") == text

    (same, none) = await store.spill(tmp_path, "c2", "short", max_bytes=60)
    assert (same, none) == ("short", None)


@pytest.mark.asyncio
async def test_spill_degrades_when_artifact_write_fails(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    content, ref = await SpillStore().spill(
        tmp_path / "blocker" / "nested",
        "c1",
        "HEAD-" + "x" * 50 + "-TAIL",
        max_bytes=20,
    )

    assert ref is None
    assert content.startswith("HEAD-xxxxxxx")
    assert content.endswith("xxx-TAIL")
    assert "spill write failed" in content
    assert "bytes omitted" in content


@pytest.mark.asyncio
async def test_spill_gc_drops_expired_then_oldest_over_quota(tmp_path: Path) -> None:
    policy = SpillPolicy(max_total_bytes=25, max_age_seconds=100)
    store = SpillStore(policy)
    directory = tmp_path / ARTIFACTS_DIR / "default"
    directory.mkdir(parents=True)
    now = time.time()
    ages = {
        "a-000000000001.txt": 500,
        "b-000000000002.txt": 50,
        "c-000000000003.txt": 10,
        "d-000000000004.txt": 5,
    }
    for name, age in ages.items():
        path = directory / name
        path.write_text("0123456789", encoding="utf-8")
        stamp = now - age
        os.utime(path, (stamp, stamp))
    ordinary = directory / "a.txt"
    ordinary.write_text("keep me", encoding="utf-8")
    os.utime(ordinary, (now - 500, now - 500))

    stats = await store.gc(tmp_path)

    assert (stats.removed_files, stats.reclaimed_bytes, stats.remaining_bytes) == (
        2,
        20,
        20,
    )
    assert sorted(p.name for p in directory.iterdir()) == [
        "a.txt",
        "c-000000000003.txt",
        "d-000000000004.txt",
    ]
    idle = await store.gc(tmp_path)
    assert (idle.removed_files, idle.remaining_bytes) == (0, 20)
    assert (await SpillStore().gc(tmp_path / "missing")).removed_files == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("link_name", [".sake", "artifacts"])
async def test_spill_refuses_symlinked_artifact_root(
    tmp_path: Path, link_name: str
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if link_name == ".sake":
        (workspace / ".sake").symlink_to(outside)
    else:
        (workspace / ".sake").mkdir()
        (workspace / ".sake" / "artifacts").symlink_to(outside)
    victim = outside / "victim.txt"
    victim.write_text("old", encoding="utf-8")
    expired = time.time() - 1000
    os.utime(victim, (expired, expired))

    store = SpillStore(SpillPolicy(max_age_seconds=10, max_total_bytes=10))
    content, ref = await store.spill(workspace, "c1", "HEAD-" + "x" * 500, max_bytes=20)

    assert ref is None
    assert content.startswith("HEAD-")
    assert sorted(p.name for p in outside.iterdir()) == ["victim.txt"]

    stats = await store.gc(workspace)
    assert (stats.removed_files, stats.reclaimed_bytes) == (0, 0)
    assert victim.read_text(encoding="utf-8") == "old"
    assert sorted(p.name for p in outside.iterdir()) == ["victim.txt"]


@pytest.mark.asyncio
async def test_spill_refuses_symlinked_session_dir(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    artifacts = workspace / ARTIFACTS_DIR
    artifacts.mkdir(parents=True)
    (artifacts / "default").symlink_to(outside)

    store = SpillStore(SpillPolicy(max_total_bytes=10_000_000))
    content, ref = await store.spill(
        workspace,
        "c1",
        "HEAD-" + "x" * 500,
        session_id="default",
        max_bytes=20,
    )

    assert ref is None
    assert content.startswith("HEAD-")
    assert list(outside.iterdir()) == []


@pytest.mark.asyncio
async def test_spill_gc_refuses_symlinked_artifacts_and_keeps_notes(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    notes = workspace / "notes"
    notes.mkdir()
    note = notes / "note.txt"
    note.write_text("keep", encoding="utf-8")
    old = time.time() - 8 * 86400
    os.utime(note, (old, old))
    (workspace / ".sake").mkdir()
    (workspace / ".sake" / "artifacts").symlink_to(notes)

    store = SpillStore(SpillPolicy(max_age_seconds=7 * 86400))
    stats = await store.gc(workspace)

    assert stats.removed_files == 0
    assert note.read_text(encoding="utf-8") == "keep"


@pytest.mark.asyncio
async def test_executor_spill_degrades_when_artifacts_escapes_workspace(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / ".sake").symlink_to(outside)
    executor = ToolExecutor(
        RuntimeConfig(workspace=workspace),
        echo_registry(ok_echo, max_output_bytes=20),
        InMemoryTape(),
    )

    (result,) = await run(executor, [call("echo", "c1", value="x" * 100)])

    assert result.content.startswith("x" * 12)
    assert result.content.endswith("x" * 8)
    assert "spill write failed" in result.content
    assert "80 bytes omitted" in result.content
    assert "artifact_path" not in result.metadata
    assert sorted(p.name for p in outside.iterdir()) == []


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
    artifact_path = Path(metadata["artifact_path"])
    assert artifact_path.parent == tmp_path / ARTIFACTS_DIR / "default"
    assert re.fullmatch(r"c1-[0-9a-f]{12}\.txt", artifact_path.name)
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


@pytest.mark.asyncio
async def test_runtime_session_set_config_refreshes_derived_pipeline_state(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime import RuntimeSession

    target = tmp_path / "note.txt"
    target.write_text("v1\n", encoding="utf-8")
    active = 0
    peak = 0

    class PathArgs(BaseModel):
        path: str

    class ValueArgs(BaseModel):
        value: str

    async def read_handler(args: PathArgs) -> ToolOutput:
        return ToolOutput(content=Path(args.path).read_text(encoding="utf-8"))

    async def write_handler(args: PathArgs) -> ToolOutput:
        Path(args.path).write_text("v2\n", encoding="utf-8")
        return ToolOutput(content="written")

    async def slow_read(args: ValueArgs) -> ToolOutput:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return ToolOutput(content=args.value)

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="read",
                description="read file",
                input_model=PathArgs,
                handler=read_handler,
                side_effect=ToolSideEffect.READ,
                permission=ToolPermission.READ_WORKSPACE,
                paths=lambda a: (a.path,),
            ),
            ToolDefinition(
                name="edit",
                description="edit file",
                input_model=PathArgs,
                handler=write_handler,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
                paths=lambda a: (a.path,),
            ),
            ToolDefinition(
                name="slow",
                description="slow read",
                input_model=ValueArgs,
                handler=slow_read,
                side_effect=ToolSideEffect.READ,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ]
    )
    session = RuntimeSession(
        RuntimeConfig(
            workspace=tmp_path,
            max_tool_concurrency=4,
            max_tool_output_bytes=500,
            repeat_reminder_thresholds=(5,),
            enable_fs_observation_guard=True,
        ),
        registry,
    )
    session.executor.pipeline.spill.can_persist = lambda: False

    first_read = (
        await session.execute_tool_calls(
            [
                ChatCompletionMessageToolCall(
                    id="r1",
                    type="function",
                    function=Function(
                        name="read", arguments=json.dumps({"path": str(target)})
                    ),
                )
            ]
        )
    ).results[0]
    assert first_read.status == "ok"

    first_slow = (
        await session.execute_tool_calls([call("slow", "s1", value="A" * 100)])
    ).results[0]
    assert first_slow.status == "ok"
    assert first_slow.content == "A" * 100
    assert "repeat_reminder" not in first_slow.metadata

    session.set_config(
        session.config.model_copy(
            update={
                "max_tool_concurrency": 1,
                "max_tool_output_bytes": 40,
                "repeat_reminder_thresholds": (2,),
            }
        )
    )

    peak = 0
    second_batch = await session.execute_tool_calls(
        [
            call("slow", "s2", value="A" * 100),
            call("slow", "s3", value="B" * 100),
        ]
    )
    assert peak == 1
    s2 = second_batch.results[0]
    assert s2.metadata["repeat_count"] == 2
    assert s2.metadata["repeat_reminder"] is True
    assert "not saved: read-only session" in s2.content
    assert not (tmp_path / ARTIFACTS_DIR).exists()

    edit_res = (
        await session.execute_tool_calls(
            [
                ChatCompletionMessageToolCall(
                    id="e1",
                    type="function",
                    function=Function(
                        name="edit", arguments=json.dumps({"path": str(target)})
                    ),
                )
            ]
        )
    ).results[0]
    assert edit_res.status == "ok"


@pytest.mark.asyncio
async def test_executor_spill_isolates_by_file_tape_session_id(
    tmp_path: Path,
) -> None:
    from sake.session.store import FileTapeStore

    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=str(tmp_path))
    sid = record.meta.id
    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        echo_registry(ok_echo, max_output_bytes=16),
        record.tape,
    )

    (result,) = await run(executor, [call("echo", "c1", value="0123456789" * 4)])

    artifact_path = Path(result.metadata["artifact_path"])
    assert artifact_path.parent == tmp_path / ARTIFACTS_DIR / sid
    assert not (tmp_path / ARTIFACTS_DIR / "default").exists()
    assert result.metadata["spill_ref"]["session_id"] == sid
    assert artifact_path.read_text(encoding="utf-8") == "0123456789" * 4


@pytest.mark.asyncio
async def test_nested_spill_store_inherits_session_id_during_tool_call(
    tmp_path: Path,
) -> None:
    from sake.session.store import FileTapeStore

    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=str(tmp_path))
    sid = record.meta.id
    nested_ref_holder: list[Any] = []

    async def inner_spill(args: Any) -> ToolOutput:
        _content, ref = await SpillStore().spill(
            tmp_path, "inner-1", args.value, max_bytes=12
        )
        nested_ref_holder.append(ref)
        return ToolOutput(content="ok")

    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        echo_registry(inner_spill),
        record.tape,
    )

    (result,) = await run(executor, [call("echo", "c-outer", value="z" * 64)])

    assert result.status == "ok"
    ref = nested_ref_holder[0]
    assert ref is not None
    assert ref.session_id == sid
    assert Path(ref.artifact_path).parent == tmp_path / ARTIFACTS_DIR / sid


@pytest.mark.asyncio
async def test_context_interceptor_reopens_session_scoped_spill_artifact(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime.events import AfterToolCall
    from sake.capability.context_mode.interceptor import ContextInterceptor
    from sake.capability.context_mode.store import ContextStore
    from sake.session.store import FileTapeStore

    tape_store = FileTapeStore(tmp_path / "sessions")
    record = tape_store.create(cwd=str(tmp_path))
    sid = record.meta.id
    payload = (
        "# Log\n" + ("alpha\n" * 600) + "UNIQUE_MIDDLE_NEEDLE\n" + ("omega\n" * 600)
    )
    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        echo_registry(ok_echo, max_output_bytes=512),
        record.tape,
    )

    (result,) = await run(executor, [call("echo", "c-ctx", value=payload)])

    artifact_path = Path(result.metadata["artifact_path"])
    assert artifact_path.parent == tmp_path / ARTIFACTS_DIR / sid
    assert "UNIQUE_MIDDLE_NEEDLE" not in result.content

    ctx_store = ContextStore(tmp_path)
    await ctx_store.init()
    try:
        interceptor = ContextInterceptor(
            ctx_store, workspace=tmp_path, get_session_id=lambda: sid
        )
        reduced = await interceptor.handle(AfterToolCall("c-ctx", "echo", result))
        assert reduced is not None
        hits = (await ctx_store.search(["UNIQUE_MIDDLE_NEEDLE"], session_id=sid))[
            "UNIQUE_MIDDLE_NEEDLE"
        ]
        assert hits
    finally:
        await ctx_store.aclose()
