"""End-to-end ``run_code`` receipts, envelope, concurrency and run-scoped grants."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from sake.agent.harness.ask import Question
from sake.agent.runtime import ApprovalRequest, RuntimeConfig, RuntimeSession
from sake.agent.runtime.compaction.extract import extract_files
from sake.agent.runtime.tape import TapeEntryKind
from sake.agent.tools.types import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolResult,
    ToolSideEffect,
)
from sake.app.permission_mode import PermissionMode
from sake.app.policy import approval_event_handler, approval_policy
from sake.capability.codemode.controller import CodeModeController
from sake.capability.tools.local import LocalOperations
from sake.capability.tools.registry import create_core_registry
from sake.provider.types import ChatCompletionMessageToolCall, Function

Handler = Callable[["ProbeInput"], Awaitable[str]]


class ProbeInput(BaseModel):
    server: str = ""
    tool: str = ""
    label: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)


@pytest.fixture(autouse=True)
def _sake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake-home"))
    monkeypatch.delenv("SAKE_CODEMODE", raising=False)
    monkeypatch.delenv("SAKE_CODEMODE_UNSANDBOXED", raising=False)


@dataclass
class Rig:
    session: RuntimeSession
    answers: list[str] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)

    async def run(self, code: str, call_id: str = "c1", **extra: Any) -> ToolResult:
        call = ChatCompletionMessageToolCall(
            id=call_id,
            type="function",
            function=Function(
                name="run_code", arguments=json.dumps({"code": code, **extra})
            ),
        )
        return (await self.session.executor.execute([call])).results[0]

    def add(
        self,
        name: str,
        handler: Handler,
        side_effect: ToolSideEffect = ToolSideEffect.WRITE,
    ) -> None:
        async def run(data: BaseModel) -> ToolOutput:
            assert isinstance(data, ProbeInput)
            return ToolOutput(content=await handler(data))

        self.session.tools.register(
            ToolDefinition(
                name=name,
                description=name,
                input_model=ProbeInput,
                handler=run,
                side_effect=side_effect,
                permission=ToolPermission.NETWORK,
            )
        )

    def limit_run_code(self, seconds: float) -> None:
        definition = self.session.tools.get("run_code")
        self.session.tools.remove("run_code")
        self.session.tools.register(
            definition.model_copy(update={"timeout_seconds": seconds})
        )

    def traces(self) -> list[dict[str, Any]]:
        return [
            entry.payload["data"]
            for entry in self.session.tape.entries
            if entry.payload.get("type") == "trace.ptc_dispatch"
        ]

    def taped_result(self) -> dict[str, Any]:
        return [
            entry.payload
            for entry in self.session.tape.entries
            if entry.kind == TapeEntryKind.TOOL_RESULT
        ][-1]


@asynccontextmanager
async def _rig(tmp_path: Path, *, ask: bool = False) -> AsyncIterator[Rig]:
    policy = approval_policy(
        set(),
        is_run_code_sandboxed=lambda: True,
        mode_fn=lambda: PermissionMode.ASK if ask else PermissionMode.AUTO,
        trusted=True,
    )
    session = RuntimeSession(
        RuntimeConfig(workspace=tmp_path, max_tool_concurrency=4),
        create_core_registry(tmp_path, operations=LocalOperations(tmp_path)),
        policy=policy,
    )
    rig = Rig(session)

    async def answer(question: Question) -> str:
        rig.questions.append(question)
        await asyncio.sleep(0)
        return rig.answers.pop(0)

    session.bus.subscribe(
        approval_event_handler(answer, set()), event_type=ApprovalRequest
    )
    owner = type("Owner", (), {"trusted": True})()
    controller = CodeModeController(desired_mode="off", allow_unsandboxed=lambda: True)
    controller.bind(lambda: session, tmp_path, get_owner=lambda: owner)
    await controller.set_mode("on")
    try:
        yield rig
    finally:
        await controller.aclose()


def _message(result: ToolResult) -> str:
    return json.loads(result.content)["message"]


def _states(metadata: dict[str, Any]) -> list[tuple[str, str | None, str]]:
    return [
        (effect["tool"], effect["target"], effect["state"])
        for effect in metadata["codemode_effects"]
    ]


async def _hang(_data: ProbeInput) -> str:
    await asyncio.sleep(60)
    return "late"


async def _ok(data: ProbeInput) -> str:
    return f"ok {data.label}"


async def test_failure_reports_line_tails_and_completed_writes(tmp_path: Path) -> None:
    code = (
        "await tools.write(path='a.txt', content='SECRET-BODY')\n"
        "print('progress 1')\n"
        "text('partial finding')\n"
        "raise ValueError('boom')"
    )
    async with _rig(tmp_path) as rig:
        result = await rig.run(code)
        taped, traces = rig.taped_result(), rig.traces()

    assert result.status == "error"
    message = _message(result)
    assert "boom" in message
    assert "At <run_code> line 4: raise ValueError('boom')" in message
    assert "progress 1" in message
    assert "partial finding" in message
    assert "write a.txt: completed" in message
    assert "do not repeat completed calls" in message
    assert "ptc_worker" not in message
    assert _states(taped["metadata"]) == [("write", "a.txt", "completed")]
    assert "SECRET-BODY" not in json.dumps([result.metadata, traces]) + message
    assert traces[0] | {"latency_ms": 0} == {
        "parent_call_id": "c1",
        "tool_name": "write",
        "status": "ok",
        "latency_ms": 0,
        "seq": 0,
        "tool": "write",
        "side_effect": "write",
        "target": "a.txt",
        "state": "completed",
    }


async def test_syntax_error_names_the_user_line(tmp_path: Path) -> None:
    async with _rig(tmp_path) as rig:
        result = await rig.run("x = 1\ny = = 2")
    assert result.status == "error"
    assert "At <run_code> line 2: y = = 2" in _message(result)


async def test_reads_leave_no_receipt_and_bash_target_is_redacted(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    secret = "sk-" + "a1B2c3D4" * 6
    async with _rig(tmp_path) as rig:
        result = await rig.run(
            "await tools.read(path='a.txt')\n"
            f"await tools.bash(cmd='echo {secret} ' + 'z' * 500)"
        )
    (effect,) = result.metadata["codemode_effects"]
    assert (effect["tool"], effect["state"]) == ("bash", "completed")
    assert secret not in json.dumps(result.metadata)
    assert effect["target"].startswith("echo ")
    assert len(effect["target"]) <= 200


async def test_denied_call_is_recorded_as_denied(tmp_path: Path) -> None:
    async with _rig(tmp_path, ask=True) as rig:
        rig.answers = ["deny"]
        result = await rig.run("await tools.write(path='a.txt', content='x')")
    assert _states(result.metadata) == [("write", "a.txt", "denied")]
    assert not (tmp_path / "a.txt").exists()


async def test_worker_timeout_keeps_output_and_receipts(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "await tools.write(path='a.txt', content='x')\n"
        "print('before sleep')\n"
        "await asyncio.sleep(60)"
    )
    async with _rig(tmp_path) as rig:
        result = await rig.run(code, timeout_seconds=1)
    assert result.status == "timeout"
    message = _message(result)
    assert "PTC_TIMEOUT: over 1s" in message
    assert "before sleep" in message
    assert "line 4: await asyncio.sleep(60)" in message
    assert _states(result.metadata) == [("write", "a.txt", "completed")]


async def test_wall_clock_timeout_marks_inflight_write_unknown(tmp_path: Path) -> None:
    async with _rig(tmp_path) as rig:
        rig.add("slow", _hang)
        rig.limit_run_code(3)
        result = await rig.run(
            "await tools.write(path='a.txt', content='x')\nawait tools.slow()",
            timeout_seconds=1,
        )
        traces = rig.traces()
    assert result.status == "timeout"
    assert "over the run_code wall-clock limit" in _message(result)
    assert "slow: unknown" in _message(result)
    assert _states(result.metadata) == [
        ("write", "a.txt", "completed"),
        ("slow", None, "unknown"),
    ]
    assert [trace["state"] for trace in traces] == ["completed", "unknown"]


async def test_outer_cancel_tapes_receipts(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def hang(data: ProbeInput) -> str:
        started.set()
        return await _hang(data)

    async with _rig(tmp_path) as rig:
        rig.add("slow", hang)
        task = asyncio.create_task(
            rig.run("await tools.write(path='a.txt', content='x')\nawait tools.slow()")
        )
        await asyncio.wait_for(started.wait(), 20)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        taped = rig.taped_result()
    assert _states(taped["metadata"]) == [
        ("write", "a.txt", "completed"),
        ("slow", None, "unknown"),
    ]
    assert "write a.txt: completed" in taped["content"]
    assert "slow: unknown" in taped["content"]


async def test_dispatch_limit_is_catchable_and_keeps_state(tmp_path: Path) -> None:
    code = (
        "done = 0\n"
        "try:\n"
        "    for _ in range(60):\n"
        "        await tools.probe()\n"
        "        done += 1\n"
        "except Exception as exc:\n"
        "    return {'done': done, 'error': str(exc)}"
    )
    async with _rig(tmp_path) as rig:
        rig.add("probe", _ok)
        result = await rig.run(code)
        uncaught = await rig.run(
            "for _ in range(60):\n    await tools.probe()", call_id="c2"
        )
    assert result.status == "ok"
    value = json.loads(result.content)["return"]
    assert value["done"] == 50
    assert "at most 50 calls per run_code" in value["error"]
    assert len(result.metadata["codemode_effects"]) == 50
    assert uncaught.status == "error"
    assert "PTC_DISPATCH_LIMIT" in _message(uncaught)


async def test_positional_arguments_get_a_readable_error(tmp_path: Path) -> None:
    async with _rig(tmp_path) as rig:
        result = await rig.run("return await tools.read('x')")
    assert result.status == "error"
    assert "keyword arguments only" in _message(result)
    assert "line 1: return await tools.read('x')" in _message(result)


async def test_envelope_is_compact_and_channels_locate_stdout(tmp_path: Path) -> None:
    async with _rig(tmp_path) as rig:
        bare = await rig.run("return {'a': 1}")
        full = await rig.run(
            "print('héllo \"q\"')\ntext({'k': [1]})\nreturn 'r'", call_id="c2"
        )
        spilled = await rig.run("print('x' * 40000)\nreturn 'r'", call_id="c3")

    assert bare.content == '{"return": {"a": 1}}'
    assert bare.metadata["codemode_channels"]["stdout_bytes"] == 0
    assert "raw_stdout_offset" not in bare.metadata["codemode_channels"]

    envelope = json.loads(full.content)
    assert envelope["texts"] == [{"k": [1]}]
    assert "\n  " not in full.content
    channels = full.metadata["codemode_channels"]
    start, length = channels["raw_stdout_offset"], channels["raw_stdout_length"]
    assert json.loads(full.content[start : start + length]) == envelope["stdout"]
    assert channels["has_return"] and channels["has_texts"]
    digest = hashlib.sha256(full.content.encode()).hexdigest()
    assert digest == channels["envelope_sha256"]

    channels = spilled.metadata["codemode_channels"]
    assert spilled.metadata["spill_ref"] is not None
    digest = hashlib.sha256(spilled.content.encode()).hexdigest()
    assert digest != channels["envelope_sha256"]


async def test_network_calls_overlap_and_writes_stay_barriers(tmp_path: Path) -> None:
    log: list[str] = []
    both = asyncio.Barrier(2)

    async def fetch(data: ProbeInput) -> str:
        log.append(f"start {data.label}")
        await asyncio.wait_for(both.wait(), 10)
        log.append(f"end {data.label}")
        return data.label

    async def store(_data: ProbeInput) -> str:
        log.append("write start")
        await asyncio.sleep(0.05)
        log.append("write end")
        return "stored"

    async with _rig(tmp_path) as rig:
        rig.add("fetch", fetch, ToolSideEffect.NETWORK)
        rig.add("stash", store)
        result = await rig.run(
            "import asyncio\n"
            "await asyncio.gather(tools.fetch(label='a'), tools.fetch(label='b'),"
            " tools.stash(), tools.fetch(label='c'), tools.fetch(label='d'))"
        )
    assert result.status == "ok"
    assert set(log[:2]) == {"start a", "start b"}
    assert log[4:6] == ["write start", "write end"]
    assert set(log[6:8]) == {"start c", "start d"}
    assert len(result.metadata["codemode_effects"]) == 5


async def test_nested_error_does_not_cancel_siblings(tmp_path: Path) -> None:
    async def fetch(data: ProbeInput) -> str:
        if data.label == "bad":
            raise RuntimeError("remote failed")
        await asyncio.sleep(0.1)
        return "fine"

    async with _rig(tmp_path) as rig:
        rig.add("fetch", fetch, ToolSideEffect.NETWORK)
        result = await rig.run(
            "import asyncio\n"
            "bad, good = await asyncio.gather("
            "tools.fetch(label='bad'), tools.fetch(label='good'))\n"
            "return [bad['status'], good['content']]"
        )
    assert json.loads(result.content)["return"] == ["error", "fine"]
    states = {effect["state"] for effect in result.metadata["codemode_effects"]}
    assert states == {"completed", "unknown"}


_MCP = "tools.mcp__call(server='{}', tool='{}', arguments={{'n': {}}})"


def _mcp(server: str, tool: str, number: int = 0) -> str:
    return _MCP.format(server, tool, number)


async def test_run_grant_covers_one_mcp_tool_for_one_run(tmp_path: Path) -> None:
    async with _rig(tmp_path, ask=True) as rig:
        rig.add("mcp__call", _ok, ToolSideEffect.NETWORK)
        rig.answers = ["allow_run", "once", "deny"]
        first = await rig.run(
            f"import asyncio\nawait asyncio.gather({_mcp('gh', 'list', 1)},"
            f" {_mcp('gh', 'list', 2)})\n"
            f"await {_mcp('gh', 'list', 3)}\nawait {_mcp('gh', 'drop')}"
        )
        assert _states(first.metadata) == [
            ("mcp__call", "gh.list", "completed"),
            ("mcp__call", "gh.list", "completed"),
            ("mcp__call", "gh.list", "completed"),
            ("mcp__call", "gh.drop", "completed"),
        ]
        assert len(rig.questions) == 2
        second = await rig.run(f"await {_mcp('gh', 'list')}", call_id="c2")

    assert len(rig.questions) == 3
    assert _states(second.metadata) == [("mcp__call", "gh.list", "denied")]
    question = rig.questions[0]
    assert [o.value for o in question.options] == ["once", "allow_run", "deny"]
    assert "in this run_code only" in question.options[1].label
    assert "in this run_code only" in question.prompt


async def test_once_does_not_grant_and_other_tools_get_no_run_option(
    tmp_path: Path,
) -> None:
    async with _rig(tmp_path, ask=True) as rig:
        rig.add("mcp__call", _ok, ToolSideEffect.NETWORK)
        rig.answers = ["once", "once", "once"]
        await rig.run(
            f"await {_mcp('gh', 'list')}\nawait {_mcp('gh', 'list')}\n"
            "await tools.write(path='a.txt', content='x')"
        )
    assert len(rig.questions) == 3
    assert "allow_run" not in [o.value for o in rig.questions[2].options]


async def test_compaction_lists_files_written_inside_run_code(tmp_path: Path) -> None:
    async with _rig(tmp_path) as rig:
        await rig.run("await tools.write(path='nested.py', content='x')")
        _, created, _ = extract_files(rig.session.tape.entries)
    assert created == ["nested.py"]
