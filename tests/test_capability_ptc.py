"""Tests for the ``run_code`` tool and its isolated worker process."""

from __future__ import annotations

import ast
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from sake.agent.tools.types import (
    ToolContext,
    ToolResult,
    ToolSideEffect,
    ToolTimeoutError,
)
from sake.capability.tools.ptc import (
    DISPATCH_ERROR,
    DISPATCH_LIMIT,
    RESULT_UNSERIALIZABLE,
    TOOL_NAME,
    TOOL_NOT_ALLOWED,
    PtcConfig,
    PtcError,
    PtcRuntime,
    RunCodeInput,
    make_ptc_tool,
)

WORKER_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "sake"
    / "capability"
    / "tools"
    / "ptc_worker.py"
)

LIST_DIRECTORY_CODE = """
import json
result = await tools.list(path=".")
names = json.loads(result["content"])["names"]
inspect(sorted(names), "names")
return {"count": len(names)}
"""

BATCH_READ_CODE = """
hits = {}
for index in range(20):
    result = await tools.read(path=f"doc{index}.txt")
    text = result["content"]
    if "needle" in text:
        hits[f"doc{index}.txt"] = text.count("needle")
inspect(hits, "hits")
return {"scanned": 20, "hits": sum(hits.values())}
"""


class RecordingDispatcher:
    """Stands in for ``ToolExecutor`` and records every dispatched call."""

    def __init__(self, table: dict[str, str] | None = None) -> None:
        self._table = table or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.metadata: dict[str, Any] = {}
        self.failure: Exception | None = None

    async def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        self.calls.append((tool_name, dict(arguments)))
        if self.failure is not None:
            raise self.failure
        return ToolResult(
            tool_call_id=f"call-{len(self.calls)}",
            tool_name=tool_name,
            status="ok",
            content=self._table.get(tool_name, ""),
            metadata=dict(self.metadata),
        )


class FileReadDispatcher(RecordingDispatcher):
    """Serves ``read`` from the workspace so batch reads hit real files."""

    def __init__(self, workspace: Path) -> None:
        super().__init__()
        self._workspace = workspace

    async def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        result = await super().dispatch(tool_name, arguments)
        path = self._workspace / arguments["path"]
        return result.model_copy(update={"content": path.read_text(encoding="utf-8")})


class RecordingTape:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def append_event(self, event_type: str, data: dict[str, Any]) -> None:
        self.events.append((event_type, data))


def make_runtime(
    workspace: Path,
    dispatcher: RecordingDispatcher,
    *,
    config: PtcConfig | None = None,
    **kwargs: Any,
) -> PtcRuntime:
    config = config or PtcConfig(allowed_tools=frozenset({"read", "list"}))
    return PtcRuntime(workspace, dispatcher, config, **kwargs)


def tool_context(call_id: str) -> ToolContext:
    async def on_update(_chunk: str, _metadata: dict[str, Any] | None) -> None:
        return None

    return ToolContext(
        tool_call_id=call_id, on_update=on_update, cancel_event=asyncio.Event()
    )


async def test_run_code_dispatches_allowed_tool_and_returns_json(
    tmp_path: Path,
) -> None:
    dispatcher = RecordingDispatcher({"list": '{"names": ["a.py", "b.py"]}'})
    runtime = make_runtime(tmp_path, dispatcher)
    try:
        output = await runtime.run(RunCodeInput(code=LIST_DIRECTORY_CODE))
    finally:
        await runtime.aclose()

    assert output.content.startswith('{\n  "return"')
    assert '"count": 2' in output.content
    assert dispatcher.calls == [("list", {"path": "."})]
    assert output.metadata["dispatch_count"] == 1
    assert output.metadata["inspect_count"] == 1
    assert output.metadata["spill_ref"] is None


async def test_run_code_batch_reads_keep_context_below_raw_volume(
    tmp_path: Path,
) -> None:
    dispatcher = FileReadDispatcher(tmp_path)
    raw = 0
    for index in range(20):
        body = "".join(f"filler line {line} of file {index}\n" for line in range(80))
        if index % 10 == 0:
            body += "needle\n"
        path = tmp_path / f"doc{index}.txt"
        path.write_text(body, encoding="utf-8")
        raw += path.stat().st_size

    config = PtcConfig(allowed_tools=frozenset({"read"}))
    runtime = make_runtime(tmp_path, dispatcher, config=config)
    try:
        output = await runtime.run(RunCodeInput(code=BATCH_READ_CODE))
    finally:
        await runtime.aclose()

    assert raw > 20_000
    assert output.metadata["dispatch_count"] == 20
    assert output.metadata["inspect_count"] == 1
    assert len(output.content.encode()) < raw // 10
    assert '"hits": 2' in output.content


async def test_run_code_records_dispatch_tape_event_per_nested_call(
    tmp_path: Path,
) -> None:
    dispatcher = RecordingDispatcher({"list": '{"names": []}'})
    tape = RecordingTape()
    runtime = make_runtime(tmp_path, dispatcher, tape=tape)
    code = """
await tools.list(path="a")
await tools.list(path="b")
return "done"
"""
    try:
        await runtime.run(RunCodeInput(code=code), tool_context("parent-1"))
    finally:
        await runtime.aclose()

    assert [event for event, _ in tape.events] == ["trace.ptc_dispatch"] * 2
    first = tape.events[0][1]
    assert first["parent_call_id"] == "parent-1"
    assert first["tool_name"] == "list"
    assert first["status"] == "ok"
    assert first["latency_ms"] >= 0.0


def test_ptc_config_rejects_recursive_run_code_allowlist() -> None:
    with pytest.raises(ValidationError, match="must not dispatch itself"):
        PtcConfig(allowed_tools=frozenset({"read", TOOL_NAME}))


async def test_run_code_rejects_tool_outside_allowlist(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher({"bash": "nope"})
    runtime = make_runtime(tmp_path, dispatcher)
    code = 'await tools.bash(cmd="rm -rf /")\nreturn 1\n'
    try:
        with pytest.raises(PtcError) as excinfo:
            await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert excinfo.value.code == TOOL_NOT_ALLOWED
    assert dispatcher.calls == []


async def test_run_code_trips_dispatch_limit(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher({"list": "{}"})
    config = PtcConfig(allowed_tools=frozenset({"list"}), max_dispatches=2)
    runtime = make_runtime(tmp_path, dispatcher, config=config)
    code = """
for _ in range(3):
    await tools.list(path=".")
return "done"
"""
    try:
        with pytest.raises(PtcError) as excinfo:
            await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert excinfo.value.code == DISPATCH_LIMIT
    assert len(dispatcher.calls) == 2


async def test_run_code_flags_unserializable_return_value(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher()
    runtime = make_runtime(tmp_path, dispatcher)
    try:
        with pytest.raises(PtcError) as excinfo:
            await runtime.run(RunCodeInput(code="return object()\n"))
    finally:
        await runtime.aclose()

    assert excinfo.value.code == RESULT_UNSERIALIZABLE


async def test_run_code_flags_unserializable_tool_result(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher({"list": "{}"})
    dispatcher.metadata = {"handle": object()}
    runtime = make_runtime(tmp_path, dispatcher)
    try:
        with pytest.raises(PtcError) as excinfo:
            await runtime.run(RunCodeInput(code='await tools.list(path=".")\n'))
    finally:
        await runtime.aclose()

    assert excinfo.value.code == RESULT_UNSERIALIZABLE


async def test_run_code_reports_dispatch_failure_code(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher({"list": "{}"})
    dispatcher.failure = RuntimeError("executor offline")
    runtime = make_runtime(tmp_path, dispatcher)
    try:
        with pytest.raises(PtcError) as excinfo:
            await runtime.run(RunCodeInput(code='await tools.list(path=".")\n'))
    finally:
        await runtime.aclose()

    assert excinfo.value.code == DISPATCH_ERROR
    assert "executor offline" in str(excinfo.value)


async def test_run_code_reports_user_code_error_and_traceback(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher()
    runtime = make_runtime(tmp_path, dispatcher)
    try:
        with pytest.raises(PtcError) as excinfo:
            await runtime.run(RunCodeInput(code="raise ValueError('boom')\n"))
    finally:
        await runtime.aclose()

    assert excinfo.value.code == "PTC_CODE_ERROR"
    assert "boom" in str(excinfo.value)
    assert "ValueError" in excinfo.value.metadata["traceback"]


async def test_run_code_timeout_kills_worker_and_respawns(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher({"list": '{"names": ["x.py"]}'})
    runtime = make_runtime(tmp_path, dispatcher)
    code = "import asyncio\nawait asyncio.sleep(30)\nreturn 1\n"
    try:
        with pytest.raises(ToolTimeoutError) as excinfo:
            await runtime.run(RunCodeInput(code=code, timeout_seconds=0.3))
        assert excinfo.value.metadata["error_code"] == "PTC_TIMEOUT"
        assert runtime._session is None
        output = await runtime.run(RunCodeInput(code=LIST_DIRECTORY_CODE))
    finally:
        await runtime.aclose()

    assert '"count": 1' in output.content


async def test_run_code_spills_oversized_output_to_store(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher()
    config = PtcConfig(max_inspect_bytes=64)
    runtime = make_runtime(tmp_path, dispatcher, config=config)
    code = "inspect(list(range(200)), 'numbers')\nreturn {'ok': True}\n"
    try:
        output = await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    ref = output.metadata["spill_ref"]
    assert ref is not None
    assert output.metadata["full_bytes"] > ref["preview_bytes"]
    assert "output truncated" in output.content
    artifact = Path(ref["artifact_path"])
    assert artifact.is_file()
    assert "numbers" in artifact.read_text(encoding="utf-8")


async def test_run_code_restarts_worker_on_policy_fingerprint_change(
    tmp_path: Path,
) -> None:
    dispatcher = RecordingDispatcher({"list": '{"names": []}'})
    runtime = make_runtime(tmp_path, dispatcher)
    try:
        await runtime.run(RunCodeInput(code=LIST_DIRECTORY_CODE))
        first = runtime._session.process.pid
        assert runtime._session.process.returncode is None
        await runtime.set_policy_fingerprint("locked-down")
        assert runtime._session is None
        await runtime.run(RunCodeInput(code=LIST_DIRECTORY_CODE))
        second = runtime._session.process.pid
    finally:
        await runtime.aclose()

    assert first != second


async def test_run_code_wraps_worker_argv_via_command_wrapper(
    tmp_path: Path,
) -> None:
    seen: list[list[str]] = []

    class Wrapper:
        def wrap_command(self, argv: Sequence[str]) -> list[str]:
            seen.append(list(argv))
            return list(argv)

    dispatcher = RecordingDispatcher({"list": '{"names": []}'})
    runtime = make_runtime(tmp_path, dispatcher, command_wrapper=Wrapper())
    try:
        await runtime.run(RunCodeInput(code=LIST_DIRECTORY_CODE))
    finally:
        await runtime.aclose()

    assert seen == [[sys.executable, "-I", "-m", "sake.capability.tools.ptc_worker"]]


async def test_make_ptc_tool_exposes_run_code_definition(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher({"list": '{"names": []}'})
    tool = make_ptc_tool(
        tmp_path, dispatcher, config=PtcConfig(allowed_tools=frozenset({"list"}))
    )

    assert tool.name == "run_code"
    assert tool.side_effect is ToolSideEffect.WRITE
    assert tool.input_model is RunCodeInput
    output = await tool.handler(RunCodeInput(code=LIST_DIRECTORY_CODE))
    assert '"count": 0' in output.content


def test_worker_module_imports_only_stdlib() -> None:
    tree = ast.parse(WORKER_SOURCE.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)

    assert imported
    assert not [name for name in imported if name.split(".")[0] == "sake"]
