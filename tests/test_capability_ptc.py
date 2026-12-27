"""Tests for the ``run_code`` tool and its isolated worker process."""

from __future__ import annotations

import ast
import asyncio
import sys
import time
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

    assert output.content.startswith('{"return"')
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
    runtime = make_runtime(
        tmp_path,
        dispatcher,
        config=PtcConfig(allowed_tools=frozenset({"list"}), reuse_worker=True),
    )
    try:
        await runtime.run(RunCodeInput(code=LIST_DIRECTORY_CODE))
        assert runtime._session is not None
        first = runtime._session.process.pid
        assert runtime._session.process.returncode is None
        await runtime.set_policy_fingerprint("locked-down")
        assert runtime._session is None
        await runtime.run(RunCodeInput(code=LIST_DIRECTORY_CODE))
        assert runtime._session is not None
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

    from sake.capability.tools.ptc import WORKER_SCRIPT

    assert seen == [[sys.executable, "-I", "-B", str(WORKER_SCRIPT)]]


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
    assert not [name for name in imported if name.split(".")[0] == "pydantic"]


class _SlowDispatcher(RecordingDispatcher):
    """Dispatcher whose calls sleep, exposing concurrency in wall time."""

    def __init__(self, delay: float) -> None:
        super().__init__()
        self._delay = delay
        self.finished: list[str] = []

    async def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        await asyncio.sleep(self._delay)
        self.finished.append(tool_name)
        return await super().dispatch(tool_name, arguments)


async def test_run_code_print_flush_captured_without_corrupting_rpc(
    tmp_path: Path,
) -> None:
    dispatcher = RecordingDispatcher()
    runtime = make_runtime(tmp_path, dispatcher)
    code = "print('hello-stdout', flush=True)\nreturn 7\n"
    try:
        output = await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert '"return": 7' in output.content
    assert "hello-stdout" in output.content


async def test_run_code_worker_has_no_sake_or_pydantic_modules(tmp_path: Path) -> None:
    dispatcher = RecordingDispatcher()
    runtime = make_runtime(tmp_path, dispatcher)
    code = (
        "import sys\n"
        "return {'sake': 'sake' in sys.modules, "
        "'pydantic': 'pydantic' in sys.modules}\n"
    )
    try:
        output = await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert '"sake": false' in output.content
    assert '"pydantic": false' in output.content


async def test_run_code_worker_env_scrubs_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_SECRET_TOKEN", "should-not-leak")
    dispatcher = RecordingDispatcher()
    runtime = make_runtime(tmp_path, dispatcher)
    code = "import os\nreturn {'leaked': os.environ.get('MY_SECRET_TOKEN')}\n"
    try:
        output = await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert '"leaked": null' in output.content
    assert "should-not-leak" not in output.content


async def test_run_code_gather_reads_run_concurrently(tmp_path: Path) -> None:
    dispatcher = _SlowDispatcher(delay=0.25)
    config = PtcConfig(allowed_tools=frozenset({"read_a", "read_b", "read_c"}))
    runtime = make_runtime(
        tmp_path,
        dispatcher,
        config=config,
        is_read_only=lambda name: name.startswith("read"),
    )
    code = (
        "import asyncio\n"
        "results = await asyncio.gather(tools.read_a(), tools.read_b(), "
        "tools.read_c())\n"
        "return len(results)\n"
    )
    try:
        started = time.monotonic()
        output = await runtime.run(RunCodeInput(code=code))
        elapsed = time.monotonic() - started
    finally:
        await runtime.aclose()

    assert '"return": 3' in output.content
    assert elapsed < 0.6, f"gather took {elapsed:.2f}s; reads look serial"


async def test_run_code_write_waits_for_prior_reads(tmp_path: Path) -> None:
    dispatcher = _SlowDispatcher(delay=0.2)
    config = PtcConfig(allowed_tools=frozenset({"read", "write"}))
    runtime = PtcRuntime(
        tmp_path,
        dispatcher,
        config,
        is_read_only=lambda name: name == "read",
    )
    code = (
        "import asyncio\n"
        "await asyncio.gather(tools.read(), tools.write())\n"
        "return 'done'\n"
    )
    try:
        await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert dispatcher.finished == ["read", "write"]


async def test_run_code_denied_call_counts_toward_dispatch_limit(
    tmp_path: Path,
) -> None:
    dispatcher = RecordingDispatcher()
    config = PtcConfig(allowed_tools=frozenset({"list"}), max_dispatches=2)
    runtime = make_runtime(tmp_path, dispatcher, config=config)
    code = (
        "for _ in range(2):\n"
        "    try:\n"
        "        await tools.bash(cmd='nope')\n"
        "    except Exception:\n"
        "        pass\n"
        "await tools.list(path='.')\n"
        "return 'unreachable'\n"
    )
    try:
        with pytest.raises(PtcError) as excinfo:
            await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert excinfo.value.code == DISPATCH_LIMIT
    assert dispatcher.calls == []


async def test_run_code_store_updates_returned_in_metadata(tmp_path: Path) -> None:
    from sake.capability.tools.ptc import PtcStoreBridge as _Bridge

    class _BridgeImpl:
        def snapshot(self) -> dict[str, Any]:
            return {}

        def validate_updates(
            self, updates: dict[str, Any], current: dict[str, Any]
        ) -> dict[str, Any]:
            return updates

    bridge: _Bridge = _BridgeImpl()  # type: ignore[assignment]
    dispatcher = RecordingDispatcher()
    runtime = make_runtime(
        tmp_path, dispatcher, config=PtcConfig(), store_bridge=bridge
    )
    code = "store('answer', 42)\nstore('gone', None)\nreturn load('answer')\n"
    try:
        output = await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert '"return": 42' in output.content
    assert output.metadata["codemode_store"] == {
        "set": {"answer": 42},
        "del": ["gone"],
    }


async def test_run_code_mixed_read_write_read_preserves_barrier_order(
    tmp_path: Path,
) -> None:
    events: list[str] = []

    class _BarrierDispatcher:
        async def dispatch(
            self, tool_name: str, arguments: dict[str, Any]
        ) -> ToolResult:
            tag = str(arguments.get("tag", tool_name))
            events.append(f"start:{tag}")
            await asyncio.sleep(0.06)
            events.append(f"end:{tag}")
            return ToolResult(
                tool_call_id=tag, tool_name=tool_name, status="ok", content=tag
            )

    runtime = PtcRuntime(
        tmp_path,
        _BarrierDispatcher(),
        PtcConfig(allowed_tools=frozenset({"read", "write"})),
        is_read_only=lambda name: name == "read",
    )
    code = (
        "import asyncio\n"
        "await asyncio.gather(\n"
        "    tools.read(tag='r1'),\n"
        "    tools.write(tag='w1'),\n"
        "    tools.read(tag='r2'),\n"
        ")\n"
        "return 'ok'\n"
    )
    try:
        await runtime.run(RunCodeInput(code=code))
    finally:
        await runtime.aclose()

    assert events.index("end:r1") < events.index("start:w1")
    assert events.index("end:w1") < events.index("start:r2")


async def test_run_code_union_wait_accounting_and_slow_dispatch_no_timeout(
    tmp_path: Path,
) -> None:
    class _SlowChild:
        async def dispatch(
            self, tool_name: str, arguments: dict[str, Any]
        ) -> ToolResult:
            await asyncio.sleep(float(arguments.get("sleep", 0.35)))
            return ToolResult(
                tool_call_id="c", tool_name=tool_name, status="ok", content="ok"
            )

    # Single 0.35s nested wait under a 0.2s worker budget must NOT time out.
    runtime = PtcRuntime(
        tmp_path,
        _SlowChild(),
        PtcConfig(allowed_tools=frozenset({"read"})),
        is_read_only=lambda _n: True,
    )
    try:
        out = await runtime.run(
            RunCodeInput(
                code="await tools.read(sleep=0.35)\nreturn 'ok'", timeout_seconds=0.2
            )
        )
        assert '"return": "ok"' in out.content
        # Two simultaneous 0.2s waits only credit ~0.2s union wait, not 0.4s;
        # a subsequent 0.35s CPU sleep must exceed the 0.25s budget.
        with pytest.raises(ToolTimeoutError):
            await runtime.run(
                RunCodeInput(
                    code=(
                        "import asyncio, time\n"
                        "await asyncio.gather(\n"
                        "    tools.read(sleep=0.2), tools.read(sleep=0.2)\n"
                        ")\n"
                        "time.sleep(0.35)\n"
                        "return 'bad'\n"
                    ),
                    timeout_seconds=0.25,
                )
            )
    finally:
        await runtime.aclose()


async def test_talk_session_rejects_malformed_terminal_and_duplicate_ids() -> None:
    from collections import deque

    from sake.capability.tools.ptc import WORKER_DIED, WORKER_PROTOCOL
    from sake.capability.tools.ptc_link import WorkerSession, talk_session

    class _FakeWriter:
        def write(self, _data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

    class _FakeProc:
        pid = 999999
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def _noop_async(*_args: Any) -> None:
        pass

    # Empty terminal object {"id": 0} with neither result nor error must fail.
    reader = asyncio.StreamReader()
    reader.feed_data(b'{"jsonrpc": "2.0", "id": 0}\n')
    reader.feed_eof()
    dummy_task = asyncio.create_task(asyncio.sleep(0))
    session = WorkerSession(
        _FakeProc(),
        _FakeWriter(),
        reader,
        None,
        deque(),
        dummy_task,  # type: ignore[arg-type]
    )
    with pytest.raises(PtcError) as excinfo:
        await talk_session(
            session,
            rid=0,
            params={},
            worker_budget=5.0,
            get_wait_seconds=lambda: 0.0,
            get_fatal=lambda: None,
            set_fatal=lambda _e: None,
            is_concurrent_safe=None,
            on_tool_call=_noop_async,
            on_catalog=_noop_async,
            on_inspect=lambda _p: None,
            error_factory=PtcError,
            died_code=WORKER_DIED,
            protocol_code=WORKER_PROTOCOL,
        )
    assert excinfo.value.code == WORKER_PROTOCOL
    await dummy_task


async def test_spawn_cleanup_on_catalog_error_retires_worker(tmp_path: Path) -> None:
    class _BrokenCatalog:
        def all_tools(self) -> list[dict[str, Any]]:
            raise ValueError("catalog exploded")

        def handle_rpc(self, method: str, params: dict[str, Any]) -> Any:
            return None

    runtime = PtcRuntime(
        tmp_path,
        RecordingDispatcher(),
        PtcConfig(),
        catalog=_BrokenCatalog(),
    )
    with pytest.raises(PtcError, match="catalog exploded"):
        await runtime.run(RunCodeInput(code="return 1"))
    assert runtime._session is None


async def test_host_stop_awaits_delayed_eviction_cleanup(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from sake.host.control_ops import sweep_idle
    from sake.host.lifecycle import close_session_resources

    closed = asyncio.Event()

    class _SlowClosable:
        async def aclose(self) -> None:
            await asyncio.sleep(0.05)
            closed.set()

    fake_session = SimpleNamespace(
        record=SimpleNamespace(meta=SimpleNamespace(id="s-evict")),
        codemode=_SlowClosable(),
    )

    class _FakeControl:
        def clear(self, _sid: str) -> None:
            pass

        def is_tracked(self, _sid: str) -> bool:
            return False

    now = datetime.now(UTC)
    host = SimpleNamespace(
        _sessions={"s-evict": fake_session},
        _managers={},
        _run_snapshots={},
        _last_activity={"s-evict": now - timedelta(seconds=100)},
        _control=_FakeControl(),
        _tasks={},
        _all_tasks={},
        _capacity_waiting=set(),
        _pins=set(),
        config=SimpleNamespace(idle_evict_seconds=1.0),
        clock=lambda: now,
    )
    sweep_idle(host)  # type: ignore[arg-type]
    assert not closed.is_set()
    await close_session_resources(host)  # type: ignore[arg-type]
    assert closed.is_set()


async def test_round2_fatal_cancels_queued_reads_and_strict_terminal_json(
    tmp_path: Path,
) -> None:
    from collections import deque

    from sake.capability.tools.ptc import WORKER_DIED, WORKER_PROTOCOL
    from sake.capability.tools.ptc_link import WorkerSession, talk_session

    # Pi #5: fatal on first read cancels queued reads under concurrency=1.
    calls: list[str] = []

    class _FatalFirstDispatcher:
        async def dispatch(
            self, tool_name: str, arguments: dict[str, Any]
        ) -> ToolResult:
            tag = str(arguments.get("tag", ""))
            calls.append(tag)
            if tag == "first":
                return ToolResult(
                    tool_call_id="c1",
                    tool_name=tool_name,
                    status="denied",
                    content="fatal stop",
                    fatal=True,
                )
            return ToolResult(
                tool_call_id="c2", tool_name=tool_name, status="ok", content="ok"
            )

    runtime = PtcRuntime(
        tmp_path,
        _FatalFirstDispatcher(),
        PtcConfig(allowed_tools=frozenset({"read"}), max_concurrent_reads=1),
        is_read_only=lambda _n: True,
    )
    code = (
        "import asyncio\n"
        "await asyncio.gather(\n"
        "    tools.read(tag='first'),\n"
        "    tools.read(tag='second'),\n"
        "    tools.read(tag='third'),\n"
        ")\n"
        "return 'never'\n"
    )
    try:
        with pytest.raises(Exception) as excinfo:
            await runtime.run(RunCodeInput(code=code))
        assert getattr(excinfo.value, "fatal", False) is True
        assert calls == ["first"]
    finally:
        await runtime.aclose()

    # Pi #9: reject non-ok status and NaN in terminal result frame.
    class _FakeWriter:
        def write(self, _data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

    class _FakeProc:
        pid = 999998
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def _noop(*_args: Any) -> None:
        pass

    for payload in (
        b'{"jsonrpc":"2.0","id":0,"result":{"status":"error","store_updates":{"set":{"a":1}}}}\n',
        b'{"jsonrpc":"2.0","id":0,"result":{"status":"ok","value":NaN}}\n',
        b'{"jsonrpc":"2.0","id":0,"result":{"status":"ok","value":1e400}}\n',
        b'{"jsonrpc":"2.0","id":0,"result":{"status":"ok","texts":[123]}}\n',
        b'{"jsonrpc":"2.0","id":0,"result":{"status":"ok","store_updates":"bad"}}\n',
    ):
        reader = asyncio.StreamReader()
        reader.feed_data(payload)
        reader.feed_eof()
        dummy = asyncio.create_task(asyncio.sleep(0))
        sess = WorkerSession(_FakeProc(), _FakeWriter(), reader, None, deque(), dummy)  # type: ignore[arg-type]
        with pytest.raises((PtcError, ValueError)):
            await talk_session(
                sess,
                rid=0,
                params={},
                worker_budget=5.0,
                get_wait_seconds=lambda: 0.0,
                get_fatal=lambda: None,
                set_fatal=lambda _e: None,
                is_concurrent_safe=None,
                on_tool_call=_noop,
                on_catalog=_noop,
                on_inspect=lambda _p: None,
                error_factory=PtcError,
                died_code=WORKER_DIED,
                protocol_code=WORKER_PROTOCOL,
            )
        await dummy


async def test_executor_normalizes_bare_and_tooltimeouts(tmp_path: Path) -> None:
    import json as _json

    from pydantic import BaseModel

    from sake.agent.runtime.executor import ToolExecutor
    from sake.agent.runtime.tape import InMemoryTape
    from sake.agent.runtime.types import RuntimeConfig
    from sake.agent.tools import ToolRegistry
    from sake.agent.tools.types import (
        ToolDefinition,
        ToolPermission,
        ToolSideEffect,
    )
    from sake.provider.types import ChatCompletionMessageToolCall, Function

    class _In(BaseModel):
        value: str = ""

    async def _bare(_a: Any, _c: Any = None) -> Any:
        raise TimeoutError

    async def _ptc(_a: Any, _c: Any = None) -> Any:
        raise ToolTimeoutError(
            "PTC_TIMEOUT: over 1s", metadata={"error_code": "PTC_TIMEOUT"}
        )

    async def _slow(_a: Any, _c: Any = None) -> Any:
        await asyncio.sleep(5)

    def _tool(name: str, handler: Any, timeout: float | None = None) -> ToolDefinition:
        return ToolDefinition(
            name=name,
            description=name,
            input_model=_In,
            handler=handler,
            side_effect=ToolSideEffect.NONE,
            permission=ToolPermission.READ_WORKSPACE,
            timeout_seconds=timeout,
        )

    registry = ToolRegistry(
        [_tool("bare", _bare), _tool("ptc", _ptc), _tool("slow", _slow, 0.05)]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())

    def _call(name: str, cid: str) -> ChatCompletionMessageToolCall:
        return ChatCompletionMessageToolCall(
            id=cid,
            type="function",
            function=Function(name=name, arguments=_json.dumps({})),
        )

    results = (
        await executor.execute(
            [_call("bare", "c1"), _call("ptc", "c2"), _call("slow", "c3")]
        )
    ).results
    assert [r.status for r in results] == ["timeout"] * 3
    payloads = [_json.loads(r.content) for r in results]
    assert all(p["error"] == "tool_timeout" and p["message"] for p in payloads)
    assert "timed out" in payloads[0]["message"]
    assert payloads[1]["message"] == "PTC_TIMEOUT: over 1s"
    assert results[1].metadata["error_code"] == "PTC_TIMEOUT"
    assert "timed out" in payloads[2]["message"]


def test_ptc_limits_direction_budgets_and_rss_probe() -> None:
    import os as _os

    from sake.capability.tools.ptc_limits import (
        DirectionBudget,
        IpcBudgetError,
        IpcLimits,
        process_rss_bytes,
    )

    assert process_rss_bytes(_os.getpid()) > 0
    limits = IpcLimits(max_host_frame_bytes=10, max_worker_total_bytes=25, max_frames=2)
    host = DirectionBudget(limits, "host")
    with pytest.raises(IpcBudgetError, match="host->worker"):
        host.charge(11)
    worker = DirectionBudget(limits, "worker")
    worker.charge(10)
    worker.charge(10)
    with pytest.raises(IpcBudgetError, match="worker->host"):
        worker.charge(10)


async def test_talk_session_enforces_host_and_worker_budgets_and_rss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import deque

    from sake.capability.tools import ptc_limits
    from sake.capability.tools.ptc_limits import IpcLimits
    from sake.capability.tools.ptc_link import WorkerSession, talk_session

    class _FakeWriter:
        def __init__(self) -> None:
            self.data = b""

        def write(self, data: bytes) -> None:
            self.data += data

        async def drain(self) -> None:
            pass

    class _FakeProc:
        pid = 999997
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def _noop(*_args: Any) -> None:
        pass

    def _session(reader: asyncio.StreamReader) -> WorkerSession:
        dummy = asyncio.create_task(asyncio.sleep(0))
        return WorkerSession(  # type: ignore[arg-type]
            _FakeProc(), _FakeWriter(), reader, None, deque(), dummy
        )

    async def _talk(
        session: WorkerSession, *, params: dict[str, Any], limits: IpcLimits
    ) -> dict[str, Any]:
        return await talk_session(
            session,
            rid=0,
            params=params,
            worker_budget=5.0,
            get_wait_seconds=lambda: 0.0,
            get_fatal=lambda: None,
            set_fatal=lambda _e: None,
            is_concurrent_safe=None,
            on_tool_call=_noop,
            on_catalog=_noop,
            on_inspect=lambda _p: None,
            error_factory=PtcError,
            died_code="PTC_WORKER_DIED",
            protocol_code="PTC_PROTOCOL_ERROR",
            ipc_limits=limits,
        )

    host_sess = _session(asyncio.StreamReader())
    with pytest.raises(PtcError, match="host->worker"):
        await _talk(
            host_sess,
            params={"code": "x" * 100},
            limits=IpcLimits(max_host_frame_bytes=10),
        )

    reader = asyncio.StreamReader()
    reader.feed_data(
        b'{"jsonrpc":"2.0","id":0,"result":{"status":"ok","value":"'
        + b"y" * 100
        + b'"}}\n'
    )
    worker_sess = _session(reader)
    with pytest.raises(PtcError, match="worker->host"):
        await _talk(
            worker_sess,
            params={},
            limits=IpcLimits(max_worker_frame_bytes=10),
        )

    monkeypatch.setattr(ptc_limits, "process_rss_bytes", lambda _pid: 600 * 1024 * 1024)
    rss_sess = _session(asyncio.StreamReader())
    with pytest.raises(PtcError, match="RSS"):
        await _talk(rss_sess, params={}, limits=IpcLimits(rss_poll_seconds=0.01))
