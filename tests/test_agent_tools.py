import asyncio
import os
import shlex
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from sake.agent.runtime.executor import ToolExecutor
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.types import RuntimeConfig, ToolExecutionStatus
from sake.agent.tools import (
    ToolExecutionError,
    ToolOutput,
    ToolTimeoutError,
)
from sake.agent.tools.types import ToolContext
from sake.capability.tools import (
    BashInput,
    EditInput,
    ReadInput,
    WriteInput,
    bash_tool,
    create_coding_tools,
    create_core_registry,
    edit_tool,
    read_tool,
    write_tool,
)
from sake.capability.tools.bash import BashDetach
from sake.provider.types import ChatCompletionMessageToolCall, Function


def test_core_tool_specs_include_schema_for_each_tool() -> None:
    registry = create_core_registry()

    specs = registry.model_specs()

    assert [spec["function"]["name"] for spec in specs] == [
        "read",
        "write",
        "edit",
        "bash",
    ]
    for spec in specs:
        assert spec["type"] == "function"
        assert spec["function"]["description"]
        assert spec["function"]["parameters"]["type"] == "object"


@pytest.mark.asyncio
async def test_core_tools_root_relative_paths_at_workspace(tmp_path) -> None:
    registry = create_core_registry(tmp_path)

    # relative write lands inside the workspace, not the process cwd
    await registry.get("write").handler(WriteInput(path="sub/f.txt", content="hi"))
    assert (tmp_path / "sub" / "f.txt").read_text() == "hi"

    # bash defaults its cwd to the workspace (relative path resolves there)
    out = await registry.get("bash").handler(BashInput(cmd="cat sub/f.txt"))
    assert "hi" in out.content

    # relative read resolves against the workspace too
    read = await registry.get("read").handler(ReadInput(path="sub/f.txt"))
    assert "hi" in read.content


def test_registry_rejects_duplicate_tool_names() -> None:
    registry = create_core_registry()
    read_definition = registry.get("read")

    with pytest.raises(ValueError, match="already registered"):
        registry.register(read_definition)


def test_allowed_view_filters_registered_tools() -> None:
    registry = create_core_registry()

    allowed = registry.allowed({"read", "bash"})

    assert allowed.names() == ["read", "bash"]
    assert [spec["function"]["name"] for spec in allowed.model_specs()] == [
        "read",
        "bash",
    ]


class FakeOperations:
    def __init__(self) -> None:
        self.calls: list[tuple[str, BaseModel]] = []

    async def read(self, input_data: BaseModel) -> ToolOutput:
        self.calls.append(("read", input_data))
        data = ReadInput.model_validate(input_data.model_dump())
        return ToolOutput(content=f"fake read {data.path}")

    async def write(self, input_data: BaseModel) -> ToolOutput:
        self.calls.append(("write", input_data))
        data = WriteInput.model_validate(input_data.model_dump())
        return ToolOutput(content=f"fake write {data.path}")

    async def edit(self, input_data: BaseModel) -> ToolOutput:
        self.calls.append(("edit", input_data))
        data = EditInput.model_validate(input_data.model_dump())
        return ToolOutput(content=f"fake edit {data.path}")

    async def bash(self, input_data: BaseModel, context=None) -> ToolOutput:
        self.calls.append(("bash", input_data))
        data = BashInput.model_validate(input_data.model_dump())
        if context is not None:
            await context.on_update("fake stdout", {"stream": "stdout"})
        return ToolOutput(content=f"fake bash {data.cmd}")


@pytest.mark.asyncio
async def test_core_tools_can_use_fake_operations_without_filesystem(tmp_path) -> None:
    operations = FakeOperations()
    registry = create_coding_tools(tmp_path, operations=operations)

    read = await registry.get("read").handler(ReadInput(path="missing.txt"))
    write = await registry.get("write").handler(
        WriteInput(path="new.txt", content="content")
    )
    edit = await registry.get("edit").handler(
        EditInput(path="old.txt", old="a", new="b")
    )
    bash = await registry.get("bash").handler(BashInput(cmd="echo hi"))

    assert read.content == "fake read missing.txt"
    assert write.content == "fake write new.txt"
    assert edit.content == "fake edit old.txt"
    assert bash.content == "fake bash echo hi"
    assert [name for name, _ in operations.calls] == ["read", "write", "edit", "bash"]
    assert not (tmp_path / "new.txt").exists()


def test_tool_presets_expose_expected_core_surfaces() -> None:
    assert create_coding_tools().names() == ["read", "write", "edit", "bash"]
    # Read-only subset is expressible directly via create_coding_tools — the
    # dedicated create_read_only_tools / create_all_tools aliases had no
    # production callers and were removed.


@pytest.mark.asyncio
async def test_read_returns_line_range_and_respects_output_cap(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("one\ntwo\nthree\n", encoding="utf-8")

    ranged = await read_tool(ReadInput(path=str(path), start_line=2, end_line=3))
    capped = await read_tool(ReadInput(path=str(path), max_bytes=5))

    assert ranged.content == "two\nthree\n"
    assert capped.content == "one\nt"
    assert len(capped.content.encode("utf-8")) <= 5
    assert capped.metadata["next_start_line"] == 2
    assert capped.metadata["truncated"] is True


@pytest.mark.asyncio
async def test_write_creates_new_files_and_refuses_existing_files(tmp_path) -> None:
    path = tmp_path / "nested" / "new.txt"

    result = await write_tool(WriteInput(path=str(path), content="created"))

    assert path.read_text(encoding="utf-8") == "created"
    assert result.metadata["path"] == str(path)
    with pytest.raises(ToolExecutionError, match="overwrite"):
        await write_tool(WriteInput(path=str(path), content="again"))


@pytest.mark.asyncio
async def test_edit_replaces_exact_text_once(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("alpha\nbeta\n", encoding="utf-8")

    result = await edit_tool(
        EditInput(path=str(path), old="beta", new="gamma"),
    )

    assert path.read_text(encoding="utf-8") == "alpha\ngamma\n"
    assert result.metadata["operation"] == "replace"


@pytest.mark.asyncio
async def test_edit_fails_when_replacement_has_zero_matches(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("alpha\n", encoding="utf-8")

    with pytest.raises(ToolExecutionError, match="not found"):
        await edit_tool(EditInput(path=str(path), old="missing", new="x"))


@pytest.mark.asyncio
async def test_edit_fails_when_replacement_is_ambiguous(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("same\nsame\n", encoding="utf-8")

    with pytest.raises(ToolExecutionError, match="ambiguous"):
        await edit_tool(EditInput(path=str(path), old="same", new="x"))


@pytest.mark.asyncio
async def test_edit_applies_unified_patch_hunk(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    patch = """@@ -1,3 +1,3 @@
 alpha
-beta
+delta
 gamma
"""

    await edit_tool(EditInput(path=str(path), patch=patch))

    assert path.read_text(encoding="utf-8") == "alpha\ndelta\ngamma\n"


@pytest.mark.asyncio
async def test_bash_captures_output_exit_code_and_duration() -> None:
    result = await bash_tool(
        BashInput(cmd="printf stdout && printf stderr >&2", max_output_bytes=100),
    )

    assert "stdout" in result.content
    assert "stderr" in result.content
    assert result.metadata["exit_code"] == 0
    assert result.metadata["duration_seconds"] >= 0
    assert result.metadata["stdout"] == "stdout"
    assert result.metadata["stderr"] == "stderr"


@pytest.mark.asyncio
async def test_bash_returns_full_content_for_executor_to_bound() -> None:
    # bash no longer pre-caps the model-visible content; the executor is the
    # single bounding authority (it caps + stashes the overflow). Only the
    # durable stdout/stderr metadata snapshots stay capped here.
    result = await bash_tool(
        BashInput(cmd="printf 'a%.0s' $(seq 1 5000)", max_output_bytes=100),
    )

    assert len(result.content) == 5000
    assert "truncated" not in result.metadata
    assert len(result.metadata["stdout"]) == 100


@pytest.mark.asyncio
async def test_bash_enforces_timeout() -> None:
    with pytest.raises(ToolTimeoutError, match="timed out"):
        await bash_tool(BashInput(cmd="sleep 1", timeout_seconds=0.01))


async def _wait_for_pid_file(path: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return int(text)
        await asyncio.sleep(0.01)
    raise AssertionError(f"{path} was never written")


def _assert_process_gone(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.01)
    raise AssertionError(f"process {pid} survived the bash tool")


def _command_with_background_child(pid_file: Path) -> str:
    quoted = shlex.quote(str(pid_file))
    return f"sleep 30 & echo $! > {quoted}; sleep 30"


@pytest.mark.asyncio
async def test_bash_timeout_kills_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "background.pid"

    with pytest.raises(ToolTimeoutError, match="timed out"):
        await asyncio.wait_for(
            bash_tool(
                BashInput(
                    cmd=_command_with_background_child(pid_file),
                    timeout_seconds=1,
                ),
            ),
            timeout=5,
        )

    pid = await _wait_for_pid_file(pid_file)
    _assert_process_gone(pid)


@pytest.mark.asyncio
async def test_bash_cancellation_kills_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "cancelled.pid"
    task = asyncio.create_task(
        bash_tool(
            BashInput(cmd=_command_with_background_child(pid_file), timeout_seconds=30),
        ),
    )

    pid = await _wait_for_pid_file(pid_file)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    _assert_process_gone(pid)


@pytest.mark.asyncio
async def test_bash_update_error_kills_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "error.pid"

    async def on_update(text: str, _meta: dict) -> None:
        if "TRIGGER" in text:
            raise RuntimeError("callback boom")

    ctx = ToolContext(
        tool_call_id="c1", on_update=on_update, cancel_event=asyncio.Event()
    )
    cmd = f"sleep 30 & echo $! > {shlex.quote(str(pid_file))}; echo TRIGGER; sleep 30"

    with pytest.raises(RuntimeError, match="callback boom"):
        await asyncio.wait_for(
            bash_tool(BashInput(cmd=cmd, timeout_seconds=30), ctx), timeout=5
        )

    pid = await _wait_for_pid_file(pid_file)
    _assert_process_gone(pid)


@pytest.mark.asyncio
async def test_bash_successful_adopt_leaves_process_running(tmp_path: Path) -> None:
    ready = asyncio.Event()
    adopted: list[asyncio.subprocess.Process] = []

    async def on_update(text: str, _meta: dict) -> None:
        if "READY" in text:
            ready.set()

    async def adopt(process, _cmd, _initial):
        adopted.append(process)
        return SimpleNamespace(job_id="job-1", pid=process.pid, spill_path=None)

    ctx = ToolContext(
        tool_call_id="c1", on_update=on_update, cancel_event=asyncio.Event()
    )
    detach = BashDetach(event=ready, adopt=adopt)

    output = await asyncio.wait_for(
        bash_tool(
            BashInput(cmd="echo READY; sleep 30", timeout_seconds=30),
            ctx,
            detach=detach,
        ),
        timeout=5,
    )

    assert output.metadata["background"] is True
    [process] = adopted
    try:
        os.kill(process.pid, 0)
    finally:
        os.killpg(process.pid, signal.SIGKILL)
        await process.wait()


def test_bash_input_accepts_command_alias_for_cmd() -> None:
    data = BashInput.model_validate({"command": "echo hi"})

    assert data.cmd == "echo hi"
    assert data.model_dump()["cmd"] == "echo hi"
    assert data.model_dump(mode="json")["cmd"] == "echo hi"
    assert "command" not in data.model_dump()


def test_bash_input_prefers_cmd_when_both_keys_are_present() -> None:
    data = BashInput.model_validate({"cmd": "echo cmd", "command": "echo command"})

    assert data.cmd == "echo cmd"


def test_bash_input_keeps_cmd_as_the_only_required_schema_property() -> None:
    schema = BashInput.model_json_schema()

    assert schema["required"] == ["cmd"]
    assert {"cmd", "cwd", "timeout_seconds", "max_output_bytes"} <= set(
        schema["properties"]
    )
    assert "command" not in schema["properties"]

    copied = BashInput(cmd="echo hi").model_copy(update={"cwd": "/tmp"})
    assert copied.model_dump()["cmd"] == "echo hi"


def test_bash_model_spec_advertises_cmd_only() -> None:
    bash_spec = next(
        spec
        for spec in create_core_registry().model_specs()
        if spec["function"]["name"] == "bash"
    )

    parameters = bash_spec["function"]["parameters"]
    assert parameters["required"] == ["cmd"]
    assert "command" not in parameters["properties"]


@pytest.mark.asyncio
async def test_bash_tool_call_using_command_key_executes_through_executor(
    tmp_path,
) -> None:
    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        create_core_registry(tmp_path),
        InMemoryTape(),
    )
    tool_call = ChatCompletionMessageToolCall(
        id="call-1",
        type="function",
        function=Function(name="bash", arguments='{"command": "echo hi"}'),
    )

    batch = await executor.execute([tool_call])

    assert batch.results[0].status == ToolExecutionStatus.OK
    assert batch.results[0].content == "hi\n"


def test_tool_input_model_requires_one_edit_operation() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        EditInput(path="file.txt")


@pytest.mark.asyncio
async def test_core_tool_handlers_accept_base_model_instances(tmp_path) -> None:
    class GenericInput(BaseModel):
        path: str
        start_line: int | None = None
        end_line: int | None = None
        max_bytes: int = 20_000
        mode: str = "text"

    path = tmp_path / "sample.txt"
    path.write_text("hello", encoding="utf-8")

    result = await read_tool(GenericInput(path=str(path)))

    assert result.content == "hello"
