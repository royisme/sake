"""Regression tests for Step 0 Track B runtime, spill, prompt, and path contracts."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from sake.agent.loop.loop_gate import update_failure_streaks
from sake.agent.runtime import RuntimeSession, executor_errors, executor_support
from sake.agent.runtime.executor import ToolExecutor
from sake.agent.runtime.executor_support import (
    GUARD_GRACE_SECONDS,
    base_timeout_for,
    timeout_for,
)
from sake.agent.runtime.spill import ARTIFACTS_DIR, SpillStore
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.types import RuntimeConfig, ToolExecutionStatus
from sake.agent.tools import (
    ToolContext,
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolSideEffect,
    ToolTimeoutError,
)
from sake.capability.prompts import SYSTEM_PROMPT
from sake.capability.tools import create_core_registry
from sake.capability.tools.registry import core_tool_definitions
from sake.capability.tools.schemas import BashInput
from sake.provider.types import ChatCompletionMessageToolCall, Function


def _call(
    call_id: str, name: str, arguments: dict[str, Any]
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(arguments)),
    )


class _PlainInput(BaseModel):
    value: str = ""


class _CappedInput(BaseModel):
    value: str
    max_output_bytes: int = Field(default=1_000, gt=0)
    timeout_seconds: float = Field(default=5.0, gt=0)


def _dummy_def(
    *,
    name: str = "demo",
    input_model: type[BaseModel] = _PlainInput,
    handler: Any = None,
    timeout_seconds: float | None = None,
    timeout_resolver: Any = None,
    max_output_bytes: int | None = None,
) -> ToolDefinition:
    async def _noop(_args: BaseModel) -> ToolOutput:
        return ToolOutput(content="")

    return ToolDefinition(
        name=name,
        description="Demo tool.",
        input_model=input_model,
        handler=handler or _noop,
        side_effect=ToolSideEffect.NONE,
        permission=ToolPermission.READ_WORKSPACE,
        timeout_seconds=timeout_seconds,
        timeout_resolver=timeout_resolver,
        max_output_bytes=max_output_bytes,
    )


def test_timeout_for_adds_grace_only_when_arguments_carry_positive_timeout() -> None:
    plain_def = _dummy_def(timeout_seconds=0.05)
    assert timeout_for(plain_def, _PlainInput(), 60.0) == 0.05
    assert timeout_for(_dummy_def(), _PlainInput(), 60.0) == 60.0

    bash_def = _dummy_def(name="bash", input_model=BashInput, timeout_seconds=30.0)
    assert (
        timeout_for(bash_def, BashInput(cmd="echo hi"), 60.0)
        == 30.0 + GUARD_GRACE_SECONDS
    )
    assert (
        timeout_for(bash_def, BashInput(cmd="echo hi", timeout_seconds=45.0), 60.0)
        == 45.0 + GUARD_GRACE_SECONDS
    )
    assert (
        timeout_for(bash_def, BashInput(cmd="echo hi", timeout_seconds=2.0), 60.0)
        == 30.0 + GUARD_GRACE_SECONDS
    )

    class _BoolTimeout:
        timeout_seconds = True

    assert timeout_for(plain_def, _BoolTimeout(), 60.0) == 0.05


def test_timeout_resolver_budget_is_authoritative_and_adds_grace() -> None:
    resolved_def = _dummy_def(
        name="mcp__call",
        input_model=BashInput,
        timeout_seconds=30.0,
        timeout_resolver=lambda _args: 7.0,
    )
    # The resolved budget wins over the static definition budget, and the
    # guard adds grace because the resolver marks a self-timed tool.
    assert base_timeout_for(resolved_def, BashInput(cmd="echo hi"), 60.0) == 7.0
    assert (
        timeout_for(resolved_def, BashInput(cmd="echo hi"), 60.0)
        == 7.0 + GUARD_GRACE_SECONDS
    )
    # A timeout_seconds argument cannot raise the resolved ceiling.
    assert (
        base_timeout_for(
            resolved_def, BashInput(cmd="echo hi", timeout_seconds=45.0), 60.0
        )
        == 7.0
    )

    unresolved_def = _dummy_def(
        name="mcp__call",
        input_model=BashInput,
        timeout_seconds=30.0,
        timeout_resolver=lambda _args: None,
    )
    assert base_timeout_for(unresolved_def, BashInput(cmd="echo hi"), 60.0) == 30.0
    assert (
        timeout_for(unresolved_def, BashInput(cmd="echo hi"), 60.0)
        == 30.0 + GUARD_GRACE_SECONDS
    )


@pytest.mark.asyncio
async def test_outer_guard_grace_lets_inner_soft_timeout_report_partial_output(
    tmp_path: Path,
) -> None:
    async def soft_timeout_bash(input_data: BaseModel) -> ToolOutput:
        data = BashInput.model_validate(input_data)
        await asyncio.sleep(data.timeout_seconds + 0.15)
        raise ToolTimeoutError(
            f"command timed out after {data.timeout_seconds:g}s",
            metadata={"cmd": data.cmd, "exit_code": 124},
            partial_output="line 1\nline 2\n",
        )

    registry = ToolRegistry(
        [
            _dummy_def(
                name="bash",
                input_model=BashInput,
                handler=soft_timeout_bash,
                timeout_seconds=0.05,
                max_output_bytes=20_000,
            )
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())

    batch = await executor.execute(
        [_call("b1", "bash", {"cmd": "sleep 5", "timeout_seconds": 0.05})]
    )
    result = batch.results[0]

    assert result.status == ToolExecutionStatus.TIMEOUT.value
    assert "exit_code" not in result.metadata
    assert result.content == (
        "line 1\nline 2\n[command timed out after 0.05s; process group killed]"
    )

    streaks: dict[str, int] = {}
    assert update_failure_streaks([result], streaks, 2) is None
    assert streaks["bash:timeout"] == 1
    tripped = update_failure_streaks([result], streaks, 2)
    assert tripped is not None and tripped[1] == 2


@pytest.mark.asyncio
async def test_timeout_partial_output_is_redacted_and_spilled_respecting_can_persist(
    tmp_path: Path,
) -> None:
    secret = "sk-AbCdEfGh1234567890"
    noisy = f"HEAD token={secret} " + ("z" * 400) + " TAIL"

    async def leaky_timeout(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 1s",
            metadata={"exit_code": 124},
            partial_output=noisy,
        )

    registry = ToolRegistry(
        [
            _dummy_def(
                name="bash",
                input_model=BashInput,
                handler=leaky_timeout,
                timeout_seconds=30.0,
                max_output_bytes=500,
            )
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())

    writable = (
        await executor.execute(
            [
                _call(
                    "t1",
                    "bash",
                    {"cmd": "run", "timeout_seconds": 1.0, "max_output_bytes": 60},
                )
            ]
        )
    ).results[0]
    assert writable.status == ToolExecutionStatus.TIMEOUT.value
    assert "exit_code" not in writable.metadata
    assert secret not in writable.content
    assert "[REDACTED]" in writable.content
    assert writable.content.endswith(
        "[command timed out after 1s; process group killed]"
    )
    artifact = Path(writable.metadata["artifact_path"])
    assert artifact.is_file()
    artifact_text = artifact.read_text(encoding="utf-8")
    assert secret not in artifact_text
    assert "[REDACTED]" in artifact_text
    assert writable.metadata["max_bytes"] == 60

    ro_ws = tmp_path / "ro"
    ro_ws.mkdir()
    ro_executor = ToolExecutor(RuntimeConfig(workspace=ro_ws), registry, InMemoryTape())
    ro_executor.pipeline.spill.can_persist = lambda: False

    ro_result = (
        await ro_executor.execute(
            [
                _call(
                    "t2",
                    "bash",
                    {"cmd": "run", "timeout_seconds": 1.0, "max_output_bytes": 60},
                )
            ]
        )
    ).results[0]
    assert ro_result.status == ToolExecutionStatus.TIMEOUT.value
    assert "exit_code" not in ro_result.metadata
    assert "artifact_path" not in ro_result.metadata
    assert not (ro_ws / ARTIFACTS_DIR).exists()
    assert secret not in ro_result.content
    assert "not saved: read-only session" in ro_result.content
    assert ro_result.content.endswith(
        "[command timed out after 1s; process group killed]"
    )


@pytest.mark.asyncio
async def test_timeout_without_partial_output_keeps_json_and_strips_exit_code(
    tmp_path: Path,
) -> None:
    async def silent_timeout(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 2s",
            metadata={"exit_code": 124},
            partial_output="",
        )

    registry = ToolRegistry(
        [_dummy_def(name="bash", input_model=BashInput, handler=silent_timeout)]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())

    result = (
        await executor.execute([_call("t0", "bash", {"cmd": "sleep 5"})])
    ).results[0]
    assert result.status == ToolExecutionStatus.TIMEOUT.value
    assert "exit_code" not in result.metadata
    payload = json.loads(result.content)
    assert payload == {
        "error": "tool_timeout",
        "message": "command timed out after 2s",
    }


@pytest.mark.asyncio
async def test_spill_write_exception_preserves_head_tail_and_failure_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime import spill as spill_mod

    def _boom(*_args: Any, **_kwargs: Any) -> Path | None:
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(spill_mod, "persist", _boom)
    content, ref = await SpillStore().spill(
        tmp_path, "c1", "HEAD-" + ("a" * 80) + "-TAIL", max_bytes=20
    )

    assert ref is None
    assert content.startswith("HEAD-aaaaaaa")
    assert content.endswith("aaa-TAIL")
    assert "70 bytes omitted" in content
    assert "not saved: spill write failed" in content


@pytest.mark.asyncio
async def test_pipeline_narrows_but_never_widens_max_output_bytes(
    tmp_path: Path,
) -> None:
    async def echo_handler(input_data: BaseModel) -> ToolOutput:
        return ToolOutput(content=_CappedInput.model_validate(input_data).value)

    registry = ToolRegistry(
        [
            _dummy_def(
                name="capped",
                input_model=_CappedInput,
                handler=echo_handler,
                max_output_bytes=50,
            )
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())

    narrow = (
        await executor.execute(
            [
                _call(
                    "n1",
                    "capped",
                    {"value": "A" * 40, "max_output_bytes": 20},
                )
            ]
        )
    ).results[0]
    assert narrow.metadata["truncated"] is True
    assert narrow.metadata["max_bytes"] == 20

    wide = (
        await executor.execute(
            [
                _call(
                    "w1",
                    "capped",
                    {"value": "B" * 80, "max_output_bytes": 500},
                )
            ]
        )
    ).results[0]
    assert wide.metadata["truncated"] is True
    assert wide.metadata["max_bytes"] == 50


def test_system_prompt_and_registry_contracts_are_accurate() -> None:
    assert "You create by" not in SYSTEM_PROMPT
    assert "byreading" not in SYSTEM_PROMPT
    assert "interactive coding agent" not in SYSTEM_PROMPT
    assert "Created by" in SYSTEM_PROMPT
    assert "by reading" in SYSTEM_PROMPT
    assert all(line == line.rstrip(" \t") for line in SYSTEM_PROMPT.splitlines())
    assert "single edit call" not in SYSTEM_PROMPT
    assert "full rewrites" not in SYSTEM_PROMPT
    assert "Read-only tool calls in one turn run in parallel" in SYSTEM_PROMPT
    assert "runs sequentially" in SYSTEM_PROMPT
    assert "no confirmation channel" in SYSTEM_PROMPT
    assert "experiment on a copy" in SYSTEM_PROMPT
    assert "re-verify key invariants" in SYSTEM_PROMPT
    assert "fabricating guessed data" in SYSTEM_PROMPT

    tools = {tool.name: tool for tool in core_tool_definitions()}
    edit_desc = tools["edit"].description
    assert "path + old + new" in edit_desc
    assert "insert_before" in edit_desc and "insert_after" in edit_desc
    assert "content" in edit_desc and "path + patch" in edit_desc

    bash_desc = tools["bash"].description
    assert "/bin/bash" in bash_desc and "/bin/sh" in bash_desc
    assert "do not persist" in bash_desc
    assert "stdout/stderr" in bash_desc

    write_desc = tools["write"].description
    assert "new file only" in write_desc
    assert "refuses to overwrite" in write_desc


@pytest.mark.asyncio
async def test_validation_error_includes_actionable_hint_especially_for_edit(
    tmp_path: Path,
) -> None:
    session = RuntimeSession.create(tmp_path, tools=create_core_registry(tmp_path))

    edit_bad = (
        await session.execute_tool_calls(
            [_call("e1", "edit", {"path": "a.py", "old": "SECRET_OLD", "content": "x"})]
        )
    ).results[0]
    assert edit_bad.status == ToolExecutionStatus.INVALID_ARGUMENTS.value
    assert "SECRET_OLD" not in edit_bad.content
    payload = json.loads(edit_bad.content)
    assert payload["error"] == "validation_error"
    assert "path + old + new" in payload["hint"]
    assert "insert_before" in payload["hint"]
    assert "path + patch" in payload["hint"]

    missing_path = (
        await session.execute_tool_calls([_call("r1", "read", {})])
    ).results[0]
    read_payload = json.loads(missing_path.content)
    assert "path" in read_payload["hint"]


@pytest.mark.asyncio
async def test_path_escape_hints_distinguish_read_write_cwd_and_nested(
    tmp_path: Path,
) -> None:
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    target = outside / "file.txt"
    target.write_text("hi\n", encoding="utf-8")
    session = RuntimeSession.create(ws, tools=create_core_registry(ws))
    session.set_config(session.config.model_copy(update={"confine_reads": True}))

    read_res_no_add = (
        await session.execute_tool_calls([_call("r0", "read", {"path": str(target)})])
    ).results[0]
    read_hint_no_add = json.loads(read_res_no_add.content)["hint"]
    assert "--add-dir" not in read_hint_no_add and "/add-dir" not in read_hint_no_add

    session.set_config(
        session.config.model_copy(
            update={"can_add_read_dir": True, "confine_reads": True}
        )
    )
    read_res = (
        await session.execute_tool_calls([_call("r1", "read", {"path": str(target)})])
    ).results[0]
    read_hint = json.loads(read_res.content)["hint"]
    assert "--add-dir" in read_hint and "/add-dir" in read_hint

    write_res = (
        await session.execute_tool_calls(
            [_call("w1", "write", {"path": str(target), "content": "x"})]
        )
    ).results[0]
    write_hint = json.loads(write_res.content)["hint"]
    assert "add-dir" not in write_hint
    assert "writable workspace root" in write_hint

    edit_res = (
        await session.execute_tool_calls(
            [_call("e1", "edit", {"path": str(target), "old": "hi", "new": "yo"})]
        )
    ).results[0]
    edit_hint = json.loads(edit_res.content)["hint"]
    assert "add-dir" not in edit_hint
    assert "writable workspace root" in edit_hint

    cwd_res = (
        await session.execute_tool_calls(
            [_call("b1", "bash", {"cmd": "pwd", "cwd": str(outside)})]
        )
    ).results[0]
    cwd_hint = json.loads(cwd_res.content)["hint"]
    assert "add-dir" not in cwd_hint
    assert "writable workspace root" in cwd_hint

    nested_read = await session.executor.dispatch_nested(
        "read", {"path": str(target)}, parent_call_id="p1", seq=1
    )
    nested_hint = json.loads(nested_read.content)["hint"]
    assert "add-dir" not in nested_hint


@pytest.mark.asyncio
async def test_timeout_partial_output_bounds_before_redaction_and_runs_in_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_head = "sk-HeadSecret1234567890"
    secret_tail = "sk-TailSecret0987654321"
    huge = f"HEAD {secret_head}\n" + ("x" * (400 * 1024)) + f"\n{secret_tail} TAIL\n"
    observed: list[tuple[int, int]] = []
    main_tid = threading.get_ident()
    orig_redact = executor_errors.redact_text

    def spy_redact(text: str) -> str:
        observed.append((threading.get_ident(), len(text.encode("utf-8"))))
        return orig_redact(text)

    monkeypatch.setattr(executor_errors, "redact_text", spy_redact)

    async def huge_timeout(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 1s",
            metadata={"exit_code": 124},
            partial_output=huge,
        )

    registry = ToolRegistry(
        [
            _dummy_def(
                name="bash",
                input_model=BashInput,
                handler=huge_timeout,
                max_output_bytes=200,
            )
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())
    result = (await executor.execute([_call("h1", "bash", {"cmd": "yes"})])).results[0]

    assert result.status == ToolExecutionStatus.TIMEOUT.value
    assert len(observed) == 1
    worker_tid, redact_input_bytes = observed[0]
    assert worker_tid != main_tid
    assert redact_input_bytes <= executor_errors.MAX_TIMEOUT_REDACT_BYTES + 128
    assert secret_head not in result.content
    assert secret_tail not in result.content
    assert "[REDACTED]" in result.content


@pytest.mark.asyncio
async def test_ssh_timeout_partial_output_uses_remote_state_unknown_trailer(
    tmp_path: Path,
) -> None:
    async def ssh_timeout(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 3s",
            metadata={"backend": "ssh", "exit_code": 124},
            partial_output="remote line\n",
        )

    async def flag_timeout(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 4s",
            metadata={"remote_state_unknown": True},
            partial_output="partial\n",
        )

    registry = ToolRegistry(
        [
            _dummy_def(name="bash", input_model=BashInput, handler=ssh_timeout),
            _dummy_def(name="remote_op", input_model=_PlainInput, handler=flag_timeout),
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())

    r_ssh = (await executor.execute([_call("s1", "bash", {"cmd": "sleep 9"})])).results[
        0
    ]
    assert r_ssh.status == ToolExecutionStatus.TIMEOUT.value
    assert "exit_code" not in r_ssh.metadata
    assert r_ssh.content == (
        "remote line\n"
        "[command timed out after 3s; "
        "local ssh client terminated, remote state unknown]"
    )

    r_flag = (
        await executor.execute([_call("s2", "remote_op", {"value": "x"})])
    ).results[0]
    assert r_flag.content == (
        "partial\n"
        "[command timed out after 4s; "
        "local ssh client terminated, remote state unknown]"
    )


@pytest.mark.asyncio
async def test_outer_guard_grace_does_not_extend_tool_context_timeout_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executor_support, "GUARD_GRACE_SECONDS", 0.2)
    run_code_def = _dummy_def(
        name="run_code", input_model=_CappedInput, timeout_seconds=600.0
    )
    assert (
        base_timeout_for(
            run_code_def, _CappedInput(value="x", timeout_seconds=30.0), 60.0
        )
        == 600.0
    )
    assert (
        timeout_for(run_code_def, _CappedInput(value="x", timeout_seconds=30.0), 60.0)
        == 600.2
    )

    seen_timeouts: list[float] = []

    async def timed_handler(args: BaseModel, context: ToolContext) -> ToolOutput:
        data = _CappedInput.model_validate(args)
        seen_timeouts.append(context.timeout_seconds)
        if data.value == "within_grace":
            await asyncio.sleep(0.1)
            return ToolOutput(content="finished inside grace")
        await asyncio.sleep(1.0)
        return ToolOutput(content="never")

    registry = ToolRegistry(
        [
            _dummy_def(
                name="timed",
                input_model=_CappedInput,
                handler=timed_handler,
                timeout_seconds=0.05,
            )
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())

    ok = (
        await executor.execute(
            [_call("g1", "timed", {"value": "within_grace", "timeout_seconds": 0.05})]
        )
    ).results[0]
    assert ok.status == ToolExecutionStatus.OK.value
    assert ok.content == "finished inside grace"
    assert seen_timeouts[-1] == pytest.approx(0.05)

    timed_out = (
        await executor.execute(
            [_call("g2", "timed", {"value": "past_grace", "timeout_seconds": 0.05})]
        )
    ).results[0]
    assert timed_out.status == ToolExecutionStatus.TIMEOUT.value
    assert seen_timeouts[-1] == pytest.approx(0.05)


@pytest.mark.asyncio
async def test_nested_bash_timeout_skips_spill_and_respects_max_result_bytes(
    tmp_path: Path,
) -> None:
    secret = "sk-NestedSecret1234567890"
    noisy = f"HEAD token={secret} " + ("z" * 2000) + " TAIL"

    async def nested_timeout(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 1s",
            metadata={"exit_code": 124},
            partial_output=noisy,
        )

    registry = ToolRegistry(
        [
            _dummy_def(
                name="bash",
                input_model=BashInput,
                handler=nested_timeout,
                max_output_bytes=500,
            )
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())

    res = await executor.dispatch_nested(
        "bash",
        {"cmd": "sleep 5"},
        parent_call_id="p1",
        seq=1,
        max_result_bytes=120,
    )
    assert res.status == ToolExecutionStatus.TIMEOUT.value
    assert len(res.content.encode("utf-8")) <= 120
    assert not (tmp_path / ARTIFACTS_DIR).exists()
    assert "artifact_path" not in res.metadata
    assert "exit_code" not in res.metadata
    assert secret not in res.content
    assert "[REDACTED]" in res.content

    narrower = await executor.dispatch_nested(
        "bash",
        {"cmd": "sleep 5", "max_output_bytes": 80},
        parent_call_id="p1",
        seq=2,
        max_result_bytes=500,
    )
    assert narrower.status == ToolExecutionStatus.TIMEOUT.value
    assert len(narrower.content.encode("utf-8")) <= 80
    assert not (tmp_path / ARTIFACTS_DIR).exists()
    assert "exit_code" not in narrower.metadata
    assert secret not in narrower.content


@pytest.mark.asyncio
async def test_spill_write_failure_counts_exact_multibyte_utf8_omitted_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime import spill as spill_mod

    monkeypatch.setattr(spill_mod, "persist", lambda *_a, **_kw: None)
    content, ref = await SpillStore().spill(tmp_path, "mb1", "中文测试", max_bytes=5)

    assert ref is None
    assert content.startswith("中\n\n")
    assert "9 bytes omitted" in content
    assert "7 bytes omitted" not in content
    assert "not saved: spill write failed" in content


@pytest.mark.asyncio
async def test_timeout_cut_boundary_never_leaks_split_password(
    tmp_path: Path,
) -> None:
    from sake.capability.tools.subprocess_io import (
        PARTIAL_STREAM_BYTES,
        BoundedStreamBuffer,
        format_partial_output,
    )

    secret = "SUPER_SECRET_SYNTHETIC_VALUE_12345"
    # 1. Stream buffer 128 KiB cut: place `password=` in the omitted middle so the
    # raw 64 KiB tail starts right at `secret` before boundary sanitization.
    half_stream = PARTIAL_STREAM_BYTES // 2
    stream_tail_pad = b"\n" + (b"t" * (half_stream - len(secret) - 9)) + b"\nfooter\n"
    assert len(secret.encode("utf-8") + stream_tail_pad) == half_stream
    stream_payload = (
        b"header\n"
        + (b"a" * (PARTIAL_STREAM_BYTES + 20_000))
        + b"password="
        + secret.encode("utf-8")
        + stream_tail_pad
    )
    assert stream_payload[-half_stream:].startswith(secret.encode("utf-8"))
    stream_buf = BoundedStreamBuffer()
    stream_buf.append(stream_payload)
    stream_partial = format_partial_output(stream_buf, BoundedStreamBuffer())
    assert stream_partial is not None
    assert secret not in stream_partial
    assert "header" in stream_partial
    assert "footer" in stream_partial

    # Also verify a single newline-free line crossing the 128 KiB cut drops completely.
    single_line_buf = BoundedStreamBuffer()
    single_line_buf.append(
        (b"x" * (PARTIAL_STREAM_BYTES + 20_000))
        + b"password="
        + secret.encode("utf-8")
        + (b"y" * (half_stream - len(secret)))
    )
    single_partial = format_partial_output(single_line_buf, BoundedStreamBuffer())
    assert single_partial is not None
    assert secret not in single_partial

    # 2. Executor 256 KiB cut: place `password=` in the omitted middle so the raw
    # tail starts right at `secret`.
    tail_budget = executor_errors.MAX_TIMEOUT_REDACT_BYTES - int(
        executor_errors.MAX_TIMEOUT_REDACT_BYTES * 0.6
    )
    exec_tail_pad = "\n" + ("z" * (tail_budget - len(secret) - 11)) + "\nend-line\n"
    assert len((secret + exec_tail_pad).encode("utf-8")) == tail_budget
    exec_payload = (
        "head-line\n"
        + ("b" * (executor_errors.MAX_TIMEOUT_REDACT_BYTES + 20_000))
        + "password="
        + secret
        + exec_tail_pad
    )
    assert exec_payload.encode("utf-8")[-tail_budget:].startswith(
        secret.encode("utf-8")
    )

    async def timeout_handler(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 1s",
            metadata={"exit_code": 124},
            partial_output=exec_payload,
        )

    registry = ToolRegistry(
        [
            _dummy_def(
                name="bash",
                input_model=BashInput,
                handler=timeout_handler,
                max_output_bytes=500,
            )
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())
    res = (await executor.execute([_call("sec1", "bash", {"cmd": "x"})])).results[0]

    assert res.status == ToolExecutionStatus.TIMEOUT.value
    assert secret not in res.content
    if "artifact_path" in res.metadata:
        artifact = Path(res.metadata["artifact_path"]).read_text(encoding="utf-8")
        assert secret not in artifact


@pytest.mark.asyncio
async def test_timeout_cut_boundary_never_leaks_split_pem_private_key(
    tmp_path: Path,
) -> None:
    from sake.capability.tools.subprocess_io import (
        PARTIAL_STREAM_BYTES,
        BoundedStreamBuffer,
        format_partial_output,
    )

    body_line = "SYNTHETIC_PEM_BODY_CHUNK_AABBCCDD11223344"
    pem_block = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        + ((body_line + "\n") * 200)
        + "-----END RSA PRIVATE KEY-----\n"
    )

    # 1. Cross the 64 KiB head / 128 KiB stream cut.
    half_stream = PARTIAL_STREAM_BYTES // 2
    stream_buf = BoundedStreamBuffer()
    stream_text = (
        ("head-pad\n" * (half_stream // 9 - 20))
        + pem_block
        + ("mid-pad\n" * 4_000)
        + pem_block
        + ("tail-pad\n" * (half_stream // 9 - 20))
    )
    stream_buf.append(stream_text.encode("utf-8"))
    stream_partial = format_partial_output(stream_buf, BoundedStreamBuffer())
    assert stream_partial is not None
    assert body_line not in stream_partial

    # 2. Cross the 256 KiB executor cut on both head and tail boundaries.
    head_cut = int(executor_errors.MAX_TIMEOUT_REDACT_BYTES * 0.6)
    tail_cut = executor_errors.MAX_TIMEOUT_REDACT_BYTES - head_cut
    exec_text = (
        ("h" * 9 + "\n") * (head_cut // 10 - 20)
        + pem_block
        + ("m" * 9 + "\n") * 10_000
        + pem_block
        + ("t" * 9 + "\n") * (tail_cut // 10 - 20)
    )

    async def pem_timeout(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 1s",
            metadata={"exit_code": 124},
            partial_output=exec_text,
        )

    registry = ToolRegistry(
        [
            _dummy_def(
                name="bash",
                input_model=BashInput,
                handler=pem_timeout,
                max_output_bytes=500,
            )
        ]
    )
    executor = ToolExecutor(RuntimeConfig(workspace=tmp_path), registry, InMemoryTape())
    res = (await executor.execute([_call("pem1", "bash", {"cmd": "x"})])).results[0]

    assert res.status == ToolExecutionStatus.TIMEOUT.value
    assert body_line not in res.content
    if "artifact_path" in res.metadata:
        artifact = Path(res.metadata["artifact_path"]).read_text(encoding="utf-8")
        assert body_line not in artifact


@pytest.mark.asyncio
async def test_nested_silent_timeout_respects_max_result_bytes(
    tmp_path: Path,
) -> None:
    from sake.capability.tools import create_core_registry

    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        create_core_registry(tmp_path),
        InMemoryTape(),
    )

    silent = await executor.dispatch_nested(
        "bash",
        {"cmd": "sleep 0.5", "timeout_seconds": 0.1},
        parent_call_id="p-silent",
        seq=1,
        max_result_bytes=50,
    )
    assert silent.status == ToolExecutionStatus.TIMEOUT.value
    assert len(silent.content.encode("utf-8")) <= 50
    assert not (tmp_path / ARTIFACTS_DIR).exists()
    assert "artifact_path" not in silent.metadata
    assert "exit_code" not in silent.metadata

    whitespace = await executor.dispatch_nested(
        "bash",
        {"cmd": "printf '   \\n\\t  '; sleep 0.5", "timeout_seconds": 0.1},
        parent_call_id="p-silent",
        seq=2,
        max_result_bytes=50,
    )
    assert whitespace.status == ToolExecutionStatus.TIMEOUT.value
    assert len(whitespace.content.encode("utf-8")) <= 50
    assert not (tmp_path / ARTIFACTS_DIR).exists()
    assert "artifact_path" not in whitespace.metadata
    assert "exit_code" not in whitespace.metadata


@pytest.mark.asyncio
async def test_timeout_cut_boundary_never_leaks_split_multiline_quoted_secret(
    tmp_path: Path,
) -> None:
    from sake.capability.tools.subprocess_io import (
        PARTIAL_STREAM_BYTES,
        BoundedStreamBuffer,
        format_partial_output,
    )

    secret = "SYNTHETIC_MULTILINE_TEST"
    half_stream = PARTIAL_STREAM_BYTES // 2

    for quote in ('"', "'"):
        quoted_block = (
            f"password={quote}prefix_line\n"
            + ((f"{secret}_LINE\n") * 200)
            + f"suffix_line{quote}\n"
        )
        stream_text = (
            ("head-pad\n" * (half_stream // 9 - 20))
            + quoted_block
            + ("mid-pad\n" * 4_000)
            + quoted_block
            + ("tail-pad\n" * (half_stream // 9 - 20))
        )
        stream_buf = BoundedStreamBuffer()
        stream_buf.append(stream_text.encode("utf-8"))
        stream_partial = format_partial_output(stream_buf, BoundedStreamBuffer())
        assert stream_partial is not None
        assert secret not in stream_partial
        assert "head-pad" in stream_partial
        assert "tail-pad" in stream_partial

        reverse_stream = (
            ("head-pad\n" * 10_000)
            + f"secret={quote}omitted_open\n"
            + ("mid-secret\n" * 100)
            + f"{secret}_TAIL_ONLY\n"
            + f"closing_part{quote}\n"
            + ("tail-pad\n" * (half_stream // 9 - 40))
        )
        reverse_buf = BoundedStreamBuffer()
        reverse_buf.append(reverse_stream.encode("utf-8"))
        reverse_partial = format_partial_output(reverse_buf, BoundedStreamBuffer())
        assert reverse_partial is not None
        assert secret not in reverse_partial
        assert "tail-pad" in reverse_partial

    head_cut = int(executor_errors.MAX_TIMEOUT_REDACT_BYTES * 0.6)
    tail_cut = executor_errors.MAX_TIMEOUT_REDACT_BYTES - head_cut
    for idx, quote in enumerate(('"', "'")):
        quoted_block = (
            f"api_key={quote}line0\n"
            + ((f"{secret}_EXEC\n") * 200)
            + f"line_end{quote}\n"
        )
        exec_text = (
            ("h" * 9 + "\n") * (head_cut // 10 - 20)
            + quoted_block
            + ("m" * 9 + "\n") * 10_000
            + quoted_block
            + ("t" * 9 + "\n") * (tail_cut // 10 - 20)
        )

        def _make_timeout_handler(payload: str):
            async def quoted_timeout(_args: BaseModel) -> ToolOutput:
                raise ToolTimeoutError(
                    "command timed out after 1s",
                    metadata={"exit_code": 124},
                    partial_output=payload,
                )

            return quoted_timeout

        registry = ToolRegistry(
            [
                _dummy_def(
                    name="bash",
                    input_model=BashInput,
                    handler=_make_timeout_handler(exec_text),
                    max_output_bytes=500,
                )
            ]
        )
        executor = ToolExecutor(
            RuntimeConfig(workspace=tmp_path), registry, InMemoryTape()
        )
        res = (
            await executor.execute([_call(f"qsec-{idx}", "bash", {"cmd": "x"})])
        ).results[0]

        assert res.status == ToolExecutionStatus.TIMEOUT.value
        assert "artifact_path" in res.metadata
        artifact_path = Path(res.metadata["artifact_path"])
        assert artifact_path.exists()
        assert secret not in res.content
        assert secret not in artifact_path.read_text(encoding="utf-8")

        reverse_exec = (
            ("h" * 9 + "\n") * (head_cut // 10 + 5_000)
            + f"token={quote}omitted_open\n"
            + ("m" * 9 + "\n") * 200
            + f"{secret}_EXEC_TAIL_ONLY\n"
            + f"closing_part{quote}\n"
            + ("t" * 9 + "\n") * (tail_cut // 10 - 40)
        )
        rev_registry = ToolRegistry(
            [
                _dummy_def(
                    name="bash",
                    input_model=BashInput,
                    handler=_make_timeout_handler(reverse_exec),
                    max_output_bytes=500,
                )
            ]
        )
        rev_executor = ToolExecutor(
            RuntimeConfig(workspace=tmp_path), rev_registry, InMemoryTape()
        )
        rev_res = (
            await rev_executor.execute([_call(f"qrev-{idx}", "bash", {"cmd": "x"})])
        ).results[0]
        assert rev_res.status == ToolExecutionStatus.TIMEOUT.value
        assert "artifact_path" in rev_res.metadata
        rev_artifact = Path(rev_res.metadata["artifact_path"])
        assert rev_artifact.exists()
        assert secret not in rev_res.content
        assert secret not in rev_artifact.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_timeout_cut_trailing_unclosed_log_never_cancels_secret_tail_trim(
    tmp_path: Path,
) -> None:
    from sake.capability.tools.subprocess_io import (
        PARTIAL_STREAM_BYTES,
        BoundedStreamBuffer,
        format_partial_output,
    )

    label = "SYNTHETIC_MULTILINE_TEST"
    half_stream = PARTIAL_STREAM_BYTES // 2
    stream_suffix = "tail\n" * ((half_stream - 1_000) // 5)
    stream_raw = (
        "safe\n" * 45_000
        + 'password="prefix\n'
        + "line\n" * 200
        + label
        + '\nclosing"\n'
        + stream_suffix
        + 'status="still working'
    )
    stream_buf = BoundedStreamBuffer()
    stream_buf.append(stream_raw.encode("utf-8"))
    assert stream_buf.omitted_bytes == 0
    stream_partial = format_partial_output(stream_buf, BoundedStreamBuffer())
    assert stream_partial is not None
    assert label not in stream_partial
    assert 'status="still working' in stream_partial

    overflow_buf = BoundedStreamBuffer(max_bytes=16_384)
    overflow_raw = (
        "safe\n" * 5_000
        + 'password="prefix\n'
        + "line\n" * 200
        + label
        + '\nclosing"\n'
        + "tail\n" * 1_500
        + 'status="still working'
    )
    overflow_buf.append(overflow_raw.encode("utf-8"))
    assert overflow_buf.omitted_bytes > 0
    raw_captured = overflow_buf.to_bytes().decode("utf-8", errors="ignore")
    assert 'password="' not in raw_captured
    assert label in raw_captured
    overflow_partial = format_partial_output(overflow_buf, BoundedStreamBuffer())
    assert overflow_partial is not None
    assert label not in overflow_partial
    assert 'status="still working' in overflow_partial

    tail_budget = executor_errors.MAX_TIMEOUT_REDACT_BYTES - int(
        executor_errors.MAX_TIMEOUT_REDACT_BYTES * 0.6
    )
    exec_suffix = "tail\n" * ((tail_budget - 800) // 5)
    exec_raw = (
        "safe\n" * 45_000
        + 'password="prefix\n'
        + "line\n" * 200
        + label
        + '\nclosing"\n'
        + exec_suffix
        + 'status="still working'
    )

    for idx, max_output_bytes in enumerate((500, 20_000)):

        async def _timeout_handler(_args: BaseModel) -> ToolOutput:
            raise ToolTimeoutError(
                "command timed out after 1s",
                metadata={"exit_code": 124},
                partial_output=exec_raw,
            )

        registry = ToolRegistry(
            [
                _dummy_def(
                    name="bash",
                    input_model=BashInput,
                    handler=_timeout_handler,
                    max_output_bytes=max_output_bytes,
                )
            ]
        )
        executor = ToolExecutor(
            RuntimeConfig(workspace=tmp_path), registry, InMemoryTape()
        )
        res = (
            await executor.execute([_call(f"r4-1-{idx}", "bash", {"cmd": "x"})])
        ).results[0]
        assert res.status == ToolExecutionStatus.TIMEOUT.value
        assert "artifact_path" in res.metadata
        artifact_path = Path(res.metadata["artifact_path"])
        assert artifact_path.exists()
        assert label not in res.content
        assert label not in artifact_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_nested_silent_timeout_respects_min_of_max_result_and_max_output_bytes(
    tmp_path: Path,
) -> None:
    from sake.capability.tools import create_core_registry

    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        create_core_registry(tmp_path),
        InMemoryTape(),
    )

    cases = [
        ("sleep 0.5", 50, 10),
        ("sleep 0.5", 10, 50),
        ("printf '   \\n\\t  '; sleep 0.5", 50, 10),
        ("printf '   \\n\\t  '; sleep 0.5", 10, 50),
    ]
    for seq, (cmd, max_result_bytes, max_output_bytes) in enumerate(cases, start=1):
        res = await executor.dispatch_nested(
            "bash",
            {
                "cmd": cmd,
                "timeout_seconds": 0.1,
                "max_output_bytes": max_output_bytes,
            },
            parent_call_id="p-silent-min",
            seq=seq,
            max_result_bytes=max_result_bytes,
        )
        assert res.status == ToolExecutionStatus.TIMEOUT.value
        assert len(res.content.encode("utf-8")) <= 10
        assert not (tmp_path / ARTIFACTS_DIR).exists()
        assert "artifact_path" not in res.metadata
        assert "exit_code" not in res.metadata


@pytest.mark.asyncio
async def test_overflow_closing_quote_preceded_by_equals_and_16mib_event_loop_latency(
    tmp_path: Path,
) -> None:
    import time

    from sake.capability.tools.subprocess_io import (
        BoundedStreamBuffer,
        format_partial_output,
    )

    label = "SYNTHETIC_MULTILINE_EQUALS_TEST"
    overflow_buf = BoundedStreamBuffer(max_bytes=16_384)
    overflow_raw = (
        "safe\n" * 5_000
        + 'password="prefix\n'
        + "line\n" * 200
        + label
        + '\nclosing="\n'
        + "tail\n" * 1_500
        + 'status="still working'
    )
    overflow_buf.append(overflow_raw.encode("utf-8"))
    assert overflow_buf.omitted_bytes > 0
    partial = format_partial_output(overflow_buf, BoundedStreamBuffer())
    assert partial is not None
    assert label not in partial

    for idx, max_output_bytes in enumerate((500, 20_000)):

        async def _timeout_handler(_args: BaseModel) -> ToolOutput:
            raise ToolTimeoutError(
                "command timed out after 1s",
                partial_output=partial,
            )

        registry = ToolRegistry(
            [
                _dummy_def(
                    name="bash",
                    input_model=BashInput,
                    handler=_timeout_handler,
                    max_output_bytes=max_output_bytes,
                )
            ]
        )
        executor = ToolExecutor(
            RuntimeConfig(workspace=tmp_path), registry, InMemoryTape()
        )
        res = (
            await executor.execute([_call(f"r5-1-{idx}", "bash", {"cmd": "x"})])
        ).results[0]
        assert res.status == ToolExecutionStatus.TIMEOUT.value
        assert label not in res.content
        if "artifact_path" in res.metadata:
            artifact_text = Path(res.metadata["artifact_path"]).read_text(
                encoding="utf-8"
            )
            assert label not in artifact_text

    big_buf = BoundedStreamBuffer()
    big_buf.append(b"logline\n" * 2_097_152)
    t0 = time.process_time()
    big_partial = format_partial_output(big_buf, BoundedStreamBuffer())
    elapsed = time.process_time() - t0
    assert big_partial is not None
    assert elapsed < 0.15


@pytest.mark.asyncio
async def test_middle_secret_quote_state_tracks_unclosed_and_closed_cuts(
    tmp_path: Path,
) -> None:
    from sake.capability.tools import create_core_registry
    from sake.capability.tools.subprocess_io import (
        BoundedStreamBuffer,
        format_partial_output,
    )

    label = "SYNTHETIC_MULTILINE_R6_TEST"
    raw_unclosed = (
        "log\n" * 17_634 + 'password="prefix\n' + "val\n" * 16_634 + label + "\n"
    )
    buf = BoundedStreamBuffer()
    buf.append(raw_unclosed.encode("utf-8"))
    partial = format_partial_output(buf, BoundedStreamBuffer())
    assert partial is not None
    assert label not in partial

    raw_exec_unclosed = (
        "log\n" * 40_000 + 'password="prefix\n' + "val\n" * 27_000 + label + "\n"
    )

    async def _unclosed_handler(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 1s",
            partial_output=raw_exec_unclosed,
        )

    for idx, cap in enumerate((500, 20_000)):
        reg = ToolRegistry(
            [
                _dummy_def(
                    name="bash",
                    input_model=BashInput,
                    handler=_unclosed_handler,
                    max_output_bytes=cap,
                )
            ]
        )
        ex = ToolExecutor(RuntimeConfig(workspace=tmp_path), reg, InMemoryTape())
        res = (await ex.execute([_call(f"r6-1-{idx}", "bash", {"cmd": "x"})])).results[
            0
        ]
        assert res.status == ToolExecutionStatus.TIMEOUT.value
        assert label not in res.content
        assert "artifact_path" in res.metadata
        assert label not in Path(res.metadata["artifact_path"]).read_text(
            encoding="utf-8"
        )

    head_budget = int(executor_errors.MAX_TIMEOUT_REDACT_BYTES * 0.6)
    prefix = "safe\n" * ((head_budget - 40) // 5)
    raw_closed_middle = (
        prefix
        + 'password="secret_val\nclosed"\n'
        + "diag\n" * 22_000
        + "DIAGNOSTIC_END\n"
    )

    async def _closed_middle_handler(_args: BaseModel) -> ToolOutput:
        raise ToolTimeoutError(
            "command timed out after 1s",
            partial_output=raw_closed_middle,
        )

    reg2 = ToolRegistry(
        [
            _dummy_def(
                name="bash",
                input_model=BashInput,
                handler=_closed_middle_handler,
                max_output_bytes=20_000,
            )
        ]
    )
    ex2 = ToolExecutor(RuntimeConfig(workspace=tmp_path), reg2, InMemoryTape())
    res2 = (await ex2.execute([_call("r6-2", "bash", {"cmd": "x"})])).results[0]
    assert res2.status == ToolExecutionStatus.TIMEOUT.value
    assert "DIAGNOSTIC_END" in res2.content
    assert "secret_val" not in res2.content
    assert "artifact_path" in res2.metadata
    art2 = Path(res2.metadata["artifact_path"]).read_text(encoding="utf-8")
    assert "DIAGNOSTIC_END" in art2
    assert "secret_val" not in art2

    payload_file = tmp_path / "r6_payload.txt"
    payload_file.write_text(raw_unclosed, encoding="utf-8")
    real_ex = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        create_core_registry(tmp_path),
        InMemoryTape(),
    )
    real_res = (
        await real_ex.execute(
            [
                _call(
                    "r6-1-real",
                    "bash",
                    {
                        "cmd": f"cat {payload_file}; sleep 2",
                        "timeout_seconds": 0.25,
                        "max_output_bytes": 500,
                    },
                )
            ]
        )
    ).results[0]
    assert real_res.status == ToolExecutionStatus.TIMEOUT.value
    assert label not in real_res.content
    if "artifact_path" in real_res.metadata:
        assert label not in Path(real_res.metadata["artifact_path"]).read_text(
            encoding="utf-8"
        )


@pytest.mark.asyncio
async def test_adjacent_secrets_random_chunks_and_16mib_json_append_speed() -> None:
    import random
    import time

    from sake.capability.tools.subprocess_io import (
        BoundedStreamBuffer,
        format_partial_output,
    )
    from sake.redact import SecretQuoteTracker

    label = "SYNTHETIC_ADJACENT_SECRET"
    sample = (
        "log\n" * 17_000
        + 'API_KEY="abc"\n'
        + 'PASSWORD="line0\n'
        + "secret_line\n" * 8_000
        + label
        + "\n"
    )
    rng = random.Random(42)
    for _ in range(10):
        tracker = SecretQuoteTracker()
        idx = 0
        while idx < len(sample):
            step = rng.randint(1, 257)
            tracker.feed(sample[idx : idx + step])
            idx += step
        assert tracker.active_quote == '"'

    buf = BoundedStreamBuffer()
    raw_bytes = sample.encode("utf-8")
    idx = 0
    while idx < len(raw_bytes):
        step = rng.randint(3, 513)
        buf.append(raw_bytes[idx : idx + step])
        idx += step
    partial = format_partial_output(buf, BoundedStreamBuffer())
    assert partial is not None
    assert label not in partial

    json_chunk = (b'{"id":"12345","name":"abc","ok":"yes"}\n') * 1681
    json_buf = BoundedStreamBuffer()
    t0 = time.process_time()
    for _ in range(256):
        json_buf.append(json_chunk)
    elapsed = time.process_time() - t0
    assert json_buf.total_bytes >= 16 * 1024 * 1024
    assert elapsed < 1.0

    token_json_chunk = (b'{"id":"12345","token":"abc","ok":"yes"}\n') * 1640
    token_buf = BoundedStreamBuffer()
    for _ in range(64):
        token_buf.append(token_json_chunk)
    assert token_buf.total_bytes >= 4 * 1024 * 1024
    t1 = time.process_time()
    token_partial = format_partial_output(token_buf, BoundedStreamBuffer())
    assert token_partial is not None
    assert (time.process_time() - t1) < 2.0
