"""End-to-end and security tests for ``SshOperations``."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import stat
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from sake.agent.tools.operations import Operations
from sake.agent.tools.types import (
    ToolContext,
    ToolExecutionError,
    ToolTimeoutError,
)
from sake.capability.integrations.ssh_ops import (
    SshOperations,
    SshTargetConfig,
)
from sake.capability.tools import (
    BashInput,
    EditInput,
    ReadInput,
    WriteInput,
    create_coding_tools,
)


def _make_fake_ssh(tmp_path: Path) -> tuple[Path, Path]:
    """Create a local executable Python script acting as ``ssh_binary``."""
    log_path = tmp_path / "ssh_calls.jsonl"
    script_path = tmp_path / "fake_ssh"
    script = f"""#!{sys.executable}
import json
import os
import sys

argv = sys.argv[1:]
with open({str(log_path)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")

ctl_cmd = None
idx = 0
while idx < len(argv):
    arg = argv[idx]
    if arg in ("-p", "-i", "-o", "-J", "-F", "-l"):
        idx += 2
    elif arg == "-O":
        ctl_cmd = argv[idx + 1]
        idx += 2
    elif arg.startswith("-"):
        idx += 1
    else:
        break

if ctl_cmd == "exit":
    sys.exit(0)

if idx + 1 >= len(argv):
    sys.stderr.write("missing remote command\\n")
    sys.exit(2)

remote_cmd = argv[idx + 1]
os.execv("/bin/sh", ["/bin/sh", "-c", remote_cmd])
"""
    script_path.write_text(script, encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)
    return script_path, log_path


def _read_calls(log_path: Path) -> list[list[str]]:
    if not log_path.exists():
        return []
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _make_ops(
    tmp_path: Path,
    *,
    control_path: str | None = None,
    command_timeout_seconds: float = 15.0,
    extra_ssh_args: tuple[str, ...] = (),
) -> tuple[SshOperations, Path, Path]:
    ssh_bin, log_path = _make_fake_ssh(tmp_path)
    workspace = tmp_path / "remote_repo"
    workspace.mkdir(exist_ok=True)
    config = SshTargetConfig(
        host="devbox.internal",
        user="builder",
        port=2222,
        remote_workspace=str(workspace),
        ssh_binary=str(ssh_bin),
        command_timeout_seconds=command_timeout_seconds,
        control_path=control_path,
        extra_ssh_args=extra_ssh_args,
    )
    return SshOperations(config), workspace, log_path


def test_config_json_roundtrip_and_immutability() -> None:
    cfg = SshTargetConfig(
        host="10.0.0.5",
        user="deploy",
        port=2200,
        remote_workspace="/srv/repo/",
        identity_file="/home/u/.ssh/id_ed25519",
        extra_ssh_args=("-J", "bastion"),
        control_path="/tmp/ssh-%r@%h:%p",
        control_persist_seconds=90,
        strict_host_key_checking="accept-new",
    )
    assert cfg.remote_workspace == "/srv/repo"
    rebuilt = SshTargetConfig.model_validate_json(cfg.model_dump_json())
    assert rebuilt == cfg
    with pytest.raises(ValidationError):
        cfg.host = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"host": "-oProxyCommand=evil", "remote_workspace": "/srv/repo"},
        {"host": "bad host", "remote_workspace": "/srv/repo"},
        {"host": "", "remote_workspace": "/srv/repo"},
        {"host": "ok", "user": "-evil", "remote_workspace": "/srv/repo"},
        {"host": "ok", "user": "a@b", "remote_workspace": "/srv/repo"},
        {"host": "ok", "remote_workspace": "relative/path"},
        {"host": "ok", "remote_workspace": "/srv/\x00bad"},
        {"host": "ok", "port": 0, "remote_workspace": "/srv/repo"},
        {"host": "ok", "port": 70000, "remote_workspace": "/srv/repo"},
        {"host": "ok", "ssh_binary": "   ", "remote_workspace": "/srv/repo"},
        {"host": "ok", "identity_file": " ", "remote_workspace": "/srv/repo"},
        {"host": "ok", "control_path": "", "remote_workspace": "/srv/repo"},
        {"host": "ok", "extra_ssh_args": ("a\x00b",), "remote_workspace": "/srv/repo"},
        {
            "host": "ok",
            "connect_timeout_seconds": 0,
            "remote_workspace": "/srv/repo",
        },
        {
            "host": "ok",
            "command_timeout_seconds": -1,
            "remote_workspace": "/srv/repo",
        },
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SshTargetConfig(**kwargs)


def test_build_ssh_argv_includes_security_and_control_master_options() -> None:
    plain = SshOperations(SshTargetConfig(host="host.local", remote_workspace="/srv"))
    plain_argv = plain.build_ssh_argv("echo hi")
    assert plain_argv == [
        "ssh",
        "-p",
        "22",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "StrictHostKeyChecking=yes",
        "host.local",
        "echo hi",
    ]

    full = SshOperations(
        SshTargetConfig(
            host="host.local",
            user="alice",
            port=2222,
            remote_workspace="/srv",
            identity_file="/keys/id",
            extra_ssh_args=("-J", "jump"),
            connect_timeout_seconds=0.4,
            control_path="/tmp/ctl.sock",
            control_persist_seconds=0,
            strict_host_key_checking="accept-new",
        )
    )
    argv = full.build_ssh_argv("uname -a")
    assert argv[:2] == ["ssh", "-p"]
    assert argv[3:5] == ["-o", "BatchMode=yes"]
    assert argv[5:7] == ["-o", "ConnectTimeout=1"]
    assert argv[7:9] == ["-o", "StrictHostKeyChecking=accept-new"]
    assert "ControlMaster=auto" in argv
    assert "ControlPath=/tmp/ctl.sock" in argv
    assert "ControlPersist=no" in argv
    assert argv[argv.index("-i") : argv.index("-i") + 2] == ["-i", "/keys/id"]
    assert argv[-4:] == ["-J", "jump", "alice@host.local", "uname -a"]


@pytest.mark.asyncio
async def test_read_write_edit_list_dir_and_core_registry_e2e(tmp_path: Path) -> None:
    ops, workspace, _ = _make_ops(tmp_path)
    typed_ops: Operations = ops
    registry = create_coding_tools(workspace, operations=typed_ops)

    content = "line1\nline2 $(echo nope) 'quoted'\nline3 🚀\n"
    written = await registry.get("write").handler(
        WriteInput(path="pkg/hello.txt", content=content)
    )
    assert written.metadata["bytes"] == len(content.encode("utf-8"))
    assert (workspace / "pkg" / "hello.txt").read_text(encoding="utf-8") == content

    with pytest.raises(ToolExecutionError, match="refusing to overwrite"):
        await ops.write(WriteInput(path="pkg/hello.txt", content="again"))

    with pytest.raises(ToolExecutionError, match="parent directory does not exist"):
        await ops.write(
            WriteInput(path="missing_dir/a.txt", content="x", create_parent_dirs=False)
        )

    full = await registry.get("read").handler(ReadInput(path="pkg/hello.txt"))
    assert full.content == content
    assert full.metadata["truncated"] is False

    sliced = await ops.read(
        ReadInput(path="pkg/hello.txt", start_line=2, end_line=2, max_bytes=10)
    )
    assert sliced.content == "line2 $(ec"
    assert sliced.metadata["truncated"] is True

    await ops.edit(
        EditInput(path="pkg/hello.txt", old="line2", new="LINE2", start_line=2)
    )
    assert "LINE2" in await ops.read_file("pkg/hello.txt")

    await ops.edit(
        EditInput(path="pkg/hello.txt", insert_before="line3", content="inserted\n")
    )
    await ops.edit(
        EditInput(
            path="pkg/hello.txt",
            patch="@@ -1,2 +1,2 @@\n-line1\n+LINE1\n LINE2 $(echo nope) 'quoted'\n",
        )
    )
    final_text = await ops.read_file("pkg/hello.txt")
    assert final_text.startswith("LINE1\n")
    assert "inserted\nline3 🚀\n" in final_text

    with pytest.raises(ToolExecutionError, match="no changes"):
        await ops.edit(EditInput(path="pkg/hello.txt", old="LINE1", new="LINE1"))

    (workspace / ".hidden").write_text("abc", encoding="utf-8")
    (workspace / "sub").mkdir()
    entries = await ops.list_dir(".")
    assert entries == ["file\t.hidden 3B", "dir\tpkg", "dir\tsub"]

    dir_out = await ops.read(ReadInput(path=".", mode="directory"))
    assert dir_out.metadata["entries"] == 3
    assert "dir\tpkg" in dir_out.content

    img = workspace / "pic.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n1234")
    img_out = await ops.read(ReadInput(path="pic.png", mode="image"))
    assert img_out.metadata["bytes"] == 12

    with pytest.raises(ToolExecutionError, match="file does not exist"):
        await ops.read_file("absent.txt")
    with pytest.raises(ToolExecutionError, match="not a file"):
        await ops.read_file("pkg")
    with pytest.raises(ToolExecutionError, match="directory does not exist"):
        await ops.list_dir("no_such_dir")
    with pytest.raises(ToolExecutionError, match="not a directory"):
        await ops.list_dir("pkg/hello.txt")
    with pytest.raises(ToolExecutionError, match="image does not exist"):
        await ops.read(ReadInput(path="no.png", mode="image"))


@pytest.mark.asyncio
async def test_exec_bash_streaming_updates_and_nonzero_exit(tmp_path: Path) -> None:
    ops, workspace, _ = _make_ops(tmp_path)
    sub = workspace / "sub"
    sub.mkdir()
    updates: list[tuple[float, str, dict[str, Any] | None]] = []

    async def on_update(chunk: str, meta: dict[str, Any] | None) -> None:
        updates.append((time.monotonic(), chunk, meta))

    ctx = ToolContext(
        tool_call_id="tc-1",
        on_update=on_update,
        cancel_event=asyncio.Event(),
    )
    py_script = (
        "import sys, time; "
        "sys.stdout.write('first-chunk-🚀\\n'); sys.stdout.flush(); "
        "sys.stderr.write('warn-line\\n'); sys.stderr.flush(); "
        "time.sleep(0.2); "
        "sys.stdout.write('second-chunk\\n'); sys.stdout.flush()"
    )
    cmd = f"{shlex.quote(sys.executable)} -u -c {shlex.quote(py_script)}"
    out = await ops.bash(BashInput(cmd=cmd, cwd="sub"), context=ctx)

    assert out.metadata["exit_code"] == 0
    assert out.metadata["cwd"] == str(sub)
    assert "first-chunk-🚀" in out.content
    assert "second-chunk" in out.content
    assert "stderr:\nwarn-line" in out.content

    stdout_updates = [(t, text) for t, text, m in updates if m == {"stream": "stdout"}]
    stderr_updates = [(t, text) for t, text, m in updates if m == {"stream": "stderr"}]
    joined_stdout = "".join(text for _, text in stdout_updates)
    assert joined_stdout == "first-chunk-🚀\nsecond-chunk\n"
    assert "".join(text for _, text in stderr_updates) == "warn-line\n"
    first_t = next(t for t, text in stdout_updates if "first-chunk" in text)
    second_t = next(t for t, text in stdout_updates if "second-chunk" in text)
    assert second_t - first_t >= 0.12

    failed = await ops.bash(BashInput(cmd="echo partial; echo err >&2; exit 7"))
    assert failed.metadata["exit_code"] == 7
    assert failed.content.startswith("command failed: exit code 7")
    assert "partial" in failed.content
    assert "stderr:\nerr" in failed.content


@pytest.mark.asyncio
async def test_exec_timeout_kills_entire_process_group(tmp_path: Path) -> None:
    ops, workspace, _ = _make_ops(tmp_path, command_timeout_seconds=1.0)
    pid_file = workspace / "grandchild.pid"
    cmd = f"sleep 30 & pid=$!; echo $pid > {pid_file}; wait $pid"
    started = time.monotonic()
    with pytest.raises(ToolTimeoutError, match="timed out"):
        await ops.bash(BashInput(cmd=cmd, timeout_seconds=10.0))
    elapsed = time.monotonic() - started
    assert elapsed < 4.0

    assert pid_file.exists()
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    await asyncio.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(grandchild_pid, 0)


@pytest.mark.asyncio
async def test_exec_cancel_event_interrupts_and_kills_process_group(
    tmp_path: Path,
) -> None:
    ops, workspace, log_path = _make_ops(tmp_path)

    preset = asyncio.Event()
    preset.set()
    with pytest.raises(ToolExecutionError, match="cancelled"):
        await ops.exec("echo never", cancel_event=preset)
    assert _read_calls(log_path) == []

    pid_file = workspace / "cancel_child.pid"
    cancel_event = asyncio.Event()

    async def trigger_cancel() -> None:
        for _ in range(50):
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip():
                break
            await asyncio.sleep(0.02)
        cancel_event.set()

    trigger = asyncio.create_task(trigger_cancel())
    started = time.monotonic()
    try:
        with pytest.raises(ToolExecutionError, match="cancelled"):
            await ops.exec(
                f"sleep 30 & echo $! > {pid_file}; wait",
                cancel_event=cancel_event,
            )
    finally:
        await trigger

    assert time.monotonic() - started < 2.0
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    await asyncio.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


@pytest.mark.asyncio
async def test_path_escape_blocked_before_spawning_ssh(tmp_path: Path) -> None:
    ops, workspace, log_path = _make_ops(tmp_path)
    sibling = f"{workspace}2/secret.txt"
    bad_paths = [
        "../outside.txt",
        "a/b/../../../outside.txt",
        "/etc/passwd",
        sibling,
        "//etc/passwd",
        "safe\x00evil",
    ]
    for bad in bad_paths:
        with pytest.raises(ToolExecutionError):
            await ops.read_file(bad)
        with pytest.raises(ToolExecutionError):
            await ops.write_file(bad, "x")
        with pytest.raises(ToolExecutionError):
            await ops.list_dir(bad)
        with pytest.raises(ToolExecutionError):
            await ops.edit(EditInput(path=bad, old="a", new="b"))
        with pytest.raises(ToolExecutionError):
            await ops.exec("pwd", cwd=bad)
        with pytest.raises(ToolExecutionError):
            await ops.bash(BashInput(cmd="pwd", cwd=bad))

    assert _read_calls(log_path) == []


@pytest.mark.asyncio
async def test_shell_metacharacters_in_paths_do_not_inject(tmp_path: Path) -> None:
    ops, workspace, _ = _make_ops(tmp_path)
    tricky_dir = "dir with 'quotes' $(touch PWNED)"
    tricky_file = f"{tricky_dir}/a; touch PWNED; `touch PWNED` $HOME.txt"

    await ops.write_file(tricky_file, "safe payload\n")
    assert not (workspace / "PWNED").exists()
    assert not (workspace / tricky_dir / "PWNED").exists()
    assert await ops.read_file(tricky_file) == "safe payload\n"

    await ops.edit(EditInput(path=tricky_file, old="safe", new="SAFE"))
    assert await ops.read_file(tricky_file) == "SAFE payload\n"

    entries = await ops.list_dir(tricky_dir)
    assert entries == ["file\ta; touch PWNED; `touch PWNED` $HOME.txt 13B"]

    res = await ops.exec("pwd", cwd=tricky_dir)
    assert res.exit_code == 0
    assert res.stdout.strip() == str(workspace / tricky_dir)
    assert not (workspace / "PWNED").exists()
    assert not (workspace / tricky_dir / "PWNED").exists()


@pytest.mark.asyncio
async def test_control_master_aclose_and_context_manager(tmp_path: Path) -> None:
    ops_no_ctl, _, log_no_ctl = _make_ops(tmp_path, control_path=None)
    await ops_no_ctl.aclose()
    assert _read_calls(log_no_ctl) == []

    ctl_sock = str(tmp_path / "cm.sock")
    ops, _, log_path = _make_ops(tmp_path, control_path=ctl_sock)
    async with ops:
        res = await ops.exec("echo ok")
        assert res.stdout.strip() == "ok"

    calls = _read_calls(log_path)
    assert len(calls) == 2
    assert "ControlMaster=auto" in calls[0]
    assert f"ControlPath={ctl_sock}" in calls[0]
    assert "BatchMode=yes" in calls[0]
    assert calls[1][:2] == ["-O", "exit"]
    assert f"ControlPath={ctl_sock}" in calls[1]
    assert calls[1][-1] == "builder@devbox.internal"


@pytest.mark.asyncio
async def test_missing_ssh_binary_errors_cleanly_and_aclose_ignores_oserror(
    tmp_path: Path,
) -> None:
    ops = SshOperations(
        SshTargetConfig(
            host="example.com",
            remote_workspace=str(tmp_path),
            ssh_binary=str(tmp_path / "nonexistent-ssh"),
            control_path=str(tmp_path / "ctl.sock"),
        )
    )
    with pytest.raises(ToolExecutionError, match="failed to launch"):
        await ops.exec("echo hi")
    await ops.aclose()


@pytest.mark.asyncio
async def test_exec_timeout_populates_partial_output_without_exit_code(
    tmp_path: Path,
) -> None:
    ops, _, _ = _make_ops(tmp_path, command_timeout_seconds=1.0)
    cmd = "printf 'before-out\\n'; printf 'before-err\\n' >&2; sleep 10"
    with pytest.raises(ToolTimeoutError) as exc_info:
        await ops.bash(BashInput(cmd=cmd, timeout_seconds=10.0))

    err = exc_info.value
    assert err.partial_output is not None
    assert "before-out\n" in err.partial_output
    assert "stderr:\nbefore-err\n" in err.partial_output
    assert "exit code" not in err.partial_output
    assert "exit_code" not in err.metadata

    with pytest.raises(ToolTimeoutError) as silent_info:
        await ops.bash(BashInput(cmd="sleep 10", timeout_seconds=10.0))

    assert silent_info.value.partial_output is None
    assert "exit_code" not in silent_info.value.metadata
    assert silent_info.value.metadata["backend"] == "ssh"
    assert silent_info.value.metadata["remote_state_unknown"] is True


@pytest.mark.asyncio
async def test_exec_timeout_under_backpressure_and_slow_on_update_returns_promptly(
    tmp_path: Path,
) -> None:
    ops, _, _ = _make_ops(tmp_path, command_timeout_seconds=10.0)

    async def slow_update(_chunk: str, _meta: dict[str, Any] | None) -> None:
        await asyncio.sleep(10.0)

    ctx = ToolContext(
        tool_call_id="tc-backpressure",
        on_update=slow_update,
        cancel_event=asyncio.Event(),
    )
    cmd = "printf START; yes A | head -c 500000; sleep 30"
    started = time.monotonic()
    with pytest.raises(ToolTimeoutError, match="timed out") as exc_info:
        await ops.bash(BashInput(cmd=cmd, timeout_seconds=1.0), context=ctx)
    elapsed = time.monotonic() - started

    err = exc_info.value
    assert elapsed < 4.0
    assert err.partial_output is not None
    assert "START" in err.partial_output
    assert len(err.partial_output) <= 300_000
    assert err.metadata["backend"] == "ssh"
    assert err.metadata["remote_state_unknown"] is True


@pytest.mark.asyncio
async def test_exec_timeout_bounds_partial_output_on_yes_flood(
    tmp_path: Path,
) -> None:
    ops, _, _ = _make_ops(tmp_path, command_timeout_seconds=10.0)
    started = time.monotonic()
    with pytest.raises(ToolTimeoutError, match="timed out") as exc_info:
        await ops.bash(
            BashInput(cmd="yes 'some log line key=value'", timeout_seconds=1.0)
        )
    elapsed = time.monotonic() - started

    err = exc_info.value
    assert elapsed < 4.0
    assert err.partial_output is not None
    assert len(err.partial_output) <= 300_000
    assert "some log line key=value" in err.partial_output
    assert err.metadata["backend"] == "ssh"
    assert err.metadata["remote_state_unknown"] is True


@pytest.mark.asyncio
async def test_kill_and_reap_unblocks_paused_stream_reader() -> None:
    from sake.capability.tools.subprocess_io import BoundedStreamBuffer, kill_and_reap

    proc = await asyncio.create_subprocess_exec(
        "/bin/sh",
        "-c",
        "printf START; yes A | head -c 500000; sleep 5",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    # Wait briefly so child fills StreamReader buffer and pauses reading.
    await asyncio.sleep(0.15)
    out_buf = BoundedStreamBuffer()
    err_buf = BoundedStreamBuffer()
    started = time.monotonic()
    await kill_and_reap(proc, stdout_buf=out_buf, stderr_buf=err_buf)
    elapsed = time.monotonic() - started

    assert elapsed < 1.0
    assert proc.returncode is not None
    assert out_buf.to_bytes().startswith(b"START")


@pytest.mark.asyncio
async def test_ssh_edit_large_file_over_4mib_is_lossless(tmp_path: Path) -> None:
    ops, remote, _ = _make_ops(tmp_path, command_timeout_seconds=30.0)
    target = remote / "big.txt"
    payload = (
        b"AA\n" + (b"x\n" * 1_100_000) + b"MIDDLE\n" + (b"y\n" * 1_100_000) + b"ZZ\n"
    )
    target.write_bytes(payload)

    out = await ops.edit(EditInput(path="big.txt", old="AA\n", new="BB\n"))

    written = target.read_bytes()
    assert out.metadata["bytes"] == len(payload)
    assert len(written) == len(payload)
    assert written.startswith(b"BB\n")
    assert b"MIDDLE\n" in written
    assert b"omitted" not in written


@pytest.mark.asyncio
async def test_ssh_exec_and_bash_mark_capture_truncation(tmp_path: Path) -> None:
    ops, _, _ = _make_ops(tmp_path, command_timeout_seconds=10.0)
    res = await ops.exec(
        "python3 -c 'import sys; sys.stdout.write(\"A\" * 8192)'",
        max_capture_bytes=1024,
    )
    assert res.exit_code == 0
    assert res.raw_total_bytes == 8192
    assert res.omitted_bytes > 0
    assert "bytes omitted" in res.stdout


@pytest.mark.asyncio
async def test_ssh_read_paginates_5000_lines_via_runtime_session_without_spill(
    tmp_path: Path,
) -> None:
    import re

    from sake.agent.runtime import RuntimeSession
    from sake.agent.runtime.surface import entries_to_messages
    from sake.agent.runtime.types import ToolExecutionStatus
    from sake.capability.tools import create_core_registry
    from sake.provider.types import ChatCompletionMessageToolCall, Function, Role

    ops, remote, _ = _make_ops(tmp_path, command_timeout_seconds=30.0)
    expected_lines = [f"{i:09d}\n" for i in range(1, 5001)]
    (remote / "five_thousand.txt").write_text("".join(expected_lines), encoding="utf-8")
    (remote / "bom.txt").write_bytes(b"\xef\xbb\xbfalpha\r\nbeta\r\n")

    bom_out = await ops.read(ReadInput(path="bom.txt"))
    assert bom_out.content == "alpha\nbeta\n"
    assert bom_out.metadata["truncated"] is False

    patch_out = await ops.edit(
        EditInput(
            path="bom.txt",
            patch="@@ -1,1 +1,1 @@\n-alpha\n+ALPHA\n",
        )
    )
    assert patch_out.metadata["operation"] == "patch"
    assert (remote / "bom.txt").read_bytes() == b"\xef\xbb\xbfALPHA\r\nbeta\r\n"

    local_ws = tmp_path / "local_ws"
    local_ws.mkdir()
    session = RuntimeSession.create(
        local_ws,
        tools=create_core_registry(local_ws, operations=ops),
    )

    collected: list[str] = []
    start_line: int | None = None
    pages = 0

    while True:
        pages += 1
        args: dict[str, object] = {
            "path": "five_thousand.txt",
            "max_bytes": 60_000,
        }
        if start_line is not None:
            args["start_line"] = start_line
        call = ChatCompletionMessageToolCall(
            id=f"ssh-read-p{pages}",
            type="function",
            function=Function(name="read", arguments=json.dumps(args)),
        )
        batch = await session.execute_tool_calls([call])
        res = batch.results[0]
        assert res.status == ToolExecutionStatus.OK.value
        assert "artifact_path" not in res.metadata

        tool_messages = [
            msg
            for msg in entries_to_messages(session.tape.entries)
            if msg.role == Role.TOOL
        ]
        assert tool_messages[-1].tool_call_id == call.id
        model_text = tool_messages[-1].content
        assert isinstance(model_text, str)
        assert len(model_text.encode("utf-8")) <= 20_000
        assert ".sake/artifacts" not in model_text

        body = model_text.split("[truncated", 1)[0]
        collected.extend(body.splitlines(keepends=True))
        if not res.metadata.get("truncated"):
            assert "[truncated" not in model_text
            break

        match = re.search(r"start_line=(\d+)", model_text)
        assert match is not None
        next_line = int(match.group(1))
        assert next_line == res.metadata.get("next_start_line")
        start_line = next_line
        assert pages < 20

    assert pages >= 3
    assert collected == expected_lines
    assert not (local_ws / ".sake" / "artifacts").exists()
