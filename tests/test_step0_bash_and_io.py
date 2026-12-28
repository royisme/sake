"""Regression tests for shell resolution, bash drain/partial output, and I/O."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest

from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.types import ToolExecutionStatus
from sake.agent.tools.types import (
    ToolContext,
    ToolExecutionError,
    ToolOutput,
    ToolTimeoutError,
)
from sake.capability.jobs import JobLimitError, JobStatus, LocalJobManager
from sake.capability.tools import (
    BashInput,
    EditInput,
    ReadInput,
    WriteInput,
    bash_tool,
    create_core_registry,
    edit_tool,
    read_tool,
    write_tool,
)
from sake.capability.tools import shell as shell_module
from sake.capability.tools.bash import BashDetach
from sake.capability.tools.shell import resolve_shell
from sake.provider.types import ChatCompletionMessageToolCall, Function


def test_resolve_shell_prefers_bin_bash_else_bin_sh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.path.isfile("/bin/bash") and os.access("/bin/bash", os.X_OK):
        assert resolve_shell() == "/bin/bash"

    monkeypatch.setattr(shell_module.os.path, "isfile", lambda _p: False)
    assert resolve_shell() == "/bin/sh"

    monkeypatch.setattr(shell_module.os.path, "isfile", lambda _p: True)
    monkeypatch.setattr(shell_module.os, "access", lambda _p, _m: False)
    assert resolve_shell() == "/bin/sh"


@pytest.mark.asyncio
async def test_bash_uses_resolved_shell_and_devnull_stdin() -> None:
    cat_result = await bash_tool(BashInput(cmd="cat", timeout_seconds=2.0))
    assert cat_result.metadata["exit_code"] == 0
    assert cat_result.content == ""

    if resolve_shell().endswith("bash"):
        bash_result = await bash_tool(
            BashInput(cmd='printf "%s" "${BASH_VERSION:+bash-ok}"', timeout_seconds=2.0)
        )
        assert bash_result.metadata["exit_code"] == 0
        assert bash_result.content == "bash-ok"


@pytest.mark.asyncio
async def test_job_manager_uses_resolved_shell_and_devnull_stdin(
    tmp_path: Path,
) -> None:
    manager = LocalJobManager(tmp_path)
    try:
        summary = await manager.start("cat", owner_id="s1")
        done = await manager.wait(summary.job_id, timeout_seconds=3.0)
        assert done.status is JobStatus.EXITED
        assert done.exit_code == 0

        if resolve_shell() == "/bin/bash":
            bash_job = await manager.start(
                'printf "%s" "${BASH_VERSION:+bash-ok}"', owner_id="s1"
            )
            bash_done = await manager.wait(bash_job.job_id, timeout_seconds=3.0)
            assert bash_done.status is JobStatus.EXITED
            chunk = await manager.read_output(bash_job.job_id)
            assert chunk.content == "bash-ok"
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_bash_returns_after_shell_exit_when_bg_child_holds_pipes(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "bg.pid"
    cmd = f"echo front-done; sleep 8 & echo $! > {shlex.quote(str(pid_file))}"
    started = time.monotonic()
    result = await bash_tool(BashInput(cmd=cmd, timeout_seconds=5.0))
    elapsed = time.monotonic() - started

    assert result.metadata["exit_code"] == 0
    assert "front-done\n" in result.content
    assert elapsed < 2.0

    bg_pid = int(pid_file.read_text(encoding="utf-8").strip())
    try:
        os.kill(bg_pid, 0)
    finally:
        with suppress(ProcessLookupError):
            os.kill(bg_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_bash_detach_preserves_bytes_without_loss_or_duplication(
    tmp_path: Path,
) -> None:
    manager = LocalJobManager(tmp_path)
    detach_event = asyncio.Event()

    async def on_update(text: str, _meta: dict | None) -> None:
        if "PART-1" in text:
            detach_event.set()

    async def adopt(proc: asyncio.subprocess.Process, cmd: str, initial: bytes):
        return await manager.adopt(proc, cmd, owner_id="s1", initial_output=initial)

    ctx = ToolContext(
        tool_call_id="c-detach",
        on_update=on_update,
        cancel_event=asyncio.Event(),
    )
    detach = BashDetach(event=detach_event, adopt=adopt)
    try:
        out = await bash_tool(
            BashInput(cmd="echo PART-1; sleep 0.15; echo PART-2", timeout_seconds=5.0),
            ctx,
            detach=detach,
        )
        assert out.metadata["background"] is True
        job_id = out.metadata["job_id"]
        done = await manager.wait(job_id, timeout_seconds=5.0)
        assert done.status is JobStatus.EXITED
        chunk = await manager.read_output(job_id)
        assert chunk.content.count("PART-1") == 1
        assert chunk.content.count("PART-2") == 1
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_bash_detach_job_limit_resumes_foreground_without_duplication() -> None:
    detach_event = asyncio.Event()
    adopt_attempts = 0

    async def on_update(text: str, _meta: dict | None) -> None:
        if "STEP-1" in text:
            detach_event.set()

    async def reject_adopt(
        _proc: asyncio.subprocess.Process, _cmd: str, _initial: bytes
    ) -> SimpleNamespace:
        nonlocal adopt_attempts
        adopt_attempts += 1
        raise JobLimitError("limit reached")

    ctx = ToolContext(
        tool_call_id="c-limit",
        on_update=on_update,
        cancel_event=asyncio.Event(),
    )
    out = await bash_tool(
        BashInput(cmd="echo STEP-1; sleep 0.05; echo STEP-2", timeout_seconds=5.0),
        ctx,
        detach=BashDetach(event=detach_event, adopt=reject_adopt),
    )

    assert adopt_attempts == 1
    assert out.metadata["exit_code"] == 0
    assert out.content.count("STEP-1") == 1
    assert out.content.count("STEP-2") == 1


@pytest.mark.asyncio
async def test_bash_timeout_populates_partial_output_without_exit_code() -> None:
    cmd = "printf 'partial-out\\n'; printf 'partial-err\\n' >&2; sleep 10"
    with pytest.raises(ToolTimeoutError, match="timed out") as exc_info:
        await bash_tool(BashInput(cmd=cmd, timeout_seconds=1.0))

    err = exc_info.value
    assert err.partial_output is not None
    assert "partial-out\n" in err.partial_output
    assert "stderr:\npartial-err\n" in err.partial_output
    assert "exit code" not in err.partial_output
    assert "exit_code" not in err.metadata


@pytest.mark.asyncio
async def test_bash_timeout_with_no_output_sets_partial_output_none() -> None:
    with pytest.raises(ToolTimeoutError, match="timed out") as exc_info:
        await bash_tool(BashInput(cmd="sleep 10", timeout_seconds=0.1))

    assert exc_info.value.partial_output is None
    assert "exit_code" not in exc_info.value.metadata


@pytest.mark.asyncio
async def test_bash_slow_on_update_preserves_full_32k_and_200k_output() -> None:
    async def slow_update(_text: str, _meta: dict | None) -> None:
        await asyncio.sleep(0.22)

    for width, expected_len in ((32_768, 32_771), (200_001, 200_004)):
        ctx = ToolContext(
            tool_call_id=f"slow-{width}",
            on_update=slow_update,
            cancel_event=asyncio.Event(),
        )
        result = await bash_tool(
            BashInput(cmd=f"printf '%0{width}dEND' 1", timeout_seconds=3.0),
            ctx,
        )
        assert result.metadata["exit_code"] == 0
        assert len(result.content) == expected_len
        assert result.content.endswith("END")


@pytest.mark.asyncio
async def test_bash_bg_child_with_slow_on_update_returns_quickly(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "bg_slow.pid"

    async def slow_update(_text: str, _meta: dict | None) -> None:
        await asyncio.sleep(0.22)

    ctx = ToolContext(
        tool_call_id="slow-bg",
        on_update=slow_update,
        cancel_event=asyncio.Event(),
    )
    cmd = f"echo a; sleep 8 & echo $! > {shlex.quote(str(pid_file))}; echo b"
    started = time.monotonic()
    result = await bash_tool(BashInput(cmd=cmd, timeout_seconds=5.0), ctx)
    elapsed = time.monotonic() - started

    assert result.metadata["exit_code"] == 0
    assert "a\n" in result.content
    assert "b\n" in result.content
    assert elapsed <= 0.5

    bg_pid = int(pid_file.read_text(encoding="utf-8").strip())
    with suppress(ProcessLookupError):
        os.kill(bg_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_bash_post_exit_drain_crossing_timeout_does_not_timeout_or_killpg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shell exits well before the 1 s timeout; the drain ends well after it.
    monkeypatch.setattr("sake.capability.tools.bash._POST_EXIT_DRAIN_IDLE_SECONDS", 1.5)
    monkeypatch.setattr("sake.capability.tools.bash._POST_EXIT_DRAIN_MAX_SECONDS", 1.5)
    pid_file = tmp_path / "post_exit_bg.pid"
    cmd = (
        f"sleep 0.16; sleep 30 & echo $! > {shlex.quote(str(pid_file))}; "
        "printf OK; exit 0"
    )
    result = await bash_tool(BashInput(cmd=cmd, timeout_seconds=1.0))

    assert result.metadata["exit_code"] == 0
    assert "OK" in result.content
    bg_pid = int(pid_file.read_text(encoding="utf-8").strip())
    try:
        os.kill(bg_pid, 0)
    finally:
        with suppress(ProcessLookupError):
            os.kill(bg_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_bash_timeout_bounds_partial_output_under_high_volume_stream() -> None:
    started = time.monotonic()
    with pytest.raises(ToolTimeoutError, match="timed out") as exc_info:
        await bash_tool(
            BashInput(cmd="yes 'some log line key=value'", timeout_seconds=1.0)
        )
    elapsed = time.monotonic() - started

    err = exc_info.value
    assert elapsed < 4.0
    assert err.partial_output is not None
    assert len(err.partial_output) <= 300_000
    assert "some log line key=value" in err.partial_output


@pytest.mark.asyncio
async def test_read_truncation_appends_continuation_hint_and_resumes_cleanly(
    tmp_path: Path,
) -> None:
    path = tmp_path / "lines.txt"
    lines = [f"line{i:02d}\n" for i in range(1, 31)]
    path.write_text("".join(lines), encoding="utf-8")

    first = await read_tool(ReadInput(path=str(path), max_bytes=130))
    assert first.metadata["truncated"] is True
    assert len(first.content.encode("utf-8")) <= 130
    assert first.metadata["bytes"] == len(first.content.encode("utf-8"))
    next_line = first.metadata["next_start_line"]
    assert isinstance(next_line, int)
    assert next_line > 1
    assert f"showing through line {next_line - 1} of 30" in first.content
    assert f"start_line={next_line}" in first.content
    body_before_hint = first.content.split("[truncated", 1)[0]
    assert body_before_hint == "".join(lines[: next_line - 1])

    rest = await read_tool(
        ReadInput(path=str(path), start_line=next_line, max_bytes=1000)
    )
    assert rest.metadata["truncated"] is False
    assert rest.content == "".join(lines[next_line - 1 :])

    tiny = await read_tool(ReadInput(path=str(path), max_bytes=13))
    assert tiny.metadata["truncated"] is True
    assert len(tiny.content.encode("utf-8")) <= 13
    assert tiny.metadata["next_start_line"] == 2


@pytest.mark.asyncio
async def test_read_truncation_within_single_long_line_hints_without_looping(
    tmp_path: Path,
) -> None:
    multi = tmp_path / "long_first.txt"
    multi.write_text("a" * 200 + "\nsecond\n", encoding="utf-8")
    out_multi = await read_tool(ReadInput(path=str(multi), max_bytes=60))
    assert out_multi.metadata["truncated"] is True
    assert len(out_multi.content.encode("utf-8")) <= 60
    assert out_multi.metadata["next_start_line"] == 2
    assert "start_line=2" in out_multi.content
    assert "max_bytes" in out_multi.content

    single = tmp_path / "single_line.txt"
    single.write_text("b" * 200, encoding="utf-8")
    out_single = await read_tool(ReadInput(path=str(single), max_bytes=50))
    assert out_single.metadata["truncated"] is True
    assert len(out_single.content.encode("utf-8")) <= 50
    assert "next_start_line" not in out_single.metadata
    assert "max_bytes" in out_single.content
    assert "start_line=" not in out_single.content


@pytest.mark.asyncio
async def test_read_default_max_bytes_paginates_3000_lines_without_pipeline_spill(
    tmp_path: Path,
) -> None:
    target = tmp_path / "big.txt"
    expected_lines = [f"{i:09d}\n" for i in range(1, 3001)]
    target.write_text("".join(expected_lines), encoding="utf-8")

    session = RuntimeSession.create(tmp_path, tools=create_core_registry(tmp_path))
    collected: list[str] = []
    start_line: int | None = None
    pages = 0

    while True:
        pages += 1
        assert pages <= 10
        args: dict[str, object] = {"path": str(target)}
        if start_line is not None:
            args["start_line"] = start_line
        call = ChatCompletionMessageToolCall(
            id=f"read-page-{pages}",
            type="function",
            function=Function(name="read", arguments=json.dumps(args)),
        )
        batch = await session.execute_tool_calls([call])
        result = batch.results[0]
        assert result.status == "ok"
        assert len(result.content.encode("utf-8")) <= 20_000
        assert not result.metadata.get("spilled")
        assert "artifact_path" not in result.metadata
        assert "output truncated to" not in result.content

        body = result.content.split("[truncated", 1)[0]
        collected.extend(body.splitlines(keepends=True))
        if not result.metadata.get("truncated"):
            break
        next_start = result.metadata.get("next_start_line")
        assert isinstance(next_start, int)
        start_line = next_start

    assert collected == expected_lines
    sake_dir = tmp_path / ".sake"
    artifacts = (
        [p for p in sake_dir.rglob("*") if p.is_file()] if sake_dir.exists() else []
    )
    assert artifacts == []


@pytest.mark.asyncio
async def test_edit_preserves_crlf_and_bom_across_operations(tmp_path: Path) -> None:
    path = tmp_path / "win.txt"
    bom = b"\xef\xbb\xbf"
    path.write_bytes(bom + b"alpha\r\nbeta\r\ngamma\r\ndelta\r\n")

    await edit_tool(EditInput(path=str(path), old="alpha", new="ALPHA"))
    assert path.read_bytes() == bom + b"ALPHA\r\nbeta\r\ngamma\r\ndelta\r\n"

    await edit_tool(
        EditInput(path=str(path), old="beta\ngamma", new="BETA\nGAMMA1\nGAMMA2")
    )
    assert path.read_bytes() == bom + b"ALPHA\r\nBETA\r\nGAMMA1\r\nGAMMA2\r\ndelta\r\n"

    await edit_tool(
        EditInput(path=str(path), insert_before="ALPHA", content="HEADER\n")
    )
    assert (
        path.read_bytes()
        == bom + b"HEADER\r\nALPHA\r\nBETA\r\nGAMMA1\r\nGAMMA2\r\ndelta\r\n"
    )

    patch = "@@ -1,3 +1,3 @@\n HEADER\n-ALPHA\n+ALPHA2\n BETA\n"
    await edit_tool(EditInput(path=str(path), patch=patch))
    assert (
        path.read_bytes()
        == bom + b"HEADER\r\nALPHA2\r\nBETA\r\nGAMMA1\r\nGAMMA2\r\ndelta\r\n"
    )


@pytest.mark.asyncio
async def test_edit_keeps_lf_files_as_lf_without_bom(tmp_path: Path) -> None:
    path = tmp_path / "unix.txt"
    path.write_bytes(b"one\ntwo\nthree\n")

    await edit_tool(EditInput(path=str(path), old="two", new="TWO"))
    assert path.read_bytes() == b"one\nTWO\nthree\n"

    await edit_tool(EditInput(path=str(path), old="one\nTWO", new="ONE\r\nTWO2"))
    assert path.read_bytes() == b"ONE\nTWO2\nthree\n"


@pytest.mark.asyncio
async def test_edit_unified_lf_view_protects_crlf_atoms_ambiguity_bom_and_line_splits(
    tmp_path: Path,
) -> None:
    crlf_replace = tmp_path / "crlf_replace.txt"
    crlf_replace.write_bytes(b"a\r\nb\r\n")
    await edit_tool(EditInput(path=str(crlf_replace), old="\nb", new="\nB"))
    assert crlf_replace.read_bytes() == b"a\r\nB\r\n"

    crlf_insert = tmp_path / "crlf_insert.txt"
    crlf_insert.write_bytes(b"a\r\nb\r\n")
    await edit_tool(EditInput(path=str(crlf_insert), insert_before="\nb", content="X"))
    assert crlf_insert.read_bytes() == b"aX\r\nb\r\n"

    mixed = tmp_path / "mixed.txt"
    mixed_raw = b"a\r\nb\r\na\nb\n"
    mixed.write_bytes(mixed_raw)
    with pytest.raises(ToolExecutionError, match="ambiguous"):
        await edit_tool(EditInput(path=str(mixed), old="a\nb", new="X"))
    assert mixed.read_bytes() == mixed_raw
    with pytest.raises(ToolExecutionError, match="ambiguous"):
        await edit_tool(EditInput(path=str(mixed), insert_before="a\nb", content="X"))
    assert mixed.read_bytes() == mixed_raw
    await edit_tool(
        EditInput(path=str(mixed), old="a\nb", new="A\nB", start_line=1, end_line=2)
    )
    assert mixed.read_bytes() == b"A\r\nB\r\na\nb\n"

    bom = b"\xef\xbb\xbf"
    bom_file = tmp_path / "bom_roundtrip.txt"
    bom_file.write_bytes(bom + b"A\r\nB")
    seen = await read_tool(ReadInput(path=str(bom_file)))
    assert seen.content == "A\nB"
    await edit_tool(EditInput(path=str(bom_file), old=seen.content, new="A\nC"))
    assert bom_file.read_bytes() == bom + b"A\r\nC"
    await edit_tool(EditInput(path=str(bom_file), old="\ufeffA\nC", new="\ufeffA\nD"))
    assert bom_file.read_bytes() == bom + b"A\r\nD"

    formfeed = tmp_path / "formfeed.txt"
    formfeed.write_bytes("line1\x0ctail1\nline2\u2028tail2\nline3\n".encode("utf-8"))
    read_line2 = await read_tool(
        ReadInput(path=str(formfeed), start_line=2, end_line=2)
    )
    assert read_line2.content == "line2\u2028tail2\n"
    await edit_tool(
        EditInput(
            path=str(formfeed),
            old="line2",
            new="LINE2",
            start_line=2,
            end_line=2,
        )
    )
    assert formfeed.read_bytes() == "line1\x0ctail1\nLINE2\u2028tail2\nline3\n".encode(
        "utf-8"
    )


@pytest.mark.asyncio
async def test_edit_unified_patch_handles_no_trailing_newline_markers(
    tmp_path: Path,
) -> None:
    lf_no_nl = tmp_path / "lf_no_nl.txt"
    lf_no_nl.write_bytes(b"a\nb")
    await edit_tool(
        EditInput(
            path=str(lf_no_nl),
            patch="@@ -1,2 +1,3 @@\n a\n b\n+c\n\\ No newline at end of file",
        )
    )
    assert lf_no_nl.read_bytes() == b"a\nb\nc"

    lf_add_nl = tmp_path / "lf_add_nl.txt"
    lf_add_nl.write_bytes(b"a\nb")
    await edit_tool(
        EditInput(
            path=str(lf_add_nl),
            patch="@@ -1,2 +1,3 @@\n a\n b\n+c",
        )
    )
    assert lf_add_nl.read_bytes() == b"a\nb\nc\n"

    crlf_no_nl = tmp_path / "crlf_no_nl.txt"
    crlf_no_nl.write_bytes(b"a\r\nb")
    await edit_tool(
        EditInput(
            path=str(crlf_no_nl),
            patch="@@ -1,2 +1,3 @@\n a\n b\n+c\n\\ No newline at end of file",
        )
    )
    assert crlf_no_nl.read_bytes() == b"a\r\nb\r\nc"

    add_eof_nl = tmp_path / "single_no_nl.txt"
    add_eof_nl.write_bytes(b"a")
    await edit_tool(
        EditInput(
            path=str(add_eof_nl),
            patch="@@ -1,1 +1,1 @@\n-a\n\\ No newline at end of file\n+a",
        )
    )
    assert add_eof_nl.read_bytes() == b"a\n"

    del_last = tmp_path / "crlf_del_last.txt"
    del_last.write_bytes(b"a\r\nb")
    await edit_tool(
        EditInput(
            path=str(del_last),
            patch="@@ -1,2 +1,1 @@\n a\n-b\n\\ No newline at end of file",
        )
    )
    assert del_last.read_bytes() == b"a\r\n"

    offset_hunk = tmp_path / "offset_hunk.txt"
    offset_hunk.write_bytes(b"a\nb")
    await edit_tool(
        EditInput(
            path=str(offset_hunk),
            patch="@@ -2,1 +2,2 @@\n b\n+c\n\\ No newline at end of file",
        )
    )
    assert offset_hunk.read_bytes() == b"a\nb\nc"


@pytest.mark.asyncio
async def test_write_exclusive_rejects_existing_dir_dangling_symlink_and_races(
    tmp_path: Path,
) -> None:
    existing_dir = tmp_path / "dir_target"
    existing_dir.mkdir()
    with pytest.raises(ToolExecutionError, match="refusing to overwrite existing file"):
        await write_tool(WriteInput(path=str(existing_dir), content="x"))

    missing_target = tmp_path / "nowhere.txt"
    dangling = tmp_path / "dangling_link"
    dangling.symlink_to(missing_target)
    with pytest.raises(ToolExecutionError, match="refusing to overwrite existing file"):
        await write_tool(WriteInput(path=str(dangling), content="x"))
    assert not missing_target.exists()

    no_parent = tmp_path / "absent" / "file.txt"
    with pytest.raises(ToolExecutionError, match="parent directory does not exist"):
        await write_tool(
            WriteInput(path=str(no_parent), content="x", create_parent_dirs=False)
        )

    race_target = tmp_path / "race.txt"
    workers = 8
    barrier = threading.Barrier(workers)

    def _attempt(idx: int) -> tuple[str, ToolOutput | ToolExecutionError]:
        payload = f"writer-{idx}"
        barrier.wait()
        try:
            out = asyncio.run(
                write_tool(WriteInput(path=str(race_target), content=payload))
            )
            return payload, out
        except ToolExecutionError as exc:
            return payload, exc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_attempt, range(workers)))

    successes = [
        (payload, res) for payload, res in outcomes if isinstance(res, ToolOutput)
    ]
    failures = [res for _, res in outcomes if isinstance(res, ToolExecutionError)]
    assert len(successes) == 1
    assert len(failures) == workers - 1
    assert all("refusing to overwrite existing file" in str(err) for err in failures)
    winner_payload, _ = successes[0]
    assert race_target.read_text(encoding="utf-8") == winner_payload


@pytest.mark.asyncio
async def test_bash_large_4_5mib_output_spills_losslessly_with_middle_intact(
    tmp_path: Path,
) -> None:
    session = RuntimeSession.create(tmp_path, tools=create_core_registry(tmp_path))
    cmd = (
        "python3 -c 'import sys; "
        'sys.stdout.write("X" * 2_250_000 + "MIDDLE" + "Y" * 2_250_000)\''
    )
    call = ChatCompletionMessageToolCall(
        id="bash-big",
        type="function",
        function=Function(name="bash", arguments=json.dumps({"cmd": cmd})),
    )
    batch = await session.execute_tool_calls([call])
    result = batch.results[0]

    assert result.status == ToolExecutionStatus.OK.value
    assert "capture_truncated" not in result.metadata
    assert result.metadata["full_bytes"] == 4_500_006
    artifact = Path(result.metadata["artifact_path"])
    saved = artifact.read_text(encoding="utf-8")
    assert len(saved) == 4_500_006
    assert "MIDDLE" in saved


@pytest.mark.asyncio
async def test_bounded_stream_buffer_and_bash_mark_capture_truncation(
    tmp_path: Path,
) -> None:
    from sake.capability.tools.subprocess_io import BoundedStreamBuffer

    bounded = BoundedStreamBuffer(max_bytes=1024)
    bounded.append(b"A" * 4096)
    assert bounded.total_bytes == 4096
    assert bounded.omitted_bytes == 3072
    assert bounded.truncated is True

    lossless = BoundedStreamBuffer(max_bytes=None)
    lossless.append(b"B" * 4096)
    assert lossless.total_bytes == 4096
    assert lossless.omitted_bytes == 0
    assert lossless.truncated is False
    assert lossless.to_bytes() == b"B" * 4096

    out = await bash_tool(
        BashInput(
            cmd="python3 -c 'import sys; sys.stdout.write(\"Z\" * 8192)'",
            cwd=str(tmp_path),
        ),
        max_capture_bytes=1024,
    )
    assert out.metadata["capture_truncated"] is True
    assert out.metadata["raw_total_bytes"] == 8192
    assert out.metadata["capture_omitted_bytes"] > 0
    assert out.content.startswith(
        "[capture cap reached: retained head+tail of 8192 bytes;"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("requested_max_bytes", [30_000, 60_000])
async def test_read_large_max_bytes_clamps_and_paginates_5000_lines_without_spill(
    tmp_path: Path,
    requested_max_bytes: int,
) -> None:
    target = tmp_path / "five_thousand.txt"
    expected_lines = [f"{i:09d}\n" for i in range(1, 5001)]
    target.write_text("".join(expected_lines), encoding="utf-8")

    session = RuntimeSession.create(tmp_path, tools=create_core_registry(tmp_path))
    collected: list[str] = []
    start_line: int | None = None
    pages = 0

    while True:
        pages += 1
        args: dict[str, object] = {
            "path": "five_thousand.txt",
            "max_bytes": requested_max_bytes,
        }
        if start_line is not None:
            args["start_line"] = start_line
        call = ChatCompletionMessageToolCall(
            id=f"read-p{pages}",
            type="function",
            function=Function(name="read", arguments=json.dumps(args)),
        )
        batch = await session.execute_tool_calls([call])
        res = batch.results[0]
        assert res.status == ToolExecutionStatus.OK.value
        assert "artifact_path" not in res.metadata
        assert len(res.content.encode("utf-8")) <= 20_000
        body = res.content.split("[truncated", 1)[0]
        collected.extend(body.splitlines(keepends=True))
        if not res.metadata.get("truncated"):
            break
        next_line = res.metadata.get("next_start_line")
        assert isinstance(next_line, int)
        start_line = next_line
        assert pages < 20

    assert collected == expected_lines
    assert not (tmp_path / ".sake" / "artifacts").exists()


@pytest.mark.asyncio
async def test_read_single_long_line_at_cap_suggests_bash_instead_of_higher_max_bytes(
    tmp_path: Path,
) -> None:
    from sake.capability.tools import create_coding_tools

    target = tmp_path / "huge_line.txt"
    target.write_text("x" * 25_000 + "\nsecond\n", encoding="utf-8")

    registry = create_coding_tools(tmp_path)
    out = await registry.get("read").handler(
        ReadInput(path=str(target), max_bytes=60_000)
    )
    assert out.metadata["truncated"] is True
    assert len(out.content.encode("utf-8")) <= 20_000
    assert "use bash" in out.content
    assert "increase max_bytes" not in out.content


@pytest.mark.asyncio
async def test_nested_read_returns_full_large_file_without_20kb_clamp(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime import RuntimeConfig
    from sake.agent.runtime.executor import ToolExecutor
    from sake.agent.runtime.tape import InMemoryTape
    from sake.capability.tools import create_coding_tools

    expected = ("line-payload-0123456789\n" * 4_600) + "TAIL_END_110K\n"
    assert len(expected.encode("utf-8")) > 110_000
    target = tmp_path / "large_110k.txt"
    target.write_text(expected, encoding="utf-8")

    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        create_coding_tools(tmp_path),
        InMemoryTape(),
    )
    res = await executor.dispatch_nested(
        "read",
        {"path": "large_110k.txt", "max_bytes": 200_000},
        parent_call_id="p-read-110k",
        seq=1,
    )
    assert res.status == ToolExecutionStatus.OK.value
    assert res.metadata.get("truncated") is False
    assert res.content == expected


@pytest.mark.asyncio
async def test_evolve_sandbox_lab_updates_file_over_20kb(tmp_path: Path) -> None:
    from sake.capability.tools import LocalOperations
    from sake.evolve.models import FilePatch
    from sake.evolve.sandbox_lab import _apply_patch

    target = tmp_path / "large_target.py"
    original = ("# line\n" * 4_000) + "VALUE = 1\n"
    assert len(original.encode("utf-8")) > 20_000
    target.write_text(original, encoding="utf-8")

    updated = original.replace("VALUE = 1\n", "VALUE = 2\n")
    await _apply_patch(
        LocalOperations(tmp_path),
        FilePatch(rel_path="large_target.py", operation="update", content=updated),
    )
    assert target.read_text(encoding="utf-8") == updated


@pytest.mark.asyncio
async def test_edit_patch_zero_context_pure_insert_hunks(tmp_path: Path) -> None:
    after_first = tmp_path / "after_first.txt"
    after_first.write_text("a\nb\n", encoding="utf-8")
    await edit_tool(EditInput(path=str(after_first), patch="@@ -1,0 +2 @@\n+X\n"))
    assert after_first.read_text(encoding="utf-8") == "a\nX\nb\n"

    at_top = tmp_path / "at_top.txt"
    at_top.write_text("a\nb\n", encoding="utf-8")
    await edit_tool(EditInput(path=str(at_top), patch="@@ -0,0 +1 @@\n+X\n"))
    assert at_top.read_text(encoding="utf-8") == "X\na\nb\n"


@pytest.mark.asyncio
async def test_bash_update_callback_error_during_cancel_still_reaps_process(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "should_not_exist.txt"
    callback_started = asyncio.Event()

    async def exploding_update(
        _text: str, _meta: dict[str, object] | None = None
    ) -> None:
        callback_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            raise RuntimeError("callback cleanup failed") from exc

    ctx = ToolContext(
        tool_call_id="c-reap",
        on_update=exploding_update,
        cancel_event=asyncio.Event(),
        timeout_seconds=0.6,
    )
    cmd = f"printf 'tick\\n'; sleep 1.2; touch '{marker}'"
    with pytest.raises(RuntimeError, match="callback cleanup failed"):
        await bash_tool(
            BashInput(cmd=cmd, cwd=str(tmp_path), timeout_seconds=0.6),
            ctx,
        )

    assert callback_started.is_set()
    await asyncio.sleep(1.0)
    assert not marker.exists()
