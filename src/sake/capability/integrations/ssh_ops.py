"""Remote SSH backend implementing the core ``Operations`` protocol."""

from __future__ import annotations

import asyncio
import codecs
import math
import os
import posixpath
import re
import shlex
import signal
import time
from contextlib import suppress
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sake.agent.tools.types import (
    ToolContext,
    ToolExecutionError,
    ToolOutput,
    ToolTimeoutError,
    ToolUpdateCallback,
)
from sake.capability.tools.bash import _format_bash_content
from sake.capability.tools.io import _apply_exact_edit, _apply_unified_patch
from sake.capability.tools.schemas import BashInput, EditInput, ReadInput, WriteInput
from sake.capability.tools.utils import cap_text, coerce_input

_BAD_TOKEN = re.compile(r"^$|^-|[\s\x00]")


def _norm_abs(path: str) -> str:
    if "\x00" in path or not path.startswith("/"):
        raise ValueError(f"remote_workspace must be an absolute POSIX path: {path!r}")
    norm = posixpath.normpath(path)
    return norm[1:] if norm.startswith("//") and not norm.startswith("///") else norm


class SshTargetConfig(BaseModel):
    """Immutable SSH connection and workspace target."""

    model_config = ConfigDict(frozen=True)

    host: str
    user: str | None = None
    port: int = Field(default=22, ge=1, le=65535)
    remote_workspace: str
    identity_file: str | None = None
    extra_ssh_args: tuple[str, ...] = ()
    ssh_binary: str = "ssh"
    connect_timeout_seconds: float = Field(default=15.0, gt=0)
    command_timeout_seconds: float = Field(default=120.0, gt=0)
    control_persist_seconds: int = Field(default=60, ge=0)
    control_path: str | None = None
    strict_host_key_checking: Literal["yes", "accept-new", "no"] = "yes"

    @field_validator("remote_workspace")
    @classmethod
    def _validate_workspace(cls, value: str) -> str:
        return _norm_abs(value)

    @model_validator(mode="after")
    def _validate_fields(self) -> SshTargetConfig:
        if _BAD_TOKEN.search(self.host):
            raise ValueError(f"invalid SSH host: {self.host!r}")
        if self.user is not None and (_BAD_TOKEN.search(self.user) or "@" in self.user):
            raise ValueError(f"invalid SSH user: {self.user!r}")
        for opt in (self.ssh_binary, self.identity_file, self.control_path):
            if opt is not None and (not opt.strip() or "\x00" in opt):
                raise ValueError("SSH binary/path option must not be blank")
        if any("\x00" in arg for arg in self.extra_ssh_args):
            raise ValueError("extra_ssh_args must not contain null bytes")
        return self


class SshExecResult(NamedTuple):
    """Result of one remote SSH command."""

    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    cwd: str


class SshOperations:
    """Remote SSH implementation of the core ``Operations`` protocol."""

    def __init__(self, config: SshTargetConfig) -> None:
        self.config = config
        self._workspace = config.remote_workspace
        self._dest = f"{config.user}@{config.host}" if config.user else config.host

    async def __aenter__(self) -> SshOperations:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    def resolve_remote_path(self, path: str) -> str:
        """Resolve ``path`` strictly inside ``remote_workspace``."""
        if "\x00" in path:
            raise ToolExecutionError("path contains null byte", metadata={"path": path})
        root = self._workspace
        norm = _norm_abs(path if path.startswith("/") else posixpath.join(root, path))
        if root != "/" and norm != root and not norm.startswith(f"{root}/"):
            raise ToolExecutionError(
                f"path escapes remote workspace {root}: {path}",
                metadata={"path": path, "remote_workspace": root},
            )
        return norm

    def build_ssh_argv(self, remote_cmd: str) -> list[str]:
        """Build the full ``ssh`` subprocess argv for ``remote_cmd``."""
        c = self.config
        opts = [
            "BatchMode=yes",
            f"ConnectTimeout={max(1, math.ceil(c.connect_timeout_seconds))}",
            f"StrictHostKeyChecking={c.strict_host_key_checking}",
        ]
        if c.control_path is not None:
            persist = str(c.control_persist_seconds or "no")
            opts += [
                "ControlMaster=auto",
                f"ControlPath={c.control_path}",
                f"ControlPersist={persist}",
            ]
        argv = [c.ssh_binary, "-p", str(c.port)]
        for opt in opts:
            argv += ["-o", opt]
        if c.identity_file is not None:
            argv += ["-i", c.identity_file]
        return [*argv, *c.extra_ssh_args, self._dest, remote_cmd]

    async def exec(
        self,
        cmd: str,
        *,
        cwd: str | None = None,
        timeout_seconds: float | None = None,
        on_update: ToolUpdateCallback | None = None,
        cancel_event: asyncio.Event | None = None,
        stdin_bytes: bytes | None = None,
    ) -> SshExecResult:
        """Run ``cmd`` remotely inside ``cwd``."""
        target = self.resolve_remote_path(cwd) if cwd else self._workspace
        remote = f"cd -- {shlex.quote(target)} || exit $?\n{cmd}"
        return await self._run(
            remote,
            cwd=target,
            timeout=timeout_seconds,
            on_update=on_update,
            cancel_event=cancel_event,
            stdin_bytes=stdin_bytes,
            label=cmd,
        )

    async def read_file(self, path: str) -> str:
        """Read UTF-8 text from a file inside ``remote_workspace``."""
        p = self.resolve_remote_path(path)
        q = shlex.quote(p)
        cmd = f"[ -e {q} ] || exit 44; [ -f {q} ] || exit 45; cat -- {q}"
        res = await self._run(cmd, cwd=self._workspace, label=f"read_file {p}")
        _check_exit(res, p, "file")
        return res.stdout

    async def write_file(
        self,
        path: str,
        content: str,
        *,
        create_parent_dirs: bool = True,
        overwrite: bool = False,
    ) -> int:
        """Write UTF-8 text to a file inside ``remote_workspace``."""
        p = self.resolve_remote_path(path)
        q, qp = shlex.quote(p), shlex.quote(posixpath.dirname(p))
        pre = "" if overwrite else f"[ ! -e {q} ] || exit 46; "
        mk = (
            f"mkdir -p -- {qp} && "
            if create_parent_dirs
            else f"[ -d {qp} ] || exit 47; "
        )
        payload = content.encode("utf-8")
        res = await self._run(
            f"{pre}{mk}cat > {q}",
            cwd=self._workspace,
            stdin_bytes=payload,
            label=f"write_file {p}",
        )
        _check_exit(res, p, "file")
        return len(payload)

    async def list_dir(self, path: str = ".") -> list[str]:
        """List formatted entries inside a remote directory."""
        p = self.resolve_remote_path(path)
        q = shlex.quote(p)
        cmd = (
            f"[ -e {q} ] || exit 44; [ -d {q} ] || exit 45; cd -- {q} || exit $?; "
            'for n in .* *; do case "$n" in .|..) continue;; esac; '
            '[ -e "$n" ] || [ -L "$n" ] || continue; '
            'if [ -d "$n" ]; then printf \'dir\\t-\\t%s\\n\' "$n"; '
            'else s=$(wc -c < "$n" 2>/dev/null | tr -d "[:space:]"); '
            'printf \'file\\t%s\\t%s\\n\' "${s:-0}" "$n"; fi; done'
        )
        res = await self._run(cmd, cwd=self._workspace, label=f"list_dir {p}")
        _check_exit(res, p, "directory")
        rows = [ln.split("\t", 2) for ln in res.stdout.splitlines() if ln]
        return [
            f"dir\t{n}" if k == "dir" else f"file\t{n} {s}B"
            for k, s, n in sorted(rows, key=lambda r: r[2])
        ]

    async def read(self, input_data: BaseModel) -> ToolOutput:
        """Read remote file text, directory listing, or image metadata."""
        data = coerce_input(input_data, ReadInput)
        p = self.resolve_remote_path(data.path)
        if data.mode == "directory":
            entries = await self.list_dir(p)
            text, trunc = cap_text("\n".join(entries), data.max_bytes)
            return ToolOutput(
                content=text,
                metadata={"path": p, "entries": len(entries), "truncated": trunc},
            )
        if data.mode == "image":
            q = shlex.quote(p)
            res = await self._run(
                f"[ -e {q} ] || exit 44; wc -c < {q}", cwd=self._workspace
            )
            _check_exit(res, p, "image")
            return ToolOutput(
                content=f"image metadata for {p}",
                metadata={"path": p, "bytes": int(res.stdout.strip() or "0")},
            )
        lines = (await self.read_file(p)).splitlines(keepends=True)
        lo = 0 if data.start_line is None else data.start_line - 1
        hi = len(lines) if data.end_line is None else data.end_line
        text, trunc = cap_text("".join(lines[lo:hi]), data.max_bytes)
        meta = {
            "path": p,
            "start_line": data.start_line,
            "end_line": data.end_line,
            "truncated": trunc,
            "bytes": len(text.encode("utf-8")),
        }
        return ToolOutput(content=text, metadata=meta)

    async def write(self, input_data: BaseModel) -> ToolOutput:
        """Create a new remote file without overwriting existing paths."""
        data = coerce_input(input_data, WriteInput)
        p = self.resolve_remote_path(data.path)
        n = await self.write_file(
            p, data.content, create_parent_dirs=data.create_parent_dirs
        )
        return ToolOutput(content=f"wrote {p}", metadata={"path": p, "bytes": n})

    async def edit(self, input_data: BaseModel) -> ToolOutput:
        """Apply one exact replacement, insertion, or unified patch remotely."""
        data = coerce_input(input_data, EditInput)
        p = self.resolve_remote_path(data.path)
        original = await self.read_file(p)
        scoped = data.model_copy(update={"path": p})
        updated, op = (
            (_apply_unified_patch(original, scoped.patch), "patch")
            if scoped.patch is not None
            else _apply_exact_edit(original, scoped)
        )
        if updated == original:
            raise ToolExecutionError(
                "edit produced no changes", metadata={"path": p, "operation": op}
            )
        n = await self.write_file(p, updated, create_parent_dirs=False, overwrite=True)
        return ToolOutput(
            content=f"edited {p}", metadata={"path": p, "operation": op, "bytes": n}
        )

    async def bash(
        self, input_data: BaseModel, context: ToolContext | None = None
    ) -> ToolOutput:
        """Run a remote shell command with streaming updates and timeout control."""
        data = coerce_input(input_data, BashInput)
        res = await self.exec(
            data.cmd,
            cwd=data.cwd,
            timeout_seconds=min(
                data.timeout_seconds, self.config.command_timeout_seconds
            ),
            on_update=context.on_update if context is not None else None,
            cancel_event=context.cancel_event if context is not None else None,
        )
        meta = {
            "cmd": data.cmd,
            "cwd": res.cwd,
            "exit_code": res.exit_code,
            "duration_seconds": res.duration_seconds,
            "stdout": cap_text(res.stdout, data.max_output_bytes)[0],
            "stderr": cap_text(res.stderr, data.max_output_bytes)[0],
        }
        return ToolOutput(
            content=_format_bash_content(res.stdout, res.stderr, res.exit_code),
            metadata=meta,
        )

    async def aclose(self) -> None:
        """Close the ControlMaster connection when ``control_path`` is set."""
        c = self.config
        if c.control_path is None:
            return
        argv = [
            c.ssh_binary,
            "-O",
            "exit",
            "-p",
            str(c.port),
            "-o",
            "BatchMode=yes",
            "-o",
            f"ControlPath={c.control_path}",
            self._dest,
        ]
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            await asyncio.wait_for(
                proc.communicate(), timeout=c.connect_timeout_seconds
            )
        except TimeoutError:
            if proc is not None:
                await _kill_and_reap(proc)
        except OSError:
            return
        except asyncio.CancelledError:
            if proc is not None:
                await _kill_and_reap(proc)
            raise

    async def _run(
        self,
        remote_cmd: str,
        *,
        cwd: str,
        timeout: float | None = None,
        on_update: ToolUpdateCallback | None = None,
        cancel_event: asyncio.Event | None = None,
        stdin_bytes: bytes | None = None,
        label: str | None = None,
    ) -> SshExecResult:
        started = time.monotonic()
        limit = self.config.command_timeout_seconds if timeout is None else timeout
        meta: dict[str, Any] = {"cmd": label or remote_cmd, "cwd": cwd}
        if cancel_event is not None and cancel_event.is_set():
            raise ToolExecutionError(
                "command cancelled", metadata={**meta, "cancelled": True}
            )
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.build_ssh_argv(remote_cmd),
                stdin=asyncio.subprocess.PIPE
                if stdin_bytes is not None
                else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise ToolExecutionError(
                f"failed to launch {self.config.ssh_binary}: {exc}", metadata=meta
            ) from exc
        out_buf, err_buf = bytearray(), bytearray()

        async def _pump() -> None:
            await asyncio.gather(
                _feed_stdin(proc.stdin, stdin_bytes),
                _drain(proc.stdout, "stdout", out_buf, on_update),
                _drain(proc.stderr, "stderr", err_buf, on_update),
                proc.wait(),
            )

        io_task = asyncio.create_task(_pump())
        cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event else None
        waiters: set[asyncio.Task[Any]] = (
            {io_task, cancel_task} if cancel_task else {io_task}
        )
        try:
            done, _ = await asyncio.wait(
                waiters, timeout=limit, return_when=asyncio.FIRST_COMPLETED
            )
            elapsed = time.monotonic() - started
            if not done:
                await _kill_and_reap(proc)
                raise ToolTimeoutError(
                    f"command timed out after {limit:g}s",
                    metadata={
                        **meta,
                        "duration_seconds": elapsed,
                        "timeout_seconds": limit,
                    },
                )
            if cancel_task in done and io_task not in done:
                await _kill_and_reap(proc)
                raise ToolExecutionError(
                    "command cancelled",
                    metadata={**meta, "cancelled": True, "duration_seconds": elapsed},
                )
            await io_task
        except asyncio.CancelledError:
            await _kill_and_reap(proc)
            raise
        finally:
            if proc.returncode is None:
                await _kill_and_reap(proc)
            for task in (cancel_task, io_task):
                if task is not None and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        return SshExecResult(
            proc.returncode if proc.returncode is not None else -1,
            out_buf.decode("utf-8", errors="replace"),
            err_buf.decode("utf-8", errors="replace"),
            time.monotonic() - started,
            cwd,
        )


def _check_exit(res: SshExecResult, path: str, noun: str) -> None:
    if res.exit_code == 0:
        return
    parent = posixpath.dirname(path)
    msgs = {
        44: f"{noun} does not exist: {path}",
        45: f"path is not a {noun}: {path}",
        46: f"refusing to overwrite existing file: {path}",
        47: f"parent directory does not exist: {parent}",
    }
    detail = res.stderr.strip() or f"exit code {res.exit_code}"
    msg = msgs.get(res.exit_code, f"{noun} failed for {path}: {detail}")
    meta: dict[str, Any] = {"path": path, "exit_code": res.exit_code}
    if res.exit_code == 47:
        meta["parent"] = parent
    raise ToolExecutionError(msg, metadata=meta)


async def _feed_stdin(stdin: asyncio.StreamWriter | None, data: bytes | None) -> None:
    if data is None or stdin is None:
        return
    try:
        stdin.write(data)
        await stdin.drain()
    except OSError:
        pass
    finally:
        stdin.close()
        with suppress(OSError):
            await stdin.wait_closed()


async def _drain(
    stream: asyncio.StreamReader | None,
    name: str,
    buf: bytearray,
    on_update: ToolUpdateCallback | None,
) -> None:
    if stream is None:
        return
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while chunk := await stream.read(4096):
        buf.extend(chunk)
        if on_update is not None and (text := dec.decode(chunk)):
            await on_update(text, {"stream": name})
    if on_update is not None and (tail := dec.decode(b"", final=True)):
        await on_update(tail, {"stream": name})


async def _kill_and_reap(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    killpg = getattr(os, "killpg", None)
    if killpg is None:  # pragma: no cover
        proc.kill()
    else:
        with suppress(ProcessLookupError, PermissionError):
            killpg(proc.pid, signal.SIGKILL)
    await proc.wait()
