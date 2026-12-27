"""JSON-RPC 2.0 over a child process's stdio (newline or Content-Length framing)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal

from sake.capability.integrations.credentials import scrub_resolved_secrets
from sake.capability.integrations.mcp_protocol import McpClientError

__all__ = ["CANCEL_REASON", "Framing", "JsonRpcProcess"]

logger = logging.getLogger(__name__)
PIPE = asyncio.subprocess.PIPE
Framing = Literal["newline", "content_length"]
CLOSE_GRACE_SECONDS = 2.0
STDERR_TAIL_BYTES = 2000
CONTENT_LENGTH = re.compile(rb"Content-Length:\s*(\d+)", re.IGNORECASE)
CANCEL_REASON = "Request timed out"


def _envelope(
    method: str, params: dict[str, Any] | None, request_id: int = 0
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "jsonrpc": "2.0",
        "method": method,
        "params": params or {},
    }
    if request_id:
        message["id"] = request_id
    return message


class _RequestTimeout(McpClientError):
    pass


@dataclass
class _Pending:
    future: asyncio.Future[Any]
    timeout: float
    timer: asyncio.TimerHandle | None = None
    progress_token: Any = None


class JsonRpcProcess:
    """JSON-RPC 2.0 over one child's stdio, owning its process group.

    Replies may be newline-delimited or ``Content-Length``-framed; outgoing
    framing follows ``framing``. Every string leaving here is scrubbed of the
    secrets resolved for the spawn.
    """

    def __init__(
        self,
        *,
        timeout: float,
        framing: Framing = "newline",
        name: str | None = None,
    ) -> None:
        self._timeout = timeout
        self._name = name
        self._framing = framing
        self._secrets: list[str] = []
        self._process: asyncio.subprocess.Process | None = None
        self._pending: dict[int, _Pending] = {}
        self._progress: dict[Any, int] = {}
        self._next_id = 0
        self._buffer = b""
        self._stderr_tail = b""
        self._closing = False
        self._tasks: list[asyncio.Task[None]] = []
        self._cancel_tasks: set[asyncio.Task[None]] = set()

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    def scrub(self, text: str) -> str:
        return scrub_resolved_secrets(text, self._secrets)

    async def start(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None,
        cwd: str | None,
        secrets: Sequence[str] = (),
    ) -> None:
        self._secrets = list(secrets)
        try:
            self._process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=dict(env) if env is not None else None,
                start_new_session=True,
                stdin=PIPE,
                stdout=PIPE,
                stderr=PIPE,
            )
        except OSError as exc:
            raise McpClientError(
                self.scrub(f"failed to start {argv[0]}: {exc}")
            ) from exc
        readers = (self._read_stdout, self._read_stderr)
        self._tasks = [asyncio.create_task(read()) for read in readers]

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        progress: bool = False,
    ) -> Any:
        effective = self._timeout if timeout is None else timeout
        self._next_id += 1
        request_id = self._next_id
        entry = _Pending(
            future=asyncio.get_running_loop().create_future(), timeout=effective
        )
        if progress:
            entry.progress_token = request_id
            self._progress[request_id] = request_id
            meta = params.get("_meta") if params else None
            params = {
                **(params or {}),
                "_meta": {
                    **(meta if isinstance(meta, dict) else {}),
                    "progressToken": request_id,
                },
            }
        self._pending[request_id] = entry
        self._arm(request_id, entry)
        try:
            await self._send(_envelope(method, params, request_id))
            return await entry.future
        except _RequestTimeout as exc:
            if method != "initialize":
                await self._send_cancelled(request_id)
            label = f"{self._name}: " if self._name else ""
            raise McpClientError(
                f"{label}{method} timed out after {effective:g}s"
            ) from exc
        except asyncio.CancelledError:
            if method != "initialize":
                task = asyncio.create_task(self._send_cancelled(request_id))
                self._cancel_tasks.add(task)
                task.add_done_callback(self._cancel_tasks.discard)
            raise
        finally:
            self._drop(request_id)

    def _arm(self, request_id: int, entry: _Pending) -> None:
        if entry.timer is not None:
            entry.timer.cancel()
        entry.timer = asyncio.get_running_loop().call_later(
            entry.timeout, self._expire, request_id
        )

    def _expire(self, request_id: int) -> None:
        entry = self._pending.get(request_id)
        if entry is not None and not entry.future.done():
            entry.future.set_exception(_RequestTimeout())

    def _drop(self, request_id: int) -> None:
        entry = self._pending.pop(request_id, None)
        if entry is None:
            return
        if entry.timer is not None:
            entry.timer.cancel()
        if entry.progress_token is not None:
            self._progress.pop(entry.progress_token, None)

    async def _send_cancelled(self, request_id: int) -> None:
        with suppress(McpClientError):
            await self._send(
                _envelope(
                    "notifications/cancelled",
                    {"requestId": request_id, "reason": CANCEL_REASON},
                )
            )

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        await self._send(_envelope(method, params))

    async def kill(self) -> None:
        if self._process is None:
            return
        self._closing = True
        with suppress(ProcessLookupError):
            if hasattr(os, "killpg"):
                os.killpg(self._process.pid, signal.SIGKILL)
            else:
                self._process.kill()
        await self._process.wait()

    async def close(self) -> None:
        if self._process is None:
            return
        self._closing = True
        if self.running:
            assert self._process.stdin is not None
            with suppress(OSError):
                self._process.stdin.close()
            try:
                await asyncio.wait_for(self._process.wait(), CLOSE_GRACE_SECONDS)
            except TimeoutError:
                await self.kill()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._fail_pending("server closed")
        self._secrets.clear()

    async def _read_stdout(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        try:
            while chunk := await self._process.stdout.read(65536):
                self._buffer += chunk
                for frame in self._extract_frames():
                    await self._dispatch(frame)
        except (ValueError, McpClientError) as exc:
            if not self._closing:
                logger.warning("jsonrpc stream error: %s", self.scrub(str(exc)))
            await self.kill()
        finally:
            self._fail_pending(
                "server closed" if self._closing else self._exit_reason()
            )

    async def _read_stderr(self) -> None:
        assert self._process is not None and self._process.stderr is not None
        while chunk := await self._process.stderr.read(4096):
            self._stderr_tail = (self._stderr_tail + chunk)[-STDERR_TAIL_BYTES:]

    def _extract_frames(self) -> list[dict[str, Any]]:
        frames: list[dict[str, Any]] = []
        while (body := self._next_frame()) is not None:
            if body.strip():
                frames.append(json.loads(body))
        return frames

    def _next_frame(self) -> bytes | None:
        buffer = self._buffer.lstrip(b"\r\n")
        if buffer.startswith(b"Content-Length:"):
            header_end = buffer.find(b"\r\n\r\n")
            if header_end < 0:
                return None
            match = CONTENT_LENGTH.search(buffer, 0, header_end)
            if match is None:
                raise ValueError("Content-Length header without a length")
            start, length = header_end + 4, int(match.group(1))
            if len(buffer) < start + length:
                return None
            self._buffer = buffer[start + length :]
            return buffer[start : start + length]
        newline = buffer.find(b"\n")
        if newline < 0:
            return None
        self._buffer = buffer[newline + 1 :]
        return buffer[:newline]

    async def _dispatch(self, message: dict[str, Any]) -> None:
        if "method" in message and "id" in message:
            if message["method"] == "ping":
                await self._send({"jsonrpc": "2.0", "id": message["id"], "result": {}})
                return
            error = {"code": -32601, "message": "method not found"}
            await self._send({"jsonrpc": "2.0", "id": message["id"], "error": error})
            return
        if "id" not in message:
            if message.get("method") == "notifications/progress":
                self._on_progress(message.get("params"))
            else:
                logger.debug("server notification: %s", self.scrub(json.dumps(message)))
            return
        entry = self._pending.get(message["id"])
        if entry is None or entry.future.done():
            return
        if "error" not in message:
            entry.future.set_result(message.get("result"))
            return
        error = message["error"]
        code = error.get("code") if isinstance(error, dict) else ""
        detail = error.get("message", "") if isinstance(error, dict) else error
        entry.future.set_exception(
            McpClientError(self.scrub(f"jsonrpc error {code}: {detail}"))
        )

    def _on_progress(self, params: Any) -> None:
        if not isinstance(params, dict):
            return
        token = params.get("progressToken")
        if isinstance(token, bool) or not isinstance(token, (str, int)):
            return
        request_id = self._progress.get(token)
        entry = self._pending.get(request_id) if request_id is not None else None
        if request_id is None or entry is None or entry.future.done():
            return
        self._arm(request_id, entry)

    async def _send(self, message: dict[str, Any]) -> None:
        stdin = self._process.stdin if self._process is not None else None
        if not self.running or stdin is None:
            raise McpClientError("server is not connected")
        body = json.dumps(message).encode("utf-8")
        if self._framing == "content_length":
            body = b"Content-Length: %d\r\n\r\n%b" % (len(body), body)
        else:
            body += b"\n"
        try:
            stdin.write(body)
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise McpClientError("server closed its stdin") from exc

    def _fail_pending(self, reason: str) -> None:
        while self._pending:
            _, entry = self._pending.popitem()
            if entry.timer is not None:
                entry.timer.cancel()
            if entry.progress_token is not None:
                self._progress.pop(entry.progress_token, None)
            if not entry.future.done():
                entry.future.set_exception(McpClientError(self.scrub(reason)))

    def _exit_reason(self) -> str:
        code = self._process.returncode if self._process is not None else "unknown"
        tail = self._stderr_tail.decode("utf-8", "replace").strip()
        return self.scrub(
            f"server exited (code {code})" + (f": {tail}" if tail else "")
        )
