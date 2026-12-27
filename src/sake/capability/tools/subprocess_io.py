"""Shared subprocess stream capture, update relay, and reap primitives."""

from __future__ import annotations

import asyncio
import codecs
import os
import signal
from collections import deque
from contextlib import suppress
from typing import Any

from sake.agent.tools.types import ToolUpdateCallback
from sake.redact import SecretQuoteTracker, join_head_tail, sanitize_head_tail_cut

READ_CHUNK_BYTES = 64 * 1024
DEFAULT_CAPTURE_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_CAPTURE_BYTES = DEFAULT_CAPTURE_MAX_BYTES
PARTIAL_STREAM_BYTES = 128 * 1024
MAX_RELAY_PENDING_BYTES = 256 * 1024
POST_EXIT_RELAY_GRACE_SECONDS = 0.05
KILL_REAP_TIMEOUT_SECONDS = 2.0


class BoundedStreamBuffer:
    """Head-and-tail bounded byte buffer keeping memory O(max_bytes)."""

    def __init__(self, max_bytes: int | None = DEFAULT_CAPTURE_MAX_BYTES) -> None:
        self._max_bytes = max_bytes
        self._head_limit: int | None = None if max_bytes is None else max_bytes // 2
        self._tail_limit = 0 if max_bytes is None else max_bytes - (max_bytes // 2)
        self._head = bytearray()
        self._tail: deque[bytes] = deque()
        self._tail_bytes = 0
        self._omitted = 0
        self._total_bytes = 0
        self._prefix_tracker = SecretQuoteTracker()
        self._prefix_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def omitted_bytes(self) -> int:
        return self._omitted

    @property
    def truncated(self) -> bool:
        return self._omitted > 0

    def _feed_prefix_bytes(self, data: bytes) -> None:
        if not data:
            return
        text = self._prefix_decoder.decode(data, final=False)
        if text:
            self._prefix_tracker.feed(text)

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._total_bytes += len(chunk)
        if self._head_limit is None:
            self._head.extend(chunk)
            return
        if len(self._head) < self._head_limit:
            take = min(len(chunk), self._head_limit - len(self._head))
            piece = chunk[:take]
            self._head.extend(piece)
            self._feed_prefix_bytes(piece)
            chunk = chunk[take:]
            if not chunk:
                return
        if self._tail_limit <= 0:
            self._omitted += len(chunk)
            self._feed_prefix_bytes(chunk)
            return
        if len(chunk) >= self._tail_limit:
            for existing in self._tail:
                self._feed_prefix_bytes(existing)
            drop_from_chunk = len(chunk) - self._tail_limit
            if drop_from_chunk:
                self._feed_prefix_bytes(chunk[:drop_from_chunk])
            self._omitted += self._tail_bytes + drop_from_chunk
            self._tail.clear()
            self._tail.append(chunk[-self._tail_limit :])
            self._tail_bytes = self._tail_limit
            return
        self._tail.append(chunk)
        self._tail_bytes += len(chunk)
        while self._tail_bytes > self._tail_limit:
            overflow = self._tail_bytes - self._tail_limit
            oldest = self._tail[0]
            if len(oldest) <= overflow:
                self._tail.popleft()
                self._tail_bytes -= len(oldest)
                self._omitted += len(oldest)
                self._feed_prefix_bytes(oldest)
            else:
                self._tail[0] = oldest[overflow:]
                self._tail_bytes -= overflow
                self._omitted += overflow
                self._feed_prefix_bytes(oldest[:overflow])

    def to_bytes(self, max_bytes: int | None = None) -> bytes:
        tail_joined = b"".join(self._tail)
        if max_bytes is None or (self._omitted == 0 and self._total_bytes <= max_bytes):
            if self._omitted == 0:
                return bytes(self._head) + tail_joined
            marker = f"\n... [{self._omitted} bytes omitted] ...\n".encode("ascii")
            return bytes(self._head) + marker + tail_joined

        head_keep = max_bytes // 2
        tail_keep = max_bytes - head_keep
        if self._omitted == 0:
            raw = bytes(self._head) + tail_joined
            head_part = raw[:head_keep]
            tail_part = raw[-tail_keep:] if tail_keep else b""
            omitted = len(raw) - len(head_part) - len(tail_part)
        else:
            head_part = bytes(self._head[:head_keep])
            tail_part = tail_joined[-tail_keep:] if tail_keep else b""
            omitted = self._total_bytes - len(head_part) - len(tail_part)
        marker = f"\n... [{omitted} bytes omitted] ...\n".encode("ascii")
        return head_part + marker + tail_part

    def _slice_head_bytes(self, limit: int) -> bytes:
        if limit <= 0:
            return b""
        if self._omitted > 0 or len(self._head) >= limit:
            return bytes(self._head[:limit])
        parts = [bytes(self._head)]
        need = limit - len(self._head)
        for chunk in self._tail:
            if need <= 0:
                break
            if len(chunk) <= need:
                parts.append(chunk)
                need -= len(chunk)
            else:
                parts.append(chunk[:need])
                need = 0
        return b"".join(parts)

    def _slice_tail_bytes(self, limit: int) -> bytes:
        if limit <= 0:
            return b""
        parts: list[bytes] = []
        need = limit
        for chunk in reversed(self._tail):
            if need <= 0:
                break
            if len(chunk) <= need:
                parts.append(chunk)
                need -= len(chunk)
            else:
                parts.append(chunk[-need:])
                need = 0
        if need > 0 and self._omitted == 0 and self._head:
            parts.append(bytes(self._head[-need:]))
        parts.reverse()
        return b"".join(parts)

    def _tail_quote_at(self, tail_keep: int) -> str | None:
        if tail_keep <= 0:
            return None
        if self._head_limit is None:
            cutoff = max(0, len(self._head) - tail_keep)
            tracker = SecretQuoteTracker()
            tracker.feed(bytes(self._head[:cutoff]).decode("utf-8", errors="replace"))
            return tracker.active_quote
        if self._tail_bytes < tail_keep and self._omitted == 0:
            need_from_head = tail_keep - self._tail_bytes
            cutoff = max(0, len(self._head) - need_from_head)
            tracker = SecretQuoteTracker()
            tracker.feed(bytes(self._head[:cutoff]).decode("utf-8", errors="replace"))
            return tracker.active_quote
        tracker = self._prefix_tracker.copy()
        prefix_in_tail = max(0, self._tail_bytes - tail_keep)
        if prefix_in_tail > 0:
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            remaining = prefix_in_tail
            for chunk in self._tail:
                if remaining <= 0:
                    break
                piece = chunk if len(chunk) <= remaining else chunk[:remaining]
                remaining -= len(piece)
                decoded = decoder.decode(piece, final=False)
                if decoded:
                    tracker.feed(decoded)
            flushed = decoder.decode(b"", final=True)
            if flushed:
                tracker.feed(flushed)
        return tracker.active_quote

    def to_safe_text(self, max_bytes: int) -> str:
        """Decode bounded output with line- and PEM-safe cut boundaries."""
        if self._omitted == 0 and self._total_bytes <= max_bytes:
            return (bytes(self._head) + b"".join(self._tail)).decode(
                "utf-8", errors="replace"
            )
        head_keep = max_bytes // 2
        tail_keep = max_bytes - head_keep
        head_raw = self._slice_head_bytes(head_keep)
        tail_raw = self._slice_tail_bytes(tail_keep)
        head_text = head_raw.decode("utf-8", errors="replace")
        tail_text = tail_raw.decode("utf-8", errors="replace")
        tail_quote = self._tail_quote_at(len(tail_raw))
        base_omitted = max(0, self._total_bytes - len(head_raw) - len(tail_raw))
        clean_head, clean_tail, omitted = sanitize_head_tail_cut(
            head_text,
            tail_text,
            base_omitted,
            tail_in_secret_quote=tail_quote,
            tail_quote_known=True,
        )
        return join_head_tail(
            clean_head, clean_tail, f"... [{omitted} bytes omitted] ..."
        )


class UpdateRelay:
    """Async relay decoupling fast pipe reads from slow ``on_update`` callbacks."""

    def __init__(self, on_update: ToolUpdateCallback) -> None:
        self._on_update = on_update
        self._decoders = {
            "stdout": codecs.getincrementaldecoder("utf-8")(errors="replace"),
            "stderr": codecs.getincrementaldecoder("utf-8")(errors="replace"),
        }
        self._pending: deque[list[str]] = deque()
        self._pending_bytes = 0
        self._wake = asyncio.Event()
        self._closed = False
        self.task: asyncio.Task[None] = asyncio.create_task(self._run())

    def push(self, stream_name: str, chunk: bytes) -> None:
        if self._closed or self.task.done():
            return
        text = self._decoders[stream_name].decode(chunk)
        if text:
            self._enqueue(stream_name, text)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for name, dec in self._decoders.items():
            tail = dec.decode(b"", final=True)
            if tail:
                self._enqueue(name, tail)
        self._wake.set()

    async def finish(
        self, grace_seconds: float = POST_EXIT_RELAY_GRACE_SECONDS
    ) -> None:
        self.close()
        try:
            await asyncio.wait_for(self.task, timeout=grace_seconds)
        except TimeoutError:
            await cancel_task(self.task)

    async def cancel(self) -> None:
        self._closed = True
        self._wake.set()
        await cancel_task(self.task)

    def _enqueue(self, stream_name: str, text: str) -> None:
        size = len(text)
        if self._pending_bytes + size > MAX_RELAY_PENDING_BYTES:
            return
        if self._pending and self._pending[-1][0] == stream_name:
            self._pending[-1][1] += text
        else:
            self._pending.append([stream_name, text])
        self._pending_bytes += size
        self._wake.set()

    async def _run(self) -> None:
        while True:
            if self._pending:
                stream_name, text = self._pending.popleft()
                self._pending_bytes -= len(text)
                await self._on_update(text, {"stream": stream_name})
                continue
            if self._closed:
                return
            self._wake.clear()
            await self._wake.wait()


async def cancel_task(task: asyncio.Task[Any] | None) -> None:
    """Cancel a running task and await its completion."""
    if task is not None and not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def drain_raw(
    stream: asyncio.StreamReader | None,
    buf: BoundedStreamBuffer | None,
) -> None:
    """Drain a subprocess pipe into ``buf`` without invoking callbacks."""
    if stream is None:
        return
    with suppress(OSError):
        while chunk := await stream.read(READ_CHUNK_BYTES):
            if buf is not None:
                buf.append(chunk)


def format_bash_content(stdout: str, stderr: str, exit_code: int | None) -> str:
    """Format stdout, stderr, and non-zero exit code for model consumption."""
    parts: list[str] = []
    if exit_code not in (0, None):
        # Leading so head-truncation of a huge stream keeps the failure signal.
        parts.append(f"command failed: exit code {exit_code}")
    if stdout:
        parts.append(stdout)
    if stderr:
        parts.append(f"stderr:\n{stderr}")
    return "\n".join(parts)


def format_capture_notice(
    total_bytes: int,
    omitted_bytes: int,
) -> tuple[str | None, dict[str, Any]]:
    """Return a capture-cap banner and metadata when stream bytes were discarded."""
    if omitted_bytes <= 0:
        return None, {}
    notice = (
        f"[capture cap reached: retained head+tail of {total_bytes} bytes; "
        f"{omitted_bytes} middle bytes discarded]"
    )
    return notice, {
        "capture_truncated": True,
        "raw_total_bytes": total_bytes,
        "capture_omitted_bytes": omitted_bytes,
    }


def format_partial_output(
    stdout_buf: BoundedStreamBuffer,
    stderr_buf: BoundedStreamBuffer,
) -> str | None:
    """Format bounded head-and-tail partial output for timeout errors."""
    stdout = stdout_buf.to_safe_text(PARTIAL_STREAM_BYTES)
    stderr = stderr_buf.to_safe_text(PARTIAL_STREAM_BYTES)
    return format_bash_content(stdout, stderr, None) or None


def signal_killpg(process: asyncio.subprocess.Process) -> None:
    """Send SIGKILL to the child process group (with direct kill fallback)."""
    killpg = getattr(os, "killpg", None)
    if killpg is None:  # pragma: no cover - Windows has no process groups
        with suppress(ProcessLookupError):
            process.kill()
        return
    with suppress(ProcessLookupError, PermissionError):
        killpg(process.pid, signal.SIGKILL)
    with suppress(ProcessLookupError):
        process.kill()


def close_process_transport(process: asyncio.subprocess.Process) -> None:
    """Force-close the underlying subprocess transport and its pipe endpoints."""
    transport = getattr(process, "_transport", None)
    if transport is not None:
        with suppress(OSError):
            transport.close()


async def kill_and_reap(
    process: asyncio.subprocess.Process,
    *,
    stdout_buf: BoundedStreamBuffer | None = None,
    stderr_buf: BoundedStreamBuffer | None = None,
    timeout: float = KILL_REAP_TIMEOUT_SECONDS,
) -> None:
    """SIGKILL the process group, then reap while draining pipes."""
    if process.returncode is None:
        signal_killpg(process)
    # Drain stdio concurrently with wait() so paused StreamReaders resume and
    # reach EOF instead of deadlocking process.wait() under backpressure.
    wait_task = asyncio.create_task(process.wait())
    drain_out = asyncio.create_task(drain_raw(process.stdout, stdout_buf))
    drain_err = asyncio.create_task(drain_raw(process.stderr, stderr_buf))
    tasks = (wait_task, drain_out, drain_err)
    try:
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout)
    except TimeoutError:
        close_process_transport(process)
        for task in tasks:
            await cancel_task(task)
    except BaseException:
        close_process_transport(process)
        for task in tasks:
            await cancel_task(task)
        raise
