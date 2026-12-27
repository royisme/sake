"""Ownership and lifecycle of one assistant text segment's Markdown stream."""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any

from sake.app.motion.env import motion_disabled
from sake.app.motion.reveal import RevealBuffer
from sake.app.tui import textual_compat

__all__ = ["SegmentStream"]

_REVEAL_INTERVAL_S = 0.05


class SegmentStream:
    """Own the stream, reveal buffer, and pump task for one assistant segment."""

    def __init__(
        self,
        stream: Any,
        assistant: Any | None = None,
        *,
        paced: bool | None = None,
        owner: Any | None = None,
    ) -> None:
        self.stream = stream
        self.assistant = assistant
        self.paced = (not motion_disabled()) if paced is None else paced
        self.buffer: RevealBuffer | None = RevealBuffer()
        self.pump_task: asyncio.Task[None] | None = None
        self.sealed = False
        self._owner = owner
        self._close_task: asyncio.Task[None] | None = None
        self._closed = False

    def seal(self) -> None:
        """Synchronously seal this segment and detach it from its owner."""
        if self.sealed:
            return
        self.sealed = True
        owner = self._owner
        if owner is not None and getattr(owner, "_segment", None) is self:
            owner._segment = None
        task = self.pump_task
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    def feed(self, delta: str) -> None:
        """Queue producer text for this segment and arm the pump when needed."""
        if self.sealed or not delta:
            return
        if self.buffer is None:
            self.buffer = RevealBuffer()
        self.buffer.feed(delta)
        self._arm_pump()

    async def write(self, delta: str) -> None:
        """Write directly when the segment is unpaced."""
        if self.sealed or not delta:
            return
        if not await textual_compat.write_markdown_chunk(self.stream, delta):
            raise RuntimeError("markdown stream write failed")

    def _arm_pump(self) -> None:
        if self.sealed or self.buffer is None:
            return
        task = self.pump_task
        if task is not None and not task.done():
            return
        self.buffer.start(time.monotonic())
        self.pump_task = asyncio.create_task(self._pump())

    async def _pump(self) -> None:
        while True:
            if self.paced:
                await asyncio.sleep(_REVEAL_INTERVAL_S)
            else:
                await asyncio.sleep(0)
            if self.sealed:
                return
            buffer = self.buffer
            if buffer is None:
                return
            emitted = buffer.tick(time.monotonic()) if self.paced else buffer.flush()
            if emitted and not await textual_compat.write_markdown_chunk(
                self.stream, emitted
            ):
                buffer.push_front(emitted)
                return
            if self.sealed or self.buffer is not buffer:
                return
            if buffer.backlog_chars == 0:
                return

    async def flush(self) -> None:
        """Drain buffered text and wait out the old pump before returning."""
        cancelled = False
        while True:
            task = self.pump_task
            if task is not None:
                self.pump_task = None
                if task is not asyncio.current_task() and not task.done():
                    task.cancel()
            buffer = self.buffer
            self.buffer = None
            remainder = buffer.flush() if buffer is not None else ""
            if task is not None and task is not asyncio.current_task():
                try:
                    await asyncio.gather(task, return_exceptions=True)
                except asyncio.CancelledError:
                    cancelled = True
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.gather(task, return_exceptions=True)
            if remainder and not await textual_compat.write_markdown_chunk(
                self.stream, remainder
            ):
                raise RuntimeError("reveal remainder write failed")
            if self.buffer is None:
                break
        if cancelled:
            raise asyncio.CancelledError

    def schedule_close(self) -> asyncio.Task[None] | None:
        """Start async close in the background; no-op without a running loop."""
        if self._closed:
            return None
        task = self._close_task
        if task is not None and not task.done():
            return task
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        self._close_task = loop.create_task(self.aclose())
        return self._close_task

    async def aclose(self) -> None:
        """Seal, detach, flush, and stop the stream; safe to call repeatedly."""
        if self._closed:
            return
        self._closed = True
        self.seal()
        stream = self.stream
        assistant = self.assistant
        try:
            await self.flush()
        finally:
            try:
                if stream is not None:
                    await textual_compat.stop_markdown_stream(stream, assistant)
            finally:
                task = self.pump_task
                self.pump_task = None
                if (
                    task is not None
                    and task is not asyncio.current_task()
                    and not task.done()
                ):
                    task.cancel()
                self.buffer = None
