"""FIFO queue serializing dock-picker requests in the TUI (swarm.md §7.2).

Concurrent ``ask_user`` / picker requests (two workers approving at once, or
``/sessions`` opening while a worker waits) never clobber the DockPicker's
single future: one entry is on screen at a time, in arrival order. Queue wait
counts against the entry's end-to-end deadline; an entry whose deadline passes
before it is shown fails closed with the deny default and never pops up.
Cancelling one session (worker killed, session closed) resolves only that
session's entries and never disturbs the head or other entries.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass

from sake.agent.harness import Question
from sake.app.commands.picker import PickerRequest

PickerInput = Question | PickerRequest

# The show protocol: render one question/picker; return (chosen value, cancelled).
ShowPicker = Callable[[PickerInput], Awaitable[tuple[str, bool]]]


def deny_default(question: PickerInput) -> str:
    """Mirror ``auto_deny``: the deny option if present, else the first."""
    if not question.options:
        return ""
    for choice in question.options:
        if choice.value == "deny":
            return choice.value
    return question.options[0].value


@dataclass(eq=False)
class AskEntry:
    """One queued picker request; identity semantics (never value-equal)."""

    question: PickerInput
    session_id: str | None
    deadline: float | None
    future: asyncio.Future[str]
    cancelled: bool = False
    shown: bool = False


class AskQueue:
    """Serialize picker requests FIFO with per-session cancel and deadlines."""

    def __init__(self, show: ShowPicker) -> None:
        self._show = show
        self._queue: deque[AskEntry] = deque()
        self._current: AskEntry | None = None
        self._worker: asyncio.Task[None] | None = None
        self._show_task: asyncio.Task[tuple[str, bool]] | None = None

    @property
    def pending(self) -> int:
        """Entries queued but not yet on screen."""
        return len(self._queue)

    async def ask(
        self,
        question: PickerInput,
        *,
        session_id: str | None = None,
        timeout: float | None = None,
        deadline: float | None = None,
    ) -> str:
        """Queue *question* and return the chosen value.

        ``timeout``/``deadline`` bound queue wait plus display against one
        end-to-end deadline; an entry expired while queued fails closed with
        the deny default and is never shown.
        """
        entry = self._submit(question, session_id, timeout, deadline)
        try:
            return await entry.future
        finally:
            self._discard(entry)
            self._release_if_current(entry)

    async def ask_nullable(
        self,
        question: PickerInput,
        *,
        session_id: str | None = None,
        timeout: float | None = None,
        deadline: float | None = None,
    ) -> str | None:
        """Like ``ask`` but returns ``None`` when the user cancels (Esc)."""
        entry = self._submit(question, session_id, timeout, deadline)
        try:
            value = await entry.future
            return None if entry.cancelled else value
        finally:
            self._discard(entry)
            self._release_if_current(entry)

    def cancel_session(self, session_id: str | None) -> int:
        """Fail closed the entries of one session; head and others untouched.

        Returns the number of entries resolved. Triggered by killing a worker
        or closing its session; a killed worker's queued approval resolves to
        the deny default without ever reaching the screen, and an on-screen
        approval releases the picker immediately — no keypress needed.
        """
        if session_id is None:
            return 0
        count = 0
        for entry in list(self._queue):
            if entry.session_id == session_id:
                count += self._resolve_denied(entry)
        current = self._current
        if current is not None and current.session_id == session_id:
            count += self._resolve_denied(current)
            self._cancel_show()
        return count

    def cancel_all(self) -> None:
        """Resolve every queued and current entry with the deny default."""
        for entry in list(self._queue):
            self._resolve_denied(entry)
        if self._current is not None:
            self._resolve_denied(self._current)
            self._cancel_show()

    def _cancel_show(self) -> None:
        """Cancel the on-screen display so the FIFO advances unprompted."""
        show_task = self._show_task
        if show_task is not None and not show_task.done():
            show_task.cancel()

    def _release_if_current(self, entry: AskEntry) -> None:
        """Release the screen when the entry's only awaiter went away."""
        if self._current is entry:
            self._cancel_show()

    def _submit(
        self,
        question: PickerInput,
        session_id: str | None,
        timeout: float | None,
        deadline: float | None,
    ) -> AskEntry:
        if deadline is None and timeout is not None:
            deadline = time.monotonic() + timeout
        entry = AskEntry(
            question=question,
            session_id=session_id,
            deadline=deadline,
            future=asyncio.get_running_loop().create_future(),
        )
        self._queue.append(entry)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run())
        return entry

    async def _display(self, entry: AskEntry) -> tuple[str, bool]:
        """One display cycle as a real coroutine (create_task needs one)."""
        return await self._show(entry.question)

    async def _run(self) -> None:
        while self._queue:
            entry = self._queue.popleft()
            if entry.future.done():
                continue
            remaining: float | None = None
            if entry.deadline is not None:
                remaining = entry.deadline - time.monotonic()
                if remaining <= 0:
                    self._resolve_denied(entry)
                    continue
            entry.shown = True
            self._current = entry
            show_task = asyncio.create_task(self._display(entry))
            self._show_task = show_task
            try:
                value, cancelled = (
                    await asyncio.wait_for(show_task, remaining)
                    if remaining is not None
                    else await show_task
                )
            except TimeoutError:
                self._show_task = None
                self._current = None
                self._resolve_denied(entry)
                continue
            except asyncio.CancelledError:
                self._show_task = None
                self._current = None
                worker = asyncio.current_task()
                if worker is not None and worker.cancelling():
                    show_task.cancel()
                    self._resolve_denied(entry)
                    for queued in list(self._queue):
                        self._resolve_denied(queued)
                    self._queue.clear()
                    raise
                # The display task was cancelled under us (cancel_session,
                # cancel_all, or an abandoned awaiter): release and advance.
                self._resolve_denied(entry)
                continue
            except Exception:
                self._show_task = None
                self._current = None
                self._resolve_denied(entry)
                continue
            self._show_task = None
            self._current = None
            entry.cancelled = cancelled
            if not entry.future.done():
                entry.future.set_result(value)

    def _resolve_denied(self, entry: AskEntry) -> int:
        if entry.future.done():
            return 0
        entry.future.set_result(deny_default(entry.question))
        return 1

    def _discard(self, entry: AskEntry) -> None:
        with suppress(ValueError):
            self._queue.remove(entry)


__all__ = ["AskEntry", "AskQueue", "ShowPicker", "deny_default"]
