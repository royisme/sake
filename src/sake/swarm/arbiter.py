"""Coordinator admission arbiter: human input outranks pending board wakes.

All coordinator inputs (``Source.USER`` and ``Source.SWARM`` wakes) pass
through one serialized arbiter (swarm.md §5.3). A human message is accepted
immediately, never cancels a running worker, and is delivered ahead of board
wakes queued in the same batch — including recalling a wake that is stuck
waiting for a capacity slot.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sake.agent.runtime.stream import StreamSink
from sake.host.types import OnTurn, Source
from sake.swarm.types import MemberState

if TYPE_CHECKING:
    from sake.swarm.service import SwarmService

_HUMAN = "human"
_WAKE = "wake"


@dataclass
class PendingInput:
    """One queued coordinator input: a human message or a board wake."""

    kind: str
    text: str = ""
    seqs: list[int] = field(default_factory=list)
    run_gen: int = 0
    on_turn: OnTurn | None = None
    stream_sink: StreamSink | None = None


class CoordinatorArbiter:
    """Serializes coordinator admissions with human-over-board priority."""

    def __init__(self, service: SwarmService) -> None:
        self._svc = service
        self._queue: list[PendingInput] = []
        self._task: asyncio.Task[None] | None = None
        self._inflight = False
        self._inflight_item: PendingInput | None = None
        self._recalling = False
        self._lock = asyncio.Lock()

    @property
    def pending(self) -> int:
        """Number of queued inputs waiting for the coordinator."""
        return len(self._queue)

    def offer_wake(self, run_gen: int, seqs: list[int]) -> None:
        """Queue one board wake for the coordinator."""
        self._queue.append(PendingInput(kind=_WAKE, seqs=list(seqs), run_gen=run_gen))
        self._pump()

    async def submit_human(
        self,
        text: str,
        *,
        on_turn: OnTurn | None = None,
        stream_sink: StreamSink | None = None,
    ) -> None:
        """Accept a human message; it outranks wakes queued in the same batch."""
        async with self._lock:
            if self._inflight and self._recallable():
                await self._recall()
            self._queue.append(
                PendingInput(
                    kind=_HUMAN, text=text, on_turn=on_turn, stream_sink=stream_sink
                )
            )
            self._pump()

    def cancel(self) -> None:
        """Drop every queued input and the in-flight dispatch (kill/stop)."""
        self._queue.clear()
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()

    def _recallable(self) -> bool:
        """True when an in-flight board wake has not started its turn yet."""
        item = self._inflight_item
        if item is None or item.kind != _WAKE:
            return False
        host = self._svc._host
        sid = self._svc._coordinator_sid
        if sid in host._capacity_waiting:
            return True
        running = host._tasks.get(sid)
        return running is None or running.done()

    async def _recall(self) -> None:
        """Cancel the queued wake dispatch and restore its undelivered seqs."""
        self._recalling = True
        task, self._task = self._task, None
        item, self._inflight_item = self._inflight_item, None
        try:
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self._inflight = False
            if item is not None and item.kind == _WAKE:
                await self._restore_wake(item)
            with contextlib.suppress(Exception):
                await self._svc._host.cancel(self._svc._coordinator_sid)
        finally:
            self._recalling = False

    async def _restore_wake(self, item: PendingInput) -> None:
        """Put a recalled wake's seqs back into the durable pending backlog.

        ``delivered_seq`` rolls back over the restored seqs so a later crash
        recovery reconstructs them instead of dropping them.
        """
        svc = self._svc
        name = svc._coordinator_name
        member = svc.roster.get(name)
        if member is None or member.state is MemberState.KILLED:
            return
        async with svc._lock(name):
            if member.state is MemberState.KILLED:
                return
            missing = sorted(set(item.seqs) - set(member.pending_seqs))
            if missing:
                member.pending_seqs = sorted({*member.pending_seqs, *missing})
                member.delivered_seq = min(member.delivered_seq, missing[0] - 1)
            if member.state is MemberState.QUEUED:
                member.state = MemberState.WAITING
            svc._persist()

    def _pump(self) -> None:
        """Dispatch the highest-priority queued input, at most one at a time."""
        if self._inflight or self._svc._stopping or not self._queue:
            return
        index = next(
            (i for i, item in enumerate(self._queue) if item.kind == _HUMAN), None
        )
        item = self._queue.pop(index if index is not None else 0)
        self._inflight = True
        self._inflight_item = item
        task = asyncio.create_task(self._deliver(item), name="swarm-coord-arbiter")
        self._task = task
        self._svc._track(task)

    async def _deliver(self, item: PendingInput) -> None:
        try:
            if item.kind == _HUMAN:
                await self._deliver_human(item)
            else:
                await self._svc._runner.run(
                    self._svc._coordinator_name, item.run_gen, item.seqs
                )
        except asyncio.CancelledError:
            if not self._recalling:
                raise
            # _recall restores the cancelled input from _inflight_item.
        finally:
            if not self._recalling:
                self._inflight = False
                self._task = None
                self._inflight_item = None
                self._pump()

    async def _deliver_human(self, item: PendingInput) -> None:
        """Run one human turn on the coordinator, then release the arbiter."""
        svc = self._svc
        name = svc._coordinator_name
        member = svc.roster.require(name)
        async with svc._lock(name):
            if member.state is MemberState.KILLED:
                return
            member.state = MemberState.WORKING
            svc._persist()
        on_turn = item.on_turn or svc._runner.turn_runner(member.session_id, item.text)
        submission = await svc._host.submit(
            member.session_id,
            item.text,
            on_turn=on_turn,
            stream_sink=item.stream_sink,
            source=Source.USER,
        )
        restored = False
        try:
            await submission.wait()
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            if cur is not None and cur.cancelling() > 0:
                raise
        finally:
            async with svc._lock(name):
                if member.state is not MemberState.KILLED:
                    member.state = MemberState.WAITING
                    member.stop_reason = None
                    svc._persist()
                    restored = True
        if restored:
            svc._runner.recheck_backlog(member)
