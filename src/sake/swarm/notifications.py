"""Neutral async outbound notifications for swarm events (swarm.md §7.2).

``SwarmService`` emits one neutral ``SwarmNotification`` per observable swarm
event; frontend adapters subscribe and render or push. The hub holds callables
only — never UI widget references — and deduplicates by a deterministic key so
one notification is delivered at most once.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum

from sake.swarm.types import SwarmMember

log = logging.getLogger(__name__)


class NotificationKind(StrEnum):
    """The observable swarm events a notification can carry."""

    MEMBER_ADDED = "member_added"
    MEMBER_KILLED = "member_killed"
    MODEL_SWITCHED = "model_switched"
    WORKER_FINISHED = "worker_finished"
    BOARD_POST = "board_post"


@dataclass(frozen=True)
class SwarmNotification:
    """One neutral swarm event for frontend adapters.

    ``summary`` is presentation-ready text; raw tool arguments and private
    tokens stay on the member's own tape and never ride along here.
    """

    swarm_id: str
    owner_sid: str
    member_sid: str
    seq: int
    kind: str
    summary: str
    member_name: str | None = None

    @property
    def dedup_key(self) -> str:
        """Deterministic identity: one delivery per (swarm, member, kind, seq)."""
        return f"{self.swarm_id}|{self.member_sid}|{self.kind}|{self.seq}"


NotificationSink = Callable[[SwarmNotification], Awaitable[None]]


class NotificationHub:
    """Subscribe, fan-out, dedup, and shutdown for one swarm's notifications.

    Delivery is fire-and-forget per sink, tracked as tasks so ``close()`` can
    cancel in-flight pushes. ``emit`` requires a running event loop (every
    ``SwarmService`` call site runs inside one).
    """

    _SEEN_LIMIT = 256

    def __init__(self) -> None:
        self._sinks: list[NotificationSink] = []
        self._seen: deque[str] = deque()
        self._seen_set: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    @property
    def closed(self) -> bool:
        """True once ``close()`` ran: later emits are dropped."""
        return self._closed

    def subscribe(self, sink: NotificationSink) -> Callable[[], None]:
        """Register a sink; return the zero-arg unsubscribe callable."""
        self._sinks.append(sink)

        def unsubscribe() -> None:
            with contextlib.suppress(ValueError):
                self._sinks.remove(sink)

        return unsubscribe

    def emit(self, notification: SwarmNotification) -> bool:
        """Deliver once; False when closed or already delivered (dedup)."""
        if self._closed:
            return False
        key = notification.dedup_key
        if key in self._seen_set:
            return False
        self._remember(key)
        for sink in list(self._sinks):
            self._track(asyncio.create_task(self._deliver(sink, notification)))
        return True

    async def join(self) -> None:
        """Await every in-flight delivery (tests and orderly shutdown)."""
        while live := [task for task in self._tasks if not task.done()]:
            await asyncio.gather(*live, return_exceptions=True)

    async def close(self) -> None:
        """Cancel in-flight deliveries; every later emit is dropped."""
        self._closed = True
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    async def _deliver(
        self, sink: NotificationSink, notification: SwarmNotification
    ) -> None:
        try:
            await sink(notification)
        except Exception:
            log.exception(
                "swarm notification sink failed for %s", notification.dedup_key
            )

    def _track(self, task: asyncio.Task[None]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _remember(self, key: str) -> None:
        self._seen.append(key)
        self._seen_set.add(key)
        while len(self._seen) > self._SEEN_LIMIT:
            self._seen_set.discard(self._seen.popleft())


class SwarmNotifier:
    """Per-swarm notification identity, sequence, and deduplicated fan-out."""

    def __init__(self, swarm_id: str, owner_sid: str) -> None:
        self._swarm_id = swarm_id
        self._owner_sid = owner_sid
        self._hub = NotificationHub()
        self._seq = 0

    @property
    def hub(self) -> NotificationHub:
        """The delivery hub behind the notifier."""
        return self._hub

    def subscribe(self, sink: NotificationSink) -> Callable[[], None]:
        """Register a sink; return the zero-arg unsubscribe callable."""
        return self._hub.subscribe(sink)

    def emit(self, member: SwarmMember, kind: str, summary: str) -> bool:
        """Stamp the next seq and deliver; False when deduped or closed."""
        self._seq += 1
        return self._hub.emit(
            SwarmNotification(
                swarm_id=self._swarm_id,
                owner_sid=self._owner_sid,
                member_sid=member.session_id,
                seq=self._seq,
                kind=kind,
                summary=summary,
                member_name=member.name,
            )
        )

    async def join(self) -> None:
        """Await every in-flight delivery."""
        await self._hub.join()

    async def close(self) -> None:
        """Cancel in-flight deliveries; later emits are dropped."""
        await self._hub.close()


__all__ = [
    "NotificationHub",
    "NotificationKind",
    "NotificationSink",
    "SwarmNotification",
    "SwarmNotifier",
]
