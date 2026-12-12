"""Fan-out broker and frame encoder for the ``/api/events`` event stream."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from typing import Any

HEARTBEAT_SECONDS = 15.0
_QUEUE_LIMIT = 256


class SseBroker:
    """Publish/subscribe hub; each subscriber owns a bounded, drop-oldest queue."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[bytes]] = set()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def publish(self, event: dict[str, Any]) -> None:
        frame = _frame(event)
        for queue in self._subscribers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(frame)

    def subscribe(self) -> tuple[asyncio.Queue[bytes], Callable[[], None]]:
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=_QUEUE_LIMIT)
        self._subscribers.add(queue)
        return queue, lambda: self._subscribers.discard(queue)

    async def stream(self) -> AsyncGenerator[bytes, None]:
        """Frames for one client; heartbeat every ``HEARTBEAT_SECONDS``."""
        queue, unsubscribe = self.subscribe()
        try:
            yield b": connected\n\n"
            while True:
                try:
                    yield await asyncio.wait_for(queue.get(), HEARTBEAT_SECONDS)
                except TimeoutError:
                    yield b": heartbeat\n\n"
        finally:
            unsubscribe()


def _frame(event: dict[str, Any]) -> bytes:
    payload = json.dumps(event, ensure_ascii=False, default=str)
    return f"event: {event.get('type', 'message')}\ndata: {payload}\n\n".encode()
