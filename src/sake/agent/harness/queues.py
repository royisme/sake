"""Turn-boundary queue helpers for steering and follow-up messages."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from threading import Lock
from typing import Literal, Protocol

from sake.agent.loop.types import QueuedUserMessage, UserQueueItem
from sake.provider.types import ImageAttachment


class QueueHost(Protocol):
    """The queue state a :class:`AgentSession` carries.

    Structural: ``AgentSession`` satisfies it without declaring so. Members are
    named by call-site need only (the deletion-test slice of the session
    surface this module touches).
    """

    _queue_lock: Lock
    steering_queue: deque[UserQueueItem]
    follow_up_queue: deque[UserQueueItem]
    queue_mode: Literal["all", "one_at_a_time"]


def _pack_queue_item(
    text: str,
    images: Sequence[ImageAttachment] | None,
) -> UserQueueItem:
    if images:
        return QueuedUserMessage(text=text, images=tuple(images))
    return text


def steer(
    owner: QueueHost,
    text: str,
    *,
    images: Sequence[ImageAttachment] | None = None,
) -> None:
    """Queue a steering message for the next turn boundary."""
    with owner._queue_lock:
        owner.steering_queue.append(_pack_queue_item(text, images))


def follow_up(
    owner: QueueHost,
    text: str,
    *,
    images: Sequence[ImageAttachment] | None = None,
) -> None:
    """Queue a follow-up message after the current run would otherwise stop."""
    with owner._queue_lock:
        owner.follow_up_queue.append(_pack_queue_item(text, images))


def drain(owner: QueueHost, queue: deque[UserQueueItem]) -> list[UserQueueItem]:
    """Drain one or all queued messages according to the session queue mode."""
    with owner._queue_lock:
        if not queue:
            return []
        if owner.queue_mode == "all":
            drained = list(queue)
            queue.clear()
            return drained
        return [queue.popleft()]


async def drain_steering(owner: QueueHost) -> list[UserQueueItem]:
    """Drain steering messages for the loop."""
    return drain(owner, owner.steering_queue)


async def drain_follow_up(owner: QueueHost) -> list[UserQueueItem]:
    """Drain follow-up messages for the loop."""
    return drain(owner, owner.follow_up_queue)
