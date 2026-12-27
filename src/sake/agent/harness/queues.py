"""Turn-boundary queue helpers for steering and follow-up messages."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal, Protocol

from sake.agent.loop.types import QueuedUserMessage, UserQueueItem
from sake.provider.types import ImageAttachment

BusyMode = Literal["steer", "follow_up"]


@dataclass(frozen=True)
class PoppedQueueItem:
    """One pending user message snapshot or popped entry."""

    text: str
    images: tuple[ImageAttachment, ...] = ()
    mode: BusyMode = "follow_up"


@dataclass(frozen=True)
class PendingSnapshot:
    """Atomic snapshot of pending messages in display order (steer, follow-up)."""

    revision: int
    items: tuple[PoppedQueueItem, ...]


class QueueHost(Protocol):
    """The queue state a :class:`AgentSession` carries."""

    _queue_lock: Lock
    steering_queue: deque[UserQueueItem]
    follow_up_queue: deque[UserQueueItem]
    queue_mode: Literal["all", "one_at_a_time"]


def _bump_rev(owner: QueueHost) -> int:
    rev = int(getattr(owner, "_queue_rev", 0)) + 1
    owner._queue_rev = rev  # type: ignore[attr-defined]
    return rev


def _pack_queue_item(
    text: str,
    images: Sequence[ImageAttachment] | None,
) -> UserQueueItem:
    plain = str(text)
    if images:
        return QueuedUserMessage(text=plain, images=tuple(images))
    return plain


def _unpack_queue_item(item: UserQueueItem, mode: BusyMode) -> PoppedQueueItem:
    if isinstance(item, QueuedUserMessage):
        return PoppedQueueItem(text=str(item.text), images=item.images, mode=mode)
    return PoppedQueueItem(text=str(item), images=(), mode=mode)


def _strip_recalled(item: UserQueueItem) -> UserQueueItem:
    if isinstance(item, QueuedUserMessage):
        return QueuedUserMessage(text=str(item.text), images=item.images)
    return str(item)


def steer(
    owner: QueueHost,
    text: str,
    *,
    images: Sequence[ImageAttachment] | None = None,
) -> None:
    """Queue a steering message for the next turn boundary."""
    with owner._queue_lock:
        owner.steering_queue.append(_pack_queue_item(text, images))
        _bump_rev(owner)


def follow_up(
    owner: QueueHost,
    text: str,
    *,
    images: Sequence[ImageAttachment] | None = None,
) -> None:
    """Queue a follow-up message after the current run would otherwise stop."""
    with owner._queue_lock:
        owner.follow_up_queue.append(_pack_queue_item(text, images))
        _bump_rev(owner)


def drain(owner: QueueHost, queue: deque[UserQueueItem]) -> list[UserQueueItem]:
    """Drain one or all queued messages according to the session queue mode."""
    with owner._queue_lock:
        if not queue:
            return []
        if owner.queue_mode == "all":
            drained = list(queue)
            queue.clear()
        else:
            drained = [queue.popleft()]
        _bump_rev(owner)
        return drained


async def drain_steering(owner: QueueHost) -> list[UserQueueItem]:
    """Drain steering messages for the loop."""
    return drain(owner, owner.steering_queue)


async def drain_follow_up(owner: QueueHost) -> list[UserQueueItem]:
    """Drain follow-up messages for the loop."""
    return drain(owner, owner.follow_up_queue)


def requeue_source(
    owner: QueueHost,
    source: Literal["steering", "follow_up"],
    items: Sequence[UserQueueItem],
) -> None:
    """Restore uninjected loop items to the front of their lane."""
    requeue_front(owner, "steer" if source == "steering" else "follow_up", items)


def requeue_front(
    owner: QueueHost,
    mode: BusyMode,
    items: Sequence[UserQueueItem],
) -> None:
    """Restore uninjected items to the front of their lane preserving FIFO order."""
    if not items:
        return
    with owner._queue_lock:
        target = owner.steering_queue if mode == "steer" else owner.follow_up_queue
        for item in reversed(items):
            target.appendleft(_strip_recalled(item))
        _bump_rev(owner)


def snapshot(owner: QueueHost) -> PendingSnapshot:
    """Return an atomic snapshot of steer then follow-up queues with revision."""
    with owner._queue_lock:
        rev = int(getattr(owner, "_queue_rev", 0))
        items = [
            *(_unpack_queue_item(item, "steer") for item in owner.steering_queue),
            *(_unpack_queue_item(item, "follow_up") for item in owner.follow_up_queue),
        ]
        return PendingSnapshot(revision=rev, items=tuple(items))


def pop_last(
    owner: QueueHost,
    *,
    expected_rev: int | None = None,
    expected_mode: BusyMode | None = None,
) -> PoppedQueueItem | None:
    """Pop the bottom displayed pending row atomically (follow-up tail, then steer)."""
    with owner._queue_lock:
        rev = int(getattr(owner, "_queue_rev", 0))
        if expected_rev is not None and rev != expected_rev:
            return None
        if owner.follow_up_queue:
            if expected_mode is not None and expected_mode != "follow_up":
                return None
            item = _unpack_queue_item(owner.follow_up_queue.pop(), "follow_up")
            _bump_rev(owner)
            return item
        if owner.steering_queue:
            if expected_mode is not None and expected_mode != "steer":
                return None
            item = _unpack_queue_item(owner.steering_queue.pop(), "steer")
            _bump_rev(owner)
            return item
        return None


def pop_next(owner: QueueHost) -> PoppedQueueItem | None:
    """Pop one next deliverable item in FIFO order (steer lane, then follow-up)."""
    with owner._queue_lock:
        if owner.steering_queue:
            item = _unpack_queue_item(owner.steering_queue.popleft(), "steer")
            _bump_rev(owner)
            return item
        if owner.follow_up_queue:
            item = _unpack_queue_item(owner.follow_up_queue.popleft(), "follow_up")
            _bump_rev(owner)
            return item
        return None


def drain_all(owner: QueueHost) -> list[PoppedQueueItem]:
    """Atomically drain both lanes (steer FIFO, then follow-up FIFO)."""
    with owner._queue_lock:
        items = [
            *(_unpack_queue_item(item, "steer") for item in owner.steering_queue),
            *(_unpack_queue_item(item, "follow_up") for item in owner.follow_up_queue),
        ]
        if items:
            owner.steering_queue.clear()
            owner.follow_up_queue.clear()
            _bump_rev(owner)
        return items


def has_pending(owner: Any) -> bool:
    """Return True when either pending queue holds at least one item."""
    lock = getattr(owner, "_queue_lock", None)
    if lock is not None:
        with lock:
            return bool(
                getattr(owner, "steering_queue", None)
                or getattr(owner, "follow_up_queue", None)
            )
    return bool(
        getattr(owner, "steering_queue", None)
        or getattr(owner, "follow_up_queue", None)
    )
