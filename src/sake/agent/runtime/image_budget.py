"""Context image budget with stepped batch eviction and monotonic cache memory."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from sake.provider.types import ImageAttachment, Message, Role

DEFAULT_IMAGE_BUDGET = 20
DEFAULT_EVICTION_STEP_PERCENT = 25
IMAGE_OMITTED_PLACEHOLDER = "[image omitted to fit context image budget]"
_APPROACHING_RATIO = 0.75


@dataclass(frozen=True)
class ImageBudgetSnapshot:
    """Summary of image budget usage and eviction state for one context build."""

    total_images: int
    kept_images: int
    evicted_images: int
    budget: int
    approaching_limit: bool

    def to_metadata(self) -> dict[str, int | bool]:
        return {
            "total_images": self.total_images,
            "kept_images": self.kept_images,
            "evicted_images": self.evicted_images,
            "budget": self.budget,
            "approaching_limit": self.approaching_limit,
        }


class ImageEvictionMemory:
    """Monotonic per-epoch record of evicted images to keep KV-cache prefixes warm."""

    def __init__(self) -> None:
        self._boundary: tuple[int | None, int | None] | None = None
        self._evicted: set[str] = set()

    def for_boundary(self, boundary: tuple[int | None, int | None]) -> set[str]:
        if self._boundary != boundary:
            self._boundary = boundary
            self._evicted = set()
        return self._evicted


def stepped_excess(
    excess: int,
    budget: int,
    step_percent: int = DEFAULT_EVICTION_STEP_PERCENT,
) -> int:
    """Round ``excess`` up to a multiple of ``step_percent``% of ``budget``."""
    if excess <= 0:
        return 0
    step = max(1, (budget * max(0, step_percent)) // 100)
    return math.ceil(excess / step) * step


def _image_key(
    msg_identity: int, message: Message, image: ImageAttachment, index: int
) -> str:
    digest = image.sha256 or image.path
    anchor = message.tool_call_id or ""
    role = message.role.value if message.role is not None else ""
    return f"{msg_identity}:{role}:{anchor}:{index}:{digest}"


def _append_omission_note(content: str | None, count: int) -> str:
    note = (
        IMAGE_OMITTED_PLACEHOLDER
        if count == 1
        else f"[{count} images omitted to fit context image budget]"
    )
    return f"{content}\n{note}" if content else note


def clamp_context_images(
    messages: Sequence[Message],
    *,
    budget: int = DEFAULT_IMAGE_BUDGET,
    step_percent: int = DEFAULT_EVICTION_STEP_PERCENT,
    eviction_memory: ImageEvictionMemory | None = None,
    boundary: tuple[int | None, int | None] = (None, None),
    message_ids: Sequence[int] | None = None,
) -> tuple[list[Message], ImageBudgetSnapshot]:
    """Evict oldest non-assistant images in stepped batches while preserving cache.

    ``budget <= 0`` disables eviction.
    """
    evicted = (
        eviction_memory.for_boundary(boundary) if eviction_memory is not None else set()
    )
    use_ids = message_ids is not None and len(message_ids) == len(messages)
    identities = (
        list(message_ids)
        if use_ids and message_ids is not None
        else list(range(len(messages)))
    )
    total = sum(
        len(msg.images)
        for msg in messages
        if msg.role is not Role.ASSISTANT and msg.images
    )
    if budget <= 0 or total == 0:
        snapshot = ImageBudgetSnapshot(
            total_images=total,
            kept_images=total,
            evicted_images=0,
            budget=budget,
            approaching_limit=False,
        )
        return list(messages), snapshot

    # Identify surviving image slots (not already evicted in this epoch).
    live_keys: list[str] = []
    for msg_id, msg in zip(identities, messages, strict=True):
        if msg.role is Role.ASSISTANT or not msg.images:
            continue
        for idx, img in enumerate(msg.images):
            key = _image_key(msg_id, msg, img, idx)
            if key not in evicted:
                live_keys.append(key)

    excess = len(live_keys) - budget
    if excess > 0:
        to_drop = min(len(live_keys), stepped_excess(excess, budget, step_percent))
        evicted.update(live_keys[:to_drop])

    result: list[Message] = []
    kept_total = 0
    evicted_total = 0
    for msg_id, msg in zip(identities, messages, strict=True):
        if msg.role is Role.ASSISTANT or not msg.images:
            result.append(msg)
            continue
        kept_imgs: list[ImageAttachment] = []
        dropped_here = 0
        for idx, img in enumerate(msg.images):
            if _image_key(msg_id, msg, img, idx) in evicted:
                dropped_here += 1
            else:
                kept_imgs.append(img)
        kept_total += len(kept_imgs)
        evicted_total += dropped_here
        if dropped_here == 0:
            result.append(msg)
        else:
            result.append(
                msg.model_copy(
                    update={
                        "images": kept_imgs,
                        "content": _append_omission_note(msg.content, dropped_here),
                    }
                )
            )

    approaching = evicted_total > 0 or (
        budget > 0 and kept_total >= math.ceil(budget * _APPROACHING_RATIO)
    )
    snapshot = ImageBudgetSnapshot(
        total_images=total,
        kept_images=kept_total,
        evicted_images=evicted_total,
        budget=budget,
        approaching_limit=approaching,
    )
    return result, snapshot
