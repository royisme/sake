"""Runtime context assembly from prompt, memory, tape, and tools."""

import asyncio
import hashlib
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache

from sake.agent.loop import RuntimeContext
from sake.agent.runtime.context_projection import (
    RuntimeContextProjection,
    RuntimeContextState,
)
from sake.agent.runtime.image_budget import ImageEvictionMemory, clamp_context_images
from sake.agent.runtime.surface import entries_to_messages
from sake.agent.runtime.tape import InMemoryTape, TapeEntry, TapeEntryKind
from sake.agent.runtime.tokens import estimate_text_tokens
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolRegistry
from sake.provider.types import Message, Role

AttachmentDigest = tuple[tuple[int, str], ...]
_USAGE_ATTACHMENT_LIMIT = 32


def attachment_digest(attachments: Mapping[int, str]) -> AttachmentDigest:
    """Return a compact, order-stable fingerprint of per-entry attachments."""
    return tuple(
        sorted(
            (entry_id, hashlib.sha256(text.encode()).hexdigest()[:16])
            for entry_id, text in attachments.items()
        )
    )


@lru_cache(maxsize=256)
def _count_tokens(text: str, model: str | None) -> int:
    return estimate_text_tokens(text, model)


def _tail_start(text: str, token_cap: int, model: str | None) -> int:
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi) // 2
        if _count_tokens(text[mid:], model) <= token_cap:
            hi = mid
        else:
            lo = mid + 1
    return lo


class ContextBuilder:
    """Build provider-ready context for a runtime session."""

    def __init__(
        self,
        config: RuntimeConfig,
        tape: InMemoryTape,
        tools: ToolRegistry,
        *,
        context_projection: RuntimeContextProjection | None = None,
        runtime_state: RuntimeContextState | None = None,
        token_model: str | None = None,
        memory_attachment_resolver: (
            Callable[[Sequence[TapeEntry]], Mapping[int, str]] | None
        ) = None,
    ) -> None:
        self.config = config
        self.tape = tape
        self.tools = tools
        self.context_projection = context_projection
        self.runtime_state = runtime_state
        self.token_model = token_model
        self.memory_attachment_resolver = memory_attachment_resolver
        self.last_static_signature: tuple[object, ...] | None = None
        self.last_attachments: dict[int, str] = {}
        self.usage_attachments: dict[int, AttachmentDigest] = {}
        self.reminders: list[tuple[int, str]] = []
        self._anchor_revision: int | None = None
        self._anchored_tape_len: int | None = None
        self._anchored_boundary: tuple[int | None, int | None] | None = None
        self._image_eviction = ImageEvictionMemory()

    def record_usage_attachments(self, usage_entry_id: int) -> None:
        """Remember which attachments the request behind a USAGE entry carried."""
        self.usage_attachments[usage_entry_id] = attachment_digest(
            self.last_attachments
        )
        while len(self.usage_attachments) > _USAGE_ATTACHMENT_LIMIT:
            del self.usage_attachments[next(iter(self.usage_attachments))]

    async def build(self) -> RuntimeContext:
        """Build messages and model-visible tool specs."""
        self.last_static_signature = self.static_signature()
        messages = []
        system_content = self._system_content()
        if system_content:
            messages.append(Message(role=Role.SYSTEM, content=system_content))
        projected = self.tape.provider_entries()
        first_id = projected[0].id if projected else None
        compaction_id = next(
            (
                entry.id
                for entry in reversed(projected)
                if entry.kind_value == TapeEntryKind.COMPACTION
            ),
            None,
        )
        boundary = (first_id, compaction_id)
        attachments = (
            await asyncio.to_thread(self.memory_attachment_resolver, projected)
            if self.memory_attachment_resolver is not None
            else None
        )
        self.last_attachments = dict(attachments or {})
        tape_messages = entries_to_messages(projected, memory_attachments=attachments)
        msg_entry_ids = [
            entry.id
            for entry in projected
            if entry.kind_value
            in (
                TapeEntryKind.SYSTEM,
                TapeEntryKind.USER,
                TapeEntryKind.ASSISTANT,
                TapeEntryKind.TOOL_RESULT,
                TapeEntryKind.COMPACTION,
            )
        ]
        clamped_tape, image_budget = clamp_context_images(
            tape_messages,
            budget=self.config.max_context_images,
            step_percent=self.config.image_eviction_step_percent,
            eviction_memory=self._image_eviction,
            boundary=boundary,
            message_ids=msg_entry_ids,
        )
        messages.extend(self._with_reminders(clamped_tape, boundary=boundary))
        return RuntimeContext(
            messages=messages,
            tool_specs=self.tools.model_specs(),
            metadata={
                "workspace": str(self.config.workspace),
                "image_budget": image_budget.to_metadata(),
            },
        )

    def _with_reminders(
        self,
        tape_messages: Sequence[Message],
        *,
        boundary: tuple[int | None, int | None] = (None, None),
    ) -> list[Message]:
        projection = self.context_projection
        if projection is None or self.runtime_state is None:
            return list(tape_messages)
        # Compaction, handoff, or rewind rewrites the visible prefix (even when
        # the message count stays equal, e.g. 1 message replaced by 1 summary),
        # so re-anchor whenever the tape shrinks or the visible boundary changes.
        if self._anchored_tape_len is not None and (
            len(tape_messages) < self._anchored_tape_len
            or boundary != self._anchored_boundary
        ):
            projection.reset()
        if self._anchor_revision != projection.revision:
            self.reminders.clear()
            self._anchor_revision = projection.revision
        self._anchored_tape_len = len(tape_messages)
        self._anchored_boundary = boundary
        delta = projection.diff_and_commit(self.runtime_state)
        if delta.rendered_reminder:
            self.reminders.append((len(tape_messages), delta.rendered_reminder))
        if not self.reminders:
            return list(tape_messages)
        messages = list(tape_messages)
        for offset, (index, text) in enumerate(self.reminders):
            # Each reminder stays pinned after the tape message it followed, so
            # earlier reminders never shift and the cached prefix is reused.
            messages.insert(
                min(index + offset, len(messages)),
                Message(role=Role.USER, content=text),
            )
        return messages

    def _system_content(self) -> str:
        return "\n\n".join(section for section in self.static_sections() if section)

    def static_signature(self) -> tuple[object, ...]:
        """Return the model-visible inputs excluded from the replay tape."""
        return (
            *self.static_sections(),
            tuple(self.tools.model_specs()),
        )

    def static_sections(self) -> tuple[str, str, str]:
        """Return the model-visible sections assembled into the system message."""
        return (
            self._tail_cap(
                self.config.system_prompt,
                self.config.system_prompt_token_cap,
                self.token_model,
            ),
            self._tail_cap(
                self.config.goal_context,
                self.config.goal_context_token_cap,
                self.token_model,
            ),
            self._tail_cap(
                self.config.task_ledger_context,
                self.config.task_ledger_token_cap,
            ),
        )

    @staticmethod
    def _tail_cap(text: str, token_cap: int, model: str | None = None) -> str:
        """Tail-preserving token cap.

        When a section exceeds ``token_cap``, keep its TAIL — the end of a
        system prompt / goal / task ledger is usually the most operative part
        (latest directives, current goal, current tasks). Token counts come
        from ``estimate_text_tokens`` (tiktoken when available, else the
        ASCII/CJK heuristic) so CJK-heavy sections are cut accurately. No-op
        when under the cap.
        """
        total = _count_tokens(text, model)
        if total <= token_cap:
            return text
        start = _tail_start(text, token_cap, model)
        if start > 0 and text[start - 1] != "\n":
            nl = text.find("\n", start)
            if nl != -1 and nl + 1 < len(text):
                start = nl + 1
        kept = text[start:]
        dropped = total - _count_tokens(kept, model)
        return f"…[{dropped:,} earlier tokens truncated]\n" + kept
