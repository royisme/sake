"""Generic per-session turn admission + single-writer serialization.

``TurnManager`` is the one turn path every front-end drives (TUI, server
channels). It is *channel- and persona-agnostic*: it knows only "a session that
runs turns". Channel/profile routing and Envelope handling stay in the
application layer (``server/``); this module never sees an ``Envelope``.

Two things it owns, both previously duplicated across front-ends:

1. **Single-writer admission.** A turn admitted while the session is idle runs
   immediately (``PROCESS``) under a lock. A turn admitted while a run is in
   flight is *not* run as a concurrent loop — it is routed onto the session's
   turn-boundary queues (``follow_up`` by default; ``steer`` to interrupt at the
   next boundary). This ``TurnManager`` is the producer for those queues (the
   item-4 mechanism that was otherwise producer-less).
2. **Per-turn stream sink.** An optional sink attached for the duration of one
   ``PROCESS`` turn and detached in ``finally`` — so a channel sees only its own
   turn's stream.

The actual turn *body* (slash-command dispatch, ``submit_user``, rendering) is
front-end specific, so it is injected as ``on_turn`` and keyed off the admission
decision. See ``docs/design/harness-layer.md`` Part B.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Generic, TypeVar

from sake.agent.harness.queues import BusyMode
from sake.agent.harness.session import AgentSession
from sake.agent.runtime.stream import StreamSink
from sake.provider.types import ImageAttachment

T = TypeVar("T")


class AdmissionDecision(StrEnum):
    """Explicit per-session admission decision for an inbound turn."""

    PROCESS = "process"
    DROP = "drop"
    FOLLOW_UP = "follow_up"
    STEER = "steer"


@dataclass(frozen=True)
class TurnAdmission:
    """Admission result handed to the front-end's ``on_turn`` body."""

    session_id: str
    decision: AdmissionDecision
    queue_depth: int = 0


@dataclass
class TurnManager(Generic[T]):
    """Serialize turns for one ``AgentSession`` and route concurrent inbound text.

    ``steer_when_busy`` selects what a turn admitted mid-run does: the default
    (``False``) enqueues a follow-up that runs after the current run would stop
    (pi's default); ``True`` steers — interrupting the working agent at its next
    turn boundary.
    """

    session: AgentSession
    steer_when_busy: bool = False
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def session_id(self) -> str:
        return self.session.record.meta.id

    async def handle(
        self,
        text: str,
        *,
        images: Sequence[ImageAttachment] | None = None,
        on_turn: Callable[[TurnAdmission], Awaitable[T]],
        stream_sink: StreamSink | None = None,
        busy_mode: BusyMode | None = None,
        wait_when_busy: bool = False,
    ) -> T:
        """Admit ``text``/``images``, then run the front-end ``on_turn`` body.

        Idle → ``PROCESS`` under the single-writer lock (with ``stream_sink``
        attached for the turn). Busy → route onto the session's
        steer/follow-up queue and call ``on_turn`` with the non-PROCESS
        admission so the front-end can acknowledge without starting a second
        loop, unless ``wait_when_busy`` is True (wait for the lock and run as
        an independent ``PROCESS`` turn). ``busy_mode`` overrides
        ``steer_when_busy`` for this submission.
        """
        if not wait_when_busy and self._lock.locked():
            use_steer = (
                busy_mode == "steer" if busy_mode is not None else self.steer_when_busy
            )
            if use_steer:
                if images:
                    self.session.steer(text, images=images)
                else:
                    self.session.steer(text)
                depth = len(self.session.steering_queue)
                decision = AdmissionDecision.STEER
            else:
                if images:
                    self.session.follow_up(text, images=images)
                else:
                    self.session.follow_up(text)
                depth = len(self.session.follow_up_queue)
                decision = AdmissionDecision.FOLLOW_UP
            return await on_turn(
                TurnAdmission(self.session_id, decision, queue_depth=depth)
            )

        admission = TurnAdmission(self.session_id, AdmissionDecision.PROCESS)
        async with self._lock:
            sinks = self.session.session.stream_sinks
            if stream_sink is not None:
                sinks.append(stream_sink)
            try:
                return await on_turn(admission)
            finally:
                if stream_sink is not None:
                    with contextlib.suppress(ValueError):
                        sinks.remove(stream_sink)
