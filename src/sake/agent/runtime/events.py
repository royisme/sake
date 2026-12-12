"""Unified runtime event bus.

One subscribe/emit mechanism that converges the former ``StreamRelay``,
``ToolEventRelay``, and the loop's tape-only lifecycle events into a single
channel. Subscribers may *observe* (return ``None``) or *rewrite* (return a
replacement event) — the reducer capability that future hooks, approval, and
cancellation build on. See ``docs/design/agent-runtime.md``.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

EventHandler = Callable[[Any], Any | Awaitable[Any]]

logger = logging.getLogger(__name__)


@dataclass
class RuntimeEvent:
    """A named lifecycle/observability event, persisted to tape.

    Carries the loop's former ``(event_type, data)`` pairs as one typed carrier
    rather than a class per event. ponytail: split into per-kind classes only
    when a subscriber needs to match a specific kind.
    """

    type: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ApprovalOption:
    """One selectable approval outcome exposed to any front-end."""

    value: str
    label: str
    kind: str = "allow_once"


@dataclass
class ApprovalRequest:
    """Tool approval request carried through the runtime bus."""

    request_id: str
    tool_name: str
    tool_call_id: str
    side_effect: str
    permission: str
    arguments_summary: str
    options: list[ApprovalOption]
    timeout_seconds: float = 60.0
    _future: asyncio.Future[str] | None = field(default=None, init=False, repr=False)

    def bind(self) -> ApprovalRequest:
        """Attach this request to the current event loop."""
        if self._future is None:
            self._future = asyncio.get_running_loop().create_future()
        return self

    def resolve(self, value: str) -> None:
        """Resolve the request if it is still pending."""
        if self._future is None:
            self.bind()
        assert self._future is not None
        if not self._future.done():
            self._future.set_result(value)

    async def wait(self) -> str:
        """Wait for a channel response."""
        if self._future is None:
            self.bind()
        assert self._future is not None
        return await asyncio.wait_for(self._future, self.timeout_seconds)

    def cancel(self) -> None:
        """Cancel a pending request so a late resolver is a no-op."""
        if self._future is not None and not self._future.done():
            self._future.cancel()


@dataclass
class BeforeToolCall:
    """Reducer event emitted after validation and path confinement."""

    tool_call_id: str
    tool_name: str
    arguments: Any
    decision: Any | None = None


@dataclass(frozen=True)
class PromptSuggestion:
    """Advisory next-prompt text for an attached composer. Never taped."""

    session_id: str
    anchor: int
    text: str

    @staticmethod
    def anchor_of(tape: Any) -> int | None:
        """Return the id of the last user entry in ``tape``'s active lineage."""
        if tape is None:
            return None
        for entry in reversed(tape.lineage()):
            if getattr(entry, "kind_value", None) == "user":
                return int(entry.id)
        return None


@dataclass
class AfterToolCall:
    """Reducer event emitted before a tool result is taped."""

    tool_call_id: str
    tool_name: str
    result: Any


class EventBus:
    """Fan-out + reducer for runtime events.

    Subscribers run in registration order. A subscriber that returns an object
    replaces the event for later subscribers and for ``emit()``'s return value
    (the reducer pattern); returning ``None`` observes without changing it. Sync
    and async subscribers are both supported. Subscriber exceptions are isolated,
    logged at ERROR, and recorded in the bounded ``errors`` list so one bad sink
    cannot break the loop without leaving a trace.
    """

    # Keep the tail of the error log: enough for diagnosis without growing
    # without bound across a long-lived session.
    _MAX_ERRORS = 100

    def __init__(self) -> None:
        self._subscribers: list[tuple[type | None, EventHandler]] = []
        self.errors: list[str] = []

    def has_listener(self, event_type: type) -> bool:
        """Return whether a subscriber is explicitly registered for ``event_type``."""
        return any(
            registered is not None and registered == event_type
            for registered, _ in self._subscribers
        )

    def subscribe(
        self, handler: EventHandler, *, event_type: type | None = None
    ) -> Callable[[], None]:
        """Register ``handler``; return a zero-arg unsubscribe callable.

        When ``event_type`` is given the handler only sees events that are
        instances of it.
        """
        entry = (event_type, handler)
        self._subscribers.append(entry)

        def unsubscribe() -> None:
            with contextlib.suppress(ValueError):
                self._subscribers.remove(entry)

        return unsubscribe

    async def emit(self, event: Any) -> Any:
        """Dispatch ``event`` to matching subscribers; return the final event."""
        event, _ = await self._dispatch(event)
        return event

    async def emit_tracked(self, event: Any) -> tuple[Any, bool]:
        """Dispatch ``event``; return it plus whether any matching subscriber
        ran without raising."""
        return await self._dispatch(event)

    async def _dispatch(self, event: Any) -> tuple[Any, bool]:
        handled = False
        for event_type, handler in list(self._subscribers):
            if event_type is not None and not isinstance(event, event_type):
                continue
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as exc:
                self._record_error(handler, event, exc)
                continue
            handled = True
            if result is not None:
                event = result
        return event, handled

    def _record_error(self, handler: EventHandler, event: Any, exc: Exception) -> None:
        """Log a swallowed handler failure and keep only the last N errors."""
        name = getattr(handler, "__name__", handler)
        logger.error(
            "event handler %r failed for %s: %s",
            name,
            type(event).__name__,
            exc,
            exc_info=exc,
        )
        self.errors.append(f"{name!r}: {exc}")
        if len(self.errors) > self._MAX_ERRORS:
            del self.errors[: len(self.errors) - self._MAX_ERRORS]
