"""Provider stream observation seam.

The fan-out itself now lives on the runtime ``EventBus`` (see ``events.py``);
this module keeps the ergonomic ``StreamSink`` callable type and a tiny
in-memory sink for tests and CLI adapters.
"""

from collections.abc import Awaitable, Callable

from sake.provider.types import StreamEvent

StreamSink = Callable[[StreamEvent], Awaitable[None] | None]


class InMemoryStreamSink:
    """Simple stream sink used by tests and CLI adapters."""

    def __init__(self) -> None:
        self.events: list[StreamEvent] = []

    def __call__(self, event: StreamEvent) -> None:
        self.events.append(event)
