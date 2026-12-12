"""Channel boundary types for the resident server layer."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from sake.host.types import Source


@dataclass(frozen=True)
class Envelope:
    """Normalized message crossing the channel/application boundary."""

    channel: str
    chat_id: str
    content: str
    session_id: str | None = None
    media: tuple[dict[str, Any], ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # C-R Slice 1: origin tag. Defaults to ``user`` so existing callers and the
    # TUI are unchanged; channel adapters set the real human/origin value.
    source: Source = Source.USER


InboundHandler = Callable[[Envelope], Awaitable[list[Envelope]]]


class Channel(Protocol):
    """Minimal interface implemented by external surfaces."""

    name: str
    needs_debounce: bool

    async def start(self, stop_event: asyncio.Event) -> None:
        """Start receiving inbound messages until ``stop_event`` is set."""
        ...

    async def stop(self) -> None:
        """Stop the channel and release external resources."""
        ...

    async def dispatch(self, envelope: Envelope) -> None:
        """Send one outbound envelope over the channel's I/O surface."""
        ...


class InboundSource(Protocol):
    """A transport-bound source whose replies route back to it (C-R Slice 3).

    A subset of ``Channel`` (just ``name`` + ``dispatch``): only the routing
    surface the outbound dispatcher needs. A ``Channel`` structurally satisfies
    this, so ``AcpChannel`` and future IM channels (arriving with C-C, modelled
    on Hermes) need no changes to be registered. The TUI is NOT an
    ``InboundSource`` — it calls the host directly and is never registered.
    The C-S scheduler will register as one.
    """

    name: str

    async def dispatch(self, envelope: Envelope) -> None:
        """Send one outbound envelope over this source's I/O surface."""
        ...


@dataclass(frozen=True)
class ChannelBinding:
    """Owner-authored binding of one profile directory to one channel."""

    agent_dir: Path
    channel: str
