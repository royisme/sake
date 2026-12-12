"""Central outbound dispatcher.

Single fan-out point for outbound envelopes: each envelope routes back to its
originating transport by ``envelope.channel``. Ordering is per
``(channel, chat_id)``: two replies to one chat never interleave, while a slow
or 429-backing-off chat never head-of-line blocks another chat (cross-chat
dispatch is concurrent).

Layering: imports only ``server.types`` (Envelope, InboundSource). It must not
import ``sake.app`` (the layering guard AST-scans ``server/*.py``).
"""

from __future__ import annotations

import asyncio
import logging

from sake.server.types import Envelope, InboundSource

log = logging.getLogger(__name__)


class OutboundDispatcher:
    """Registry of ``InboundSource``s + single fan-out for outbound envelopes.

    Routes each envelope back to its originating transport by ``channel``. An
    envelope whose channel has no registered source is SKIPPED (logged), not
    raised — a routing error must not take down a running turn.
    """

    def __init__(self) -> None:
        self._sources: dict[str, InboundSource] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    def register(self, source: InboundSource) -> None:
        """Register an inbound source under its ``name``."""
        self._sources[source.name] = source

    def unregister(self, name: str) -> None:
        """Drop a source and every ordering lock held for its channel."""
        self._sources.pop(name, None)
        for key in [key for key in self._locks if key[0] == name]:
            del self._locks[key]

    def get(self, channel: str) -> InboundSource | None:
        """Return the registered source for ``channel``, or None (test seam)."""
        return self._sources.get(channel)

    def _lock_for(self, channel: str, chat_id: str) -> asyncio.Lock:
        key = (channel, chat_id)
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    async def dispatch(self, envelope: Envelope) -> None:
        """Route one outbound envelope to its originating source.

        Per-``(channel, chat_id)`` ordering; cross-chat dispatch is concurrent.
        Unknown channel → skip (no raise).
        """
        source = self._sources.get(envelope.channel)
        if source is None:
            # Misrouted envelope: drop rather than crash a running turn — but
            # never silently, a lost outbound reply must leave a trace.
            log.warning(
                "dropping outbound envelope for unknown channel %r (chat_id=%s)",
                envelope.channel,
                envelope.chat_id,
            )
            return
        async with self._lock_for(envelope.channel, envelope.chat_id):
            await source.dispatch(envelope)
