"""Server-host coordinator — ordered start/stop + signal handling for `sake serve`.

Phase C-H6. ``ServerHost`` is the lifecycle coordinator that wraps one shared
``AgentHost`` plus a list of channels. Channels are started in registration
order and stopped in reverse order; on SIGINT/SIGTERM the coordinator stops
ingress first, then drains/cancels the host, and returns cleanly. This is the
service-mode parallel of the TUI's ``on_mount``/``on_unmount`` host wiring.

This module imports only ``sake.host`` and stdlib + ``asyncio``. It must not
import a specific channel implementation — channels are passed in by the
composition root (``cli.py::serve``), which keeps ``server/host.py`` channel-
agnostic and lets new channels (C-C) drop in without touching this file.
"""

from __future__ import annotations

import asyncio
import logging
import signal
from collections.abc import Awaitable, Callable
from contextlib import suppress
from functools import partial
from typing import Protocol

from sake.host import AgentHost

log = logging.getLogger(__name__)


class LifecycleChannel(Protocol):
    """Minimal channel surface ServerHost coordinates: ``start``/``stop`` only.

    Distinct from ``server.types.Channel`` (Envelope/transport API); this one is
    just the lifecycle methods the coordinator needs to start/stop in order.
    """

    async def start(self, stop_event: asyncio.Event) -> None:
        """Run until ``stop_event`` is set (e.g. wait, accept inbound, …)."""

    async def stop(self) -> None:
        """Release any acquired transport resources. Idempotent."""


# Back-compat alias: earlier drafts used the bare name ``Channel`` here.
Channel = LifecycleChannel


SignalHandlerInstaller = Callable[[asyncio.AbstractEventLoop, asyncio.Event], None]


class ServerHost:
    """Lifecycle coordinator over one ``AgentHost`` and N channels.

    Behavior (spec §Lifecycle):
      Start: ``host.start()`` → channels in registration order → block until
      ``stop_event`` fires (signal or fatal channel error).
      Stop: stop channel ingress in reverse order → ``host.stop()`` →
      flush/return.
      Partial-start failure: stop the already-started channels in reverse
      order and stop the host. No partially live service remains.

    Tests inject ``install_signals`` (no real signals are sent during pytest);
    production calls the default that installs SIGINT/SIGTERM via
    ``loop.add_signal_handler`` where available, falling back to a no-op on
    platforms that don't support it (Windows in some setups).
    """

    def __init__(
        self,
        host: AgentHost,
        channels: list[LifecycleChannel],
        *,
        install_signals: SignalHandlerInstaller | None = None,
    ) -> None:
        self.host = host
        self.channels = list(channels)
        self._install_signals = install_signals or _install_default_signals
        self._stop_event = asyncio.Event()
        self._started: list[LifecycleChannel] = []
        self._channel_tasks: dict[LifecycleChannel, asyncio.Task[None]] = {}
        self._stopped = False

    async def serve(self) -> None:
        """Start, block on the stop event, then drain. The one async entry."""
        loop = asyncio.get_running_loop()
        self._install_signals(loop, self._stop_event)
        try:
            await self._start()
            await self._stop_event.wait()
        finally:
            await self.stop()

    async def _start(self) -> None:
        """Start the host then channels in registration order.

        A channel failure during start triggers an ordered rollback so no
        partially live service remains. Channel ``start`` may either block
        (poll/socket loops) or return after wiring (stdio); in both cases the
        coordinator wraps the call in a background task so a long-running
        ``start`` does not stall registration of the next channel.
        """
        await self.host.start()
        for ch in self.channels:
            try:
                # Channels that block in start() must be run as tasks; we don't
                # know which kind a given channel is, so always background it.
                task = asyncio.create_task(
                    ch.start(self._stop_event), name=f"channel-{type(ch).__name__}"
                )
            except Exception:
                await self._rollback_start()
                raise
            task.add_done_callback(partial(self._on_channel_done, ch))
            self._channel_tasks[ch] = task
            self._started.append(ch)

    def _on_channel_done(self, ch: LifecycleChannel, task: asyncio.Task[None]) -> None:
        """Surface a channel task that ended: a failure is fatal, not silent.

        The exception is retrieved here so asyncio does not leave it dangling;
        the stop event is then set so ``serve`` drains instead of keeping a
        live process around a dead channel.
        """
        self._channel_tasks.pop(ch, None)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is None:
            return
        log.error("Channel %s failed; stopping server", type(ch).__name__, exc_info=exc)
        self._stop_event.set()

    async def _wait_channel_tasks(self) -> None:
        """Await channel tasks so their exceptions are retrieved and logged."""
        tasks = list(self._channel_tasks.values())
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._channel_tasks.clear()

    async def _rollback_start(self) -> None:
        """Stop already-started channels in reverse order; stop the host."""
        self._stop_event.set()
        for ch in reversed(self._started):
            with suppress(Exception):
                await ch.stop()
        await self._wait_channel_tasks()
        self._started.clear()
        with suppress(Exception):
            await self.host.stop()

    async def stop(self) -> None:
        """Stop channel ingress (reverse order), then drain the host."""
        if self._stopped:
            return
        self._stopped = True
        self._stop_event.set()
        for ch in reversed(self._started):
            with suppress(Exception):
                await ch.stop()
        await self._wait_channel_tasks()
        self._started.clear()
        with suppress(Exception):
            await self.host.stop()


def _install_default_signals(
    loop: asyncio.AbstractEventLoop, stop_event: asyncio.Event
) -> None:
    """Wire SIGINT/SIGTERM to set ``stop_event`` (best-effort, platform-aware).

    ``loop.add_signal_handler`` is the Unix path; on platforms without it (some
    Windows configurations) we silently fall back to no-op and rely on the
    caller's KeyboardInterrupt handling — which still terminates the asyncio
    run, just less gracefully.
    """

    def _set_stop() -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, _set_stop)


__all__ = ["Channel", "LifecycleChannel", "ServerHost", "SignalHandlerInstaller"]


async def _join_when_signaled(coro: Awaitable[None], stop_event: asyncio.Event) -> None:
    """(Reserved for future channel helpers — kept for forward compatibility.)"""
    task = asyncio.create_task(coro)  # type: ignore[arg-type]
    wait = asyncio.create_task(stop_event.wait())
    await asyncio.wait({task, wait}, return_when=asyncio.FIRST_COMPLETED)
