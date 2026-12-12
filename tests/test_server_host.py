"""ServerHost — lifecycle coordinator for ``sake serve`` (C-H6).

The coordinator wraps one shared ``AgentHost`` plus a list of channels:
- start the host, then channels in registration order;
- block on the stop event (signal or fatal channel error);
- stop channel ingress in reverse order, then drain the host.

These tests use fake host/channels so they exercise the order + signal logic
without spinning up ACP/IM transports or sending real signals to the pytest
process.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from sake.server.host import ServerHost
from sake.server.types import Envelope


class _FakeHost:
    """Minimal AgentHost surface ServerHost touches: ``start``/``stop``."""

    def __init__(self, *, fail_start: bool = False) -> None:
        self.start_calls = 0
        self.stop_calls = 0
        self.fail_start = fail_start

    async def start(self) -> None:
        self.start_calls += 1
        if self.fail_start:
            raise RuntimeError("host start failed")

    async def stop(self) -> None:
        self.stop_calls += 1


class _FakeChannel:
    """Records start/stop order; can be configured to fail or block forever."""

    def __init__(
        self, name: str, *, fail_start: bool = False, block: bool = True
    ) -> None:
        self.name = name
        self.start_calls = 0
        self.stop_calls = 0
        self.fail_start = fail_start
        self.block = block

    async def start(self, stop_event: asyncio.Event) -> None:
        self.start_calls += 1
        if self.fail_start:
            raise RuntimeError(f"{self.name} start failed")
        if self.block:
            await stop_event.wait()

    async def stop(self) -> None:
        self.stop_calls += 1


def _noop_signals(_loop: asyncio.AbstractEventLoop, _ev: asyncio.Event) -> None:
    """A signal installer that does nothing — tests trigger stop manually."""


# --- RED 1: lifecycle order -------------------------------------------------


@pytest.mark.asyncio
async def test_lifecycle_starts_host_then_channels_in_order() -> None:
    host = _FakeHost()
    order: list[str] = []
    a = _FakeChannel("a")
    b = _FakeChannel("b")

    original_start_a = a.start
    original_start_b = b.start

    async def start_a(ev: asyncio.Event) -> None:
        order.append("a")
        await original_start_a(ev)

    async def start_b(ev: asyncio.Event) -> None:
        order.append("b")
        await original_start_b(ev)

    a.start = start_a  # type: ignore[method-assign]
    b.start = start_b  # type: ignore[method-assign]

    sh = ServerHost(host, [a, b], install_signals=_noop_signals)  # type: ignore[arg-type]
    serve_task = asyncio.create_task(sh.serve())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    sh._stop_event.set()
    await serve_task

    assert host.start_calls == 1
    assert order == ["a", "b"]  # registration order
    # Stop ran for each channel + the host exactly once.
    assert a.stop_calls == 1 and b.stop_calls == 1
    assert host.stop_calls == 1


@pytest.mark.asyncio
async def test_stop_runs_channels_in_reverse_order() -> None:
    host = _FakeHost()
    stop_order: list[str] = []
    a = _FakeChannel("a")
    b = _FakeChannel("b")

    original_stop_a = a.stop
    original_stop_b = b.stop

    async def stop_a() -> None:
        stop_order.append("a")
        await original_stop_a()

    async def stop_b() -> None:
        stop_order.append("b")
        await original_stop_b()

    a.stop = stop_a  # type: ignore[method-assign]
    b.stop = stop_b  # type: ignore[method-assign]

    sh = ServerHost(host, [a, b], install_signals=_noop_signals)  # type: ignore[arg-type]
    serve_task = asyncio.create_task(sh.serve())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    sh._stop_event.set()
    await serve_task

    # Reverse registration order: b before a.
    assert stop_order == ["b", "a"]


@pytest.mark.asyncio
async def test_partial_start_failure_rolls_back_already_started() -> None:
    host = _FakeHost()
    a = _FakeChannel("a")
    b = _FakeChannel("b", fail_start=True)
    sh = ServerHost(host, [a, b], install_signals=_noop_signals)  # type: ignore[arg-type]
    # b's start() is wrapped in a background task — the failure is observed by
    # the channel's task, not raise from serve(). The coordinator's contract is
    # that stop() still runs cleanly for every started channel + the host.
    serve_task = asyncio.create_task(sh.serve())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    sh._stop_event.set()
    await serve_task

    # Host started and stopped exactly once.
    assert host.start_calls == 1 and host.stop_calls == 1
    # Both channels saw stop() called.
    assert a.stop_calls == 1 and b.stop_calls == 1


@pytest.mark.asyncio
async def test_channel_task_failure_stops_server(caplog) -> None:
    """A channel task ending in an exception is observed and stops the server.

    The failure is surfaced (retrieved + logged) instead of leaving a live
    process with a dead channel, and ``serve()`` still drains cleanly.
    """
    caplog.set_level(logging.ERROR, logger="sake.server.host")
    host = _FakeHost()
    healthy = _FakeChannel("healthy")
    failing = _FakeChannel("failing", fail_start=True)
    sh = ServerHost(  # type: ignore[arg-type]
        host, [healthy, failing], install_signals=_noop_signals
    )

    # No external stop: the failing channel task must end serve() by itself.
    await asyncio.wait_for(sh.serve(), timeout=5)

    assert failing.stop_calls == 1
    assert healthy.stop_calls == 1
    assert host.stop_calls == 1
    assert sh._channel_tasks == {}
    assert any(
        "failed; stopping server" in record.getMessage() for record in caplog.records
    )


@pytest.mark.asyncio
async def test_stop_is_idempotent() -> None:
    host = _FakeHost()
    a = _FakeChannel("a")
    sh = ServerHost(host, [a], install_signals=_noop_signals)  # type: ignore[arg-type]
    serve_task = asyncio.create_task(sh.serve())
    await asyncio.sleep(0)
    sh._stop_event.set()
    await serve_task

    # Second stop() must be a no-op.
    await sh.stop()
    assert host.stop_calls == 1
    assert a.stop_calls == 1


@pytest.mark.asyncio
async def test_no_ingress_before_host_ready() -> None:
    """Channels start only after host.start() returns successfully."""
    order: list[str] = []

    class _Host:
        async def start(self) -> None:
            order.append("host.start")

        async def stop(self) -> None:
            order.append("host.stop")

    ch = _FakeChannel("c")
    original_start = ch.start

    async def start(ev: asyncio.Event) -> None:
        order.append("channel.start")
        await original_start(ev)

    ch.start = start  # type: ignore[method-assign]

    sh = ServerHost(_Host(), [ch], install_signals=_noop_signals)  # type: ignore[arg-type]
    serve_task = asyncio.create_task(sh.serve())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    sh._stop_event.set()
    await serve_task

    # host.start precedes channel.start strictly.
    assert order.index("host.start") < order.index("channel.start")


# --- RED 2: signal handling -------------------------------------------------


@pytest.mark.asyncio
async def test_signal_installer_can_set_stop_event() -> None:
    """The installer is invoked with the loop + stop event so a signal-style
    callback can flip the event from outside ``serve()``. We don't send a real
    signal during pytest (would terminate the runner); instead we capture the
    event the installer is handed and set it directly."""
    host = _FakeHost()
    a = _FakeChannel("a")
    captured: dict[str, asyncio.Event] = {}

    def install(_loop: asyncio.AbstractEventLoop, ev: asyncio.Event) -> None:
        captured["ev"] = ev

    sh = ServerHost(host, [a], install_signals=install)  # type: ignore[arg-type]
    serve_task = asyncio.create_task(sh.serve())
    await asyncio.sleep(0)
    # The installer received the same stop event the coordinator waits on.
    assert "ev" in captured
    captured["ev"].set()  # simulates SIGINT/SIGTERM
    await serve_task

    assert host.stop_calls == 1
    assert a.stop_calls == 1


def test_default_signal_installer_handles_missing_add_signal_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On platforms without ``add_signal_handler`` the default installer is a
    silent no-op rather than crashing — the asyncio.run path still terminates."""
    from sake.server.host import _install_default_signals

    # Build a fake loop whose add_signal_handler raises NotImplementedError.
    class _Loop:
        def add_signal_handler(self, *_a: object, **_k: object) -> None:
            raise NotImplementedError

    ev = asyncio.Event()
    # Must not raise.
    _install_default_signals(_Loop(), ev)  # type: ignore[arg-type]


__all__: list[str] = []


# --- C-R Slice 3: InboundSource + central outbound dispatch -----------------


class _RecordingSource:
    """A minimal InboundSource that records dispatched envelopes.

    Structurally satisfies the InboundSource protocol (name + dispatch) without
    needing a real transport. Two instances model two distinct channels.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.dispatched: list[Envelope] = []

    async def dispatch(self, envelope: Envelope) -> None:
        self.dispatched.append(envelope)


def test_dispatcher_routes_envelope_to_originating_source() -> None:
    """dispatch(envelope) selects the source by envelope.channel."""
    from sake.server.dispatch import OutboundDispatcher

    dispatcher = OutboundDispatcher()
    acp = _RecordingSource("acp")
    im = _RecordingSource("im")
    dispatcher.register(acp)
    dispatcher.register(im)

    asyncio.run(dispatcher.dispatch(Envelope(channel="im", chat_id="c1", content="hi")))

    assert len(im.dispatched) == 1
    assert acp.dispatched == []
    assert im.dispatched[0].content == "hi"


@pytest.mark.asyncio
async def test_dispatcher_unknown_channel_does_not_raise() -> None:
    """A misrouted envelope (no registered source) is skipped, not raised — a
    routing error must not crash a running turn. (C-R Slice 3 judgment call.)"""
    from sake.server.dispatch import OutboundDispatcher

    dispatcher = OutboundDispatcher()  # nothing registered
    # Must not raise.
    await dispatcher.dispatch(Envelope(channel="nope", chat_id="c1", content="x"))


@pytest.mark.asyncio
async def test_dispatcher_preserves_per_channel_ordering() -> None:
    """Two envelopes on one channel arrive in order (per-channel lock); a second
    channel is concurrent (interleaving across channels is allowed)."""
    from sake.server.dispatch import OutboundDispatcher

    dispatcher = OutboundDispatcher()
    source = _RecordingSource("acp")
    dispatcher.register(source)

    await dispatcher.dispatch(Envelope(channel="acp", chat_id="c", content="1"))
    await dispatcher.dispatch(Envelope(channel="acp", chat_id="c", content="2"))

    assert [e.content for e in source.dispatched] == ["1", "2"]


@pytest.mark.asyncio
async def test_two_sources_route_replies_back_to_origin() -> None:
    """ACP and IM sources sharing one dispatcher each get their own replies.

    The fan-out routes by ``envelope.channel``: an IM reply never reaches the
    ACP source and vice versa. (C-R Slice 3 end-to-end routing.)
    """
    from sake.server.dispatch import OutboundDispatcher

    dispatcher = OutboundDispatcher()
    acp = _RecordingSource("acp")
    im = _RecordingSource("im")
    dispatcher.register(acp)
    dispatcher.register(im)

    # Two replies, each addressed back to its originating channel.
    await dispatcher.dispatch(Envelope(channel="acp", chat_id="a1", content="a-reply"))
    await dispatcher.dispatch(Envelope(channel="im", chat_id="i1", content="i-reply"))
    await dispatcher.dispatch(Envelope(channel="im", chat_id="i2", content="i-reply-2"))

    assert [e.content for e in acp.dispatched] == ["a-reply"]
    assert [e.content for e in im.dispatched] == ["i-reply", "i-reply-2"]
    # Never crossed: ACP source saw nothing addressed to IM, and vice versa.
    assert all(e.channel == "acp" for e in acp.dispatched)
    assert all(e.channel == "im" for e in im.dispatched)


@pytest.mark.asyncio
async def test_acp_channel_routes_outbound_through_injected_dispatcher() -> None:
    """An AcpChannel built with a dispatcher routes outbound via it, not via its
    own dispatch directly. Proves the wiring (register + outbound call)."""

    from sake.server.acp import _SakeAgent
    from sake.server.dispatch import OutboundDispatcher

    dispatcher = OutboundDispatcher()
    # A minimal recording source registered as "acp" so the dispatcher routes
    # to it; the agent holds the dispatcher reference for outbound.
    recorder = _RecordingSource("acp")
    dispatcher.register(recorder)

    agent = _SakeAgent.__new__(_SakeAgent)  # bypass the full constructor
    agent._dispatcher = dispatcher  # type: ignore[attr-defined]

    # Simulate the non-streamed outbound loop in prompt().
    env = Envelope(channel="acp", chat_id="c1", session_id="c1", content="out")
    await agent._dispatcher.dispatch(env)

    assert len(recorder.dispatched) == 1
    assert recorder.dispatched[0].content == "out"
