"""Tests for the Telegram long-polling channel (C-C Slice 2)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from sake.config import TelegramPolicy
from sake.host.types import Source
from sake.server.dispatch import OutboundDispatcher
from sake.server.telegram import TelegramNetworkError
from sake.server.telegram.channel import TelegramChannel
from sake.server.types import Envelope

BOT_ID = 100


def _update(
    update_id: int,
    *,
    text: str | None = "hello",
    from_id: int = 1,
    chat_id: int = 200,
    chat_type: str = "private",
    message: bool = True,
    entities: list[dict[str, Any]] | None = None,
    reply_to_message: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Telegram update dict for testing."""
    update: dict[str, Any] = {"update_id": update_id}
    if message:
        msg: dict[str, Any] = {
            "message_id": update_id,
            "from": {"id": from_id, "first_name": "Tester"},
            "chat": {"id": chat_id, "type": chat_type},
        }
        if text is not None:
            msg["text"] = text
        if entities is not None:
            msg["entities"] = entities
        if reply_to_message is not None:
            msg["reply_to_message"] = reply_to_message
        update["message"] = msg
    return update


class FakeApi:
    """In-memory TelegramApi double driven by scripted get_updates batches.

    ``batches`` is a list of lists: each call to ``get_updates`` returns the
    next batch. When the script is exhausted, ``get_updates`` blocks on an
    ``asyncio.Event`` so the poll loop parks until stop.
    """

    def __init__(self, batches: list[list[dict[str, Any]]] | None = None) -> None:
        self._batches = list(batches) if batches else []
        self._exhausted = asyncio.Event()
        self.sent_messages: list[tuple[str, str]] = []
        self.chat_actions: list[str] = []
        self.closed = False
        self.get_me_result: dict[str, Any] = {"id": BOT_ID, "username": "testbot"}
        self.get_updates_calls: list[tuple[int | None, int]] = []
        self.callback_answers: list[tuple[str, str | None]] = []
        self.edits: list[dict[str, Any]] = []

    async def get_me(self) -> dict[str, Any]:
        return self.get_me_result

    async def get_updates(
        self, offset: int | None, timeout: int = 50
    ) -> list[dict[str, Any]]:
        self.get_updates_calls.append((offset, timeout))
        if self._batches:
            return self._batches.pop(0)
        # Script exhausted: park until the test releases.
        await self._exhausted.wait()
        return []

    async def send_message(
        self,
        chat_id: str,
        text: str,
        *,
        parse_mode: str | None = None,
        reply_to: int | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.sent_messages.append((chat_id, text))
        return {"message_id": 1}

    async def send_chat_action(self, chat_id: str, action: str = "typing") -> None:
        self.chat_actions.append(chat_id)

    async def answer_callback_query(
        self, callback_query_id: str, text: str | None = None
    ) -> None:
        self.callback_answers.append((callback_query_id, text))

    async def edit_message_text(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        *,
        reply_markup: dict[str, Any] | None = None,
    ) -> None:
        self.edits.append({"chat_id": chat_id, "message_id": message_id, "text": text})

    async def close(self) -> None:
        self.closed = True

    def release_exhausted(self) -> None:
        """Unblock the parked get_updates call (script exhausted)."""
        self._exhausted.set()


class FakeApiWithErrors(FakeApi):
    """FakeApi that raises TelegramNetworkError on the first N get_updates calls."""

    def __init__(
        self,
        error_times: int = 1,
        batches: list[list[dict[str, Any]]] | None = None,
    ) -> None:
        super().__init__(batches)
        self._error_times = error_times

    async def get_updates(
        self, offset: int | None, timeout: int = 50
    ) -> list[dict[str, Any]]:
        self.get_updates_calls.append((offset, timeout))
        if self._error_times > 0:
            self._error_times -= 1
            raise TelegramNetworkError("simulated network error")
        if self._batches:
            return self._batches.pop(0)
        await self._exhausted.wait()
        return []


class StubHost:
    """Minimal host stub for serve wiring tests."""

    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


# --- helpers ---------------------------------------------------------------


def _channel(
    api: FakeApi,
    handler: Any = None,
    *,
    policy: TelegramPolicy | None = None,
    dispatcher: OutboundDispatcher | None = None,
) -> TelegramChannel:
    if handler is None:

        async def handler(env: Envelope) -> list[Envelope]:
            return [Envelope(channel="telegram", chat_id=env.chat_id, content="reply")]

    if policy is None:
        policy = TelegramPolicy(allowed_users=[1])

    return TelegramChannel(api, handler, policy=policy, dispatcher=dispatcher)


async def _start_and_stop(channel: TelegramChannel, api: FakeApi) -> None:
    """Run start() in a task, let it process batches, then stop.

    Waits for handler tasks to complete before stopping so assertions on
    handler-invocation state are reliable.
    """
    stop_event = asyncio.Event()
    task = asyncio.create_task(channel.start(stop_event))
    # Give the channel time to process batches and park on the exhausted event.
    await asyncio.sleep(0.1)
    stop_event.set()
    api.release_exhausted()
    await asyncio.wait_for(task, timeout=5)
    # Allow handler tasks to finish before stop() cancels them.
    await asyncio.sleep(0.05)
    await channel.stop()


# --- inbound text update -> handler receives well-formed Envelope ------------


@pytest.mark.asyncio
async def test_inbound_text_update_handler_receives_envelope() -> None:
    received: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        received.append(env)
        return [Envelope(channel="telegram", chat_id=env.chat_id, content="reply")]

    # First batch: empty cold-start flush. Second batch: the real update.
    api = FakeApi(batches=[[], [_update(1, text="hello", from_id=1, chat_id=200)]])
    channel = _channel(api, handler)
    await _start_and_stop(channel, api)

    assert len(received) == 1
    env = received[0]
    assert env.channel == "telegram"
    assert env.chat_id == "200"
    assert env.content == "hello"
    assert env.metadata["user_id"] == 1
    assert env.metadata["user_name"] == "Tester"
    assert env.metadata["message_id"] == 1
    assert env.source == Source.USER

    # Reply was dispatched via self.dispatch -> send_formatted -> send_message.
    assert ("200", "reply") in api.sent_messages


# --- allowlist tests --------------------------------------------------------


@pytest.mark.asyncio
async def test_allowlist_unlisted_user_dropped() -> None:
    called: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        called.append(env)
        return []

    api = FakeApi(batches=[[], [_update(1, from_id=999)]])
    channel = _channel(api, handler, policy=TelegramPolicy(allowed_users=[1]))
    await _start_and_stop(channel, api)

    assert called == []


@pytest.mark.asyncio
async def test_denied_dm_logs_actionable_user_id_and_hint(caplog) -> None:
    caplog.set_level(logging.INFO, logger="sake.server.telegram.channel")

    api = FakeApi(batches=[[], [_update(1, from_id=999)]])
    channel = _channel(api, policy=TelegramPolicy(allowed_users=[1]))
    await _start_and_stop(channel, api)

    record = next(
        record
        for record in caplog.records
        if record.message.startswith("Telegram inbound denied:")
    )
    assert record.levelno == logging.WARNING
    assert "user_id=999" in record.message
    assert "sake telegram allow" in record.message


@pytest.mark.asyncio
async def test_mention_required_group_denial_logs_info_without_hint(caplog) -> None:
    caplog.set_level(logging.INFO, logger="sake.server.telegram.channel")

    policy = TelegramPolicy(
        allowed_users=[1],
        group_allowed_chats=[300],
        require_mention=True,
    )
    api = FakeApi(
        batches=[
            [],
            [_update(1, from_id=1, chat_id=300, chat_type="supergroup")],
        ]
    )
    channel = _channel(api, policy=policy)
    await _start_and_stop(channel, api)

    record = next(
        record
        for record in caplog.records
        if record.message.startswith("Telegram inbound denied:")
    )
    assert record.levelno == logging.INFO
    assert "mention-required" in record.message
    assert "sake telegram allow" not in record.message


@pytest.mark.asyncio
async def test_allowlist_listed_user_passes() -> None:
    called: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        called.append(env)
        return []

    api = FakeApi(batches=[[], [_update(1, from_id=42)]])
    channel = _channel(api, handler, policy=TelegramPolicy(allowed_users=[42]))
    await _start_and_stop(channel, api)

    assert len(called) == 1


@pytest.mark.asyncio
async def test_allowlist_empty_denies_all() -> None:
    called: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        called.append(env)
        return []

    api = FakeApi(batches=[[], [_update(1, from_id=1)]])
    channel = _channel(api, handler, policy=TelegramPolicy(allowed_users=[]))
    await _start_and_stop(channel, api)

    assert called == []


# --- own-message + non-message updates skipped; offset advances ------------


@pytest.mark.asyncio
async def test_own_message_skipped_offset_advances() -> None:
    called: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        called.append(env)
        return []

    api = FakeApi(
        batches=[
            [],
            [
                _update(10, from_id=BOT_ID, text="bot echo"),
                _update(11, from_id=1, text="real"),
            ],
        ]
    )
    channel = _channel(api, handler)
    await _start_and_stop(channel, api)

    assert len(called) == 1
    assert called[0].content == "real"
    # Offset should have advanced past both updates.
    poll_calls = [c for c in api.get_updates_calls if c[0] != -1 and c[1] != 0]
    if poll_calls:
        last_call = poll_calls[-1]
        assert last_call[0] == 12  # 11 + 1


@pytest.mark.asyncio
async def test_non_message_update_skipped_offset_advances() -> None:
    called: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        called.append(env)
        return []

    api = FakeApi(
        batches=[
            [],
            [
                {"update_id": 20},  # no "message" key
                _update(21, from_id=1, text="real"),
            ],
        ]
    )
    channel = _channel(api, handler)
    await _start_and_stop(channel, api)

    assert len(called) == 1
    assert called[0].content == "real"
    poll_calls = [c for c in api.get_updates_calls if c[0] != -1 and c[1] != 0]
    if poll_calls:
        assert poll_calls[-1][0] == 22  # 21 + 1


# --- non-text message from allowlisted user --------------------------------


@pytest.mark.asyncio
async def test_non_text_message_becomes_placeholder() -> None:
    called: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        called.append(env)
        return []

    api = FakeApi(batches=[[], [_update(1, text=None, from_id=1)]])
    channel = _channel(api, handler)
    await _start_and_stop(channel, api)

    assert len(called) == 1
    assert called[0].content == "[unsupported message type]"


# --- stop_event mid-poll -> clean exit; stop() idempotent -------------------


@pytest.mark.asyncio
async def test_stop_event_mid_poll_clean_exit() -> None:
    api = FakeApi(batches=[])  # immediately parks on exhausted event
    channel = _channel(api)
    stop_event = asyncio.Event()
    task = asyncio.create_task(channel.start(stop_event))
    await asyncio.sleep(0.05)
    stop_event.set()
    api.release_exhausted()
    await asyncio.wait_for(task, timeout=5)
    # No exception - clean exit.


@pytest.mark.asyncio
async def test_stop_idempotent() -> None:
    api = FakeApi(batches=[])
    channel = _channel(api)
    await channel.stop()
    await channel.stop()  # second call must not raise
    assert api.closed


# --- network error -> backoff -> recovery ----------------------------------


@pytest.mark.asyncio
async def test_network_error_backoff_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(
        self: TelegramChannel, delay: float, stop_event: asyncio.Event
    ) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(TelegramChannel, "_sleep", fake_sleep)

    called: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        called.append(env)
        return []

    # error_times=2: first error consumed by cold-start flush (silently),
    # second error triggers backoff in the poll loop. Then two batches:
    # an empty one and the real update.
    api = FakeApiWithErrors(
        error_times=2,
        batches=[[], [_update(1, from_id=1, text="after-recover")]],
    )
    channel = _channel(api, handler)
    await _start_and_stop(channel, api)

    assert len(called) == 1
    assert called[0].content == "after-recover"
    assert sleeps == [5]  # first backoff step


# --- handler exception -> logged, loop continues ---------------------------


@pytest.mark.asyncio
async def test_handler_exception_continues_loop() -> None:
    call_count = 0

    async def handler(env: Envelope) -> list[Envelope]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("boom")
        return []

    api = FakeApi(
        batches=[
            [],
            [_update(1, from_id=1, text="first")],
            [_update(2, from_id=1, text="second")],
        ]
    )
    channel = _channel(api, handler)
    await _start_and_stop(channel, api)

    assert call_count == 2  # both messages were handled


@pytest.mark.asyncio
async def test_per_update_processing_exception_continues_loop(caplog) -> None:
    """A raise inside per-update processing must not kill the poll loop."""
    caplog.set_level(logging.ERROR, logger="sake.server.telegram.channel")
    received: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        received.append(env)
        return []

    class RaisingAsker(RecordingAsker):
        async def handle_callback(self, callback_query: dict[str, Any]) -> None:
            raise RuntimeError("asker boom")

    asker = RaisingAsker()
    api = FakeApi(
        batches=[
            [],
            [
                {
                    "update_id": 50,
                    "callback_query": {"id": "cq-bad", "data": "ask:bad:0"},
                },
                _update(51, from_id=1, text="after-failure"),
            ],
        ]
    )
    channel = TelegramChannel(
        api,
        handler,
        policy=TelegramPolicy(allowed_users=[1]),
        asker=asker,  # type: ignore[arg-type]
    )
    await _start_and_stop(channel, api)

    assert [env.content for env in received] == ["after-failure"]
    assert channel._offset == 52  # both updates advanced the offset
    assert any(
        record.getMessage().startswith("Unexpected error processing Telegram update")
        for record in caplog.records
    )


# --- cold-start flush discards backlog --------------------------------------


@pytest.mark.asyncio
async def test_cold_start_flush_discards_backlog() -> None:
    called: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        called.append(env)
        return []

    # First batch (cold-start flush) has updates that should be discarded.
    api = FakeApi(
        batches=[
            [_update(5, from_id=1, text="old")],
            [_update(6, from_id=1, text="new")],
        ]
    )
    channel = _channel(api, handler)
    await _start_and_stop(channel, api)

    # Only the "new" message should reach the handler.
    assert len(called) == 1
    assert called[0].content == "new"
    # Cold-start flush: first call with offset=-1, timeout=0.
    flush_call = api.get_updates_calls[0]
    assert flush_call == (-1, 0)
    # First real poll should use offset 6 (5+1 from flush), not 0.
    poll_calls = [c for c in api.get_updates_calls if c[0] != -1 and c[1] != 0]
    assert poll_calls[0][0] == 6


# --- serve wiring: composition shape ---------------------------------------


@pytest.mark.asyncio
async def test_serve_wiring_channel_registered_in_dispatcher() -> None:
    api = FakeApi(batches=[])

    async def handler(env: Envelope) -> list[Envelope]:
        return []

    dispatcher = OutboundDispatcher()
    channel = TelegramChannel(
        api,
        handler,
        policy=TelegramPolicy(allowed_users=[1]),
        dispatcher=dispatcher,
    )
    assert dispatcher.get("telegram") is channel
    await channel.stop()


@pytest.mark.asyncio
async def test_serve_wiring_server_host_starts_and_stops() -> None:
    from sake.server.host import ServerHost

    api = FakeApi(batches=[])

    async def handler(env: Envelope) -> list[Envelope]:
        return []

    host = StubHost()
    dispatcher = OutboundDispatcher()
    channel = TelegramChannel(
        api,
        handler,
        policy=TelegramPolicy(allowed_users=[1]),
        dispatcher=dispatcher,
    )
    coordinator = ServerHost(host, [channel], install_signals=lambda loop, ev: ev.set())
    await coordinator.serve()

    assert host.started
    assert host.stopped
    assert api.closed


# --- _parse_allowed_users --------------------------------------------------


def test_parse_allowed_users_valid_csv() -> None:
    from sake.cli import _parse_allowed_users

    assert _parse_allowed_users("1,2,3") == frozenset({1, 2, 3})


def test_parse_allowed_users_whitespace_tolerated() -> None:
    from sake.cli import _parse_allowed_users

    assert _parse_allowed_users(" 1 , 2 , 3 ") == frozenset({1, 2, 3})


def test_parse_allowed_users_empty_string() -> None:
    from sake.cli import _parse_allowed_users

    assert _parse_allowed_users("") == frozenset()


def test_parse_allowed_users_empty_segments() -> None:
    from sake.cli import _parse_allowed_users

    assert _parse_allowed_users("1,,2,") == frozenset({1, 2})


def test_parse_allowed_users_invalid_raises() -> None:
    import typer

    from sake.cli import _parse_allowed_users

    with pytest.raises(typer.BadParameter):
        _parse_allowed_users("1,abc,3")


# --- group mention integration (Slice 3) ------------------------------------


@pytest.mark.asyncio
async def test_group_message_with_mention_handler_receives_stripped_content() -> None:
    received: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        received.append(env)
        return []

    policy = TelegramPolicy(
        allowed_users=[1],
        group_allowed_chats=[300],
        require_mention=True,
    )
    msg = _update(
        1,
        text="@testbot do something",
        from_id=1,
        chat_id=300,
        chat_type="supergroup",
        entities=[{"type": "mention", "offset": 0, "length": 8}],
    )
    api = FakeApi(batches=[[], [msg]])
    channel = _channel(api, handler, policy=policy)
    await _start_and_stop(channel, api)

    assert len(received) == 1
    assert received[0].content == "do something"


@pytest.mark.asyncio
async def test_group_message_without_mention_handler_not_called() -> None:
    received: list[Envelope] = []

    async def handler(env: Envelope) -> list[Envelope]:
        received.append(env)
        return []

    policy = TelegramPolicy(
        allowed_users=[1],
        group_allowed_chats=[300],
        require_mention=True,
    )
    msg = _update(
        1,
        text="do something",
        from_id=1,
        chat_id=300,
        chat_type="supergroup",
    )
    api = FakeApi(batches=[[], [msg]])
    channel = _channel(api, handler, policy=policy)
    await _start_and_stop(channel, api)

    assert received == []


# --- callback_query routing (Slice 4) ---------------------------------------


class RecordingAsker:
    """Records callback_query dicts passed to handle_callback."""

    def __init__(self) -> None:
        self.handled: list[dict[str, Any]] = []
        self.closed = False

    async def handle_callback(self, callback_query: dict[str, Any]) -> None:
        self.handled.append(callback_query)

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_callback_query_routed_to_asker() -> None:
    api = FakeApi(batches=[])
    asker = RecordingAsker()
    channel = TelegramChannel(
        api,
        lambda env: asyncio.sleep(0, result=[]),  # type: ignore[arg-type]
        policy=TelegramPolicy(allowed_users=[1]),
        asker=asker,  # type: ignore[arg-type]
    )
    callback_update: dict[str, Any] = {
        "update_id": 30,
        "callback_query": {
            "id": "cq-1",
            "data": "ask:abc:0",
            "from": {"id": 1, "first_name": "Owner"},
        },
    }
    await channel._process_update(callback_update)

    assert len(asker.handled) == 1
    assert asker.handled[0]["id"] == "cq-1"
    # Offset advanced past the callback_query update.
    assert channel._offset == 31


@pytest.mark.asyncio
async def test_channel_without_asker_ignores_callback_query() -> None:
    api = FakeApi(batches=[])
    channel = _channel(api)
    callback_update: dict[str, Any] = {
        "update_id": 40,
        "callback_query": {
            "id": "cq-2",
            "data": "ask:abc:0",
            "from": {"id": 1, "first_name": "Owner"},
        },
    }
    # Must not crash.
    await channel._process_update(callback_update)
    # Offset still advances.
    assert channel._offset == 41


@pytest.mark.asyncio
async def test_stop_closes_asker() -> None:
    api = FakeApi(batches=[])
    asker = RecordingAsker()
    channel = TelegramChannel(
        api,
        lambda env: asyncio.sleep(0, result=[]),  # type: ignore[arg-type]
        policy=TelegramPolicy(allowed_users=[1]),
        asker=asker,  # type: ignore[arg-type]
    )
    await channel.stop()
    assert asker.closed
    assert api.closed
