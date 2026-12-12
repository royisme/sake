"""Tests for the low-level Telegram Bot API primitives."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from sake.server.telegram import (
    TelegramApi,
    TelegramBadRequest,
    TelegramNetworkError,
    TelegramRetryAfter,
    send_formatted,
    split_message,
    utf16_len,
)
from sake.server.telegram import api as telegram_api_module

TOKEN = "test-token"
Handler = Callable[[httpx.Request], httpx.Response]


def _api(handler: Handler) -> TelegramApi:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TelegramApi(TOKEN, client=client)


@pytest.mark.asyncio
async def test_get_updates_passes_offset_and_omits_none() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True, "result": [{"update_id": 1}]})

    api = _api(handler)
    try:
        assert await api.get_updates(offset=42) == [{"update_id": 1}]
        assert await api.get_updates(offset=None) == [{"update_id": 1}]
    finally:
        await api.close()

    with_offset, without_offset = requests
    assert with_offset.url.path == f"/bot{TOKEN}/getUpdates"
    assert with_offset.url.params["offset"] == "42"
    assert with_offset.url.params["timeout"] == "50"
    assert json.loads(with_offset.url.params["allowed_updates"]) == [
        "message",
        "callback_query",
    ]
    assert "offset" not in without_offset.url.params


@pytest.mark.asyncio
async def test_send_message_short_retry_waits_once_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[int] = []

    async def sleep(seconds: int) -> None:
        sleeps.append(seconds)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                json={"ok": False, "parameters": {"retry_after": 2}},
            )
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 3}})

    monkeypatch.setattr(telegram_api_module.asyncio, "sleep", sleep)
    api = _api(handler)
    try:
        assert await api.send_message("7", "hello") == {"message_id": 3}
    finally:
        await api.close()

    assert attempts == 2
    assert sleeps == [2]


@pytest.mark.asyncio
async def test_send_message_json_encodes_reply_markup() -> None:
    bodies: list[dict[str, Any]] = []
    reply_markup = {
        "inline_keyboard": [[{"text": "Approve", "callback_data": "ask:123:0"}]]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 3}})

    api = _api(handler)
    try:
        await api.send_message("7", "Approve this?", reply_markup=reply_markup)
    finally:
        await api.close()

    assert json.loads(bodies[0]["reply_markup"]) == reply_markup


@pytest.mark.asyncio
async def test_send_message_omits_reply_markup_when_not_provided() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 3}})

    api = _api(handler)
    try:
        await api.send_message("7", "hello")
    finally:
        await api.close()

    assert "reply_markup" not in bodies[0]


@pytest.mark.asyncio
async def test_send_message_long_retry_after_raises() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"ok": False, "retry_after": 30})

    api = _api(handler)
    try:
        with pytest.raises(TelegramRetryAfter) as error:
            await api.send_message("7", "hello")
    finally:
        await api.close()

    assert error.value.seconds == 30


@pytest.mark.asyncio
async def test_send_message_bad_request_preserves_description() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"ok": False, "description": "can't parse entities"},
        )

    api = _api(handler)
    try:
        with pytest.raises(TelegramBadRequest) as error:
            await api.send_message("7", "*unclosed")
    finally:
        await api.close()

    assert error.value.description == "can't parse entities"


@pytest.mark.asyncio
async def test_get_updates_transport_error_becomes_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    api = _api(handler)
    try:
        with pytest.raises(TelegramNetworkError):
            await api.get_updates(offset=None)
    finally:
        await api.close()


@pytest.mark.asyncio
async def test_bot_token_is_redacted_from_log_records(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The token rides in request URLs; records from httpx and this module
    must be scrubbed before a handler formats them."""
    api = _api(lambda _request: httpx.Response(200, json={"ok": True, "result": {}}))
    try:
        caplog.set_level(logging.INFO)
        logging.getLogger("httpx").info(
            'HTTP Request: %s %s "%s %d %s"',
            "GET",
            httpx.URL(f"https://api.telegram.org/bot{TOKEN}/getMe"),
            "HTTP/1.1",
            200,
            "OK",
        )
        api_log = logging.getLogger("sake.server.telegram.api")
        api_log.error(
            "failed to reach %s",
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        )
        try:
            raise RuntimeError(f"boom at /bot{TOKEN}/getMe")
        except RuntimeError:
            api_log.exception("wrapped failure")
    finally:
        await api.close()

    assert TOKEN not in caplog.text
    assert "<redacted>" in caplog.text


@pytest.mark.asyncio
async def test_get_me_returns_result() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/bot{TOKEN}/getMe"
        return httpx.Response(200, json={"ok": True, "result": {"id": 99}})

    api = _api(handler)
    try:
        assert await api.get_me() == {"id": 99}
    finally:
        await api.close()


@pytest.mark.asyncio
async def test_send_chat_action_swallows_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadError("connection lost", request=request)

    api = _api(handler)
    try:
        await api.send_chat_action("7")
    finally:
        await api.close()


@pytest.mark.asyncio
async def test_answer_callback_query_posts_identifier_and_text() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/bot{TOKEN}/answerCallbackQuery"
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": True})

    api = _api(handler)
    try:
        await api.answer_callback_query("callback-1", "Approved")
    finally:
        await api.close()

    assert bodies == [{"callback_query_id": "callback-1", "text": "Approved"}]


@pytest.mark.asyncio
async def test_answer_callback_query_swallows_transport_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadError("connection lost", request=request)

    api = _api(handler)
    try:
        await api.answer_callback_query("callback-1")
    finally:
        await api.close()


@pytest.mark.asyncio
async def test_edit_message_text_json_encodes_reply_markup() -> None:
    bodies: list[dict[str, Any]] = []
    reply_markup = {
        "inline_keyboard": [[{"text": "Approve", "callback_data": "ask:123:0"}]]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/bot{TOKEN}/editMessageText"
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {}})

    api = _api(handler)
    try:
        await api.edit_message_text("7", 3, "Approved", reply_markup=reply_markup)
    finally:
        await api.close()

    assert json.loads(bodies[0]["reply_markup"]) == reply_markup


@pytest.mark.asyncio
async def test_edit_message_text_omits_reply_markup_when_none() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {}})

    api = _api(handler)
    try:
        await api.edit_message_text("7", 3, "Approved")
    finally:
        await api.close()

    assert bodies == [{"chat_id": "7", "message_id": 3, "text": "Approved"}]


@pytest.mark.asyncio
async def test_edit_message_text_bad_request_preserves_description() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"ok": False, "description": "message is not modified"},
        )

    api = _api(handler)
    try:
        with pytest.raises(TelegramBadRequest) as error:
            await api.edit_message_text("7", 3, "Approved")
    finally:
        await api.close()

    assert error.value.description == "message is not modified"


def test_utf16_len_counts_ascii_cjk_and_emoji() -> None:
    assert utf16_len("abc") == 3
    assert utf16_len("你好") == 2
    assert utf16_len("🙂") == 2


def test_split_message_returns_fitting_text_unchanged() -> None:
    assert split_message("hello", limit=5) == ["hello"]


def test_split_message_overflow_adds_numbered_suffixes_within_limit() -> None:
    parts = split_message("abcdefghijk", limit=10)

    assert parts == ["abcd (1/3)", "efgh (2/3)", "ijk (3/3)"]
    assert all(utf16_len(part) <= 10 for part in parts)


def test_split_message_prefers_newline_and_numbers_parts() -> None:
    parts = split_message("alpha\nbeta-gamma-delta", limit=15)

    assert parts[0].startswith("alpha\n")
    assert parts[0].endswith(f" (1/{len(parts)})")
    assert parts[-1].endswith(f" ({len(parts)}/{len(parts)})")
    assert all(utf16_len(part) <= 15 for part in parts)


def test_split_message_uses_utf16_units_for_cjk_limit() -> None:
    parts = split_message("你好世界再见朋友们快乐", limit=10)

    assert len(parts) > 1
    assert all(utf16_len(part) <= 10 for part in parts)


@pytest.mark.asyncio
async def test_send_formatted_sends_markdown() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {}})

    api = _api(handler)
    try:
        await send_formatted(api, "7", "*bold*")
    finally:
        await api.close()

    assert bodies == [{"chat_id": "7", "text": "*bold*", "parse_mode": "Markdown"}]


@pytest.mark.asyncio
async def test_send_formatted_bad_markdown_retries_plain_text() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(
                400,
                json={"ok": False, "description": "bad Markdown"},
            )
        return httpx.Response(200, json={"ok": True, "result": {}})

    api = _api(handler)
    try:
        await send_formatted(api, "7", "*broken")
    finally:
        await api.close()

    assert bodies == [
        {"chat_id": "7", "text": "*broken", "parse_mode": "Markdown"},
        {"chat_id": "7", "text": "*broken"},
    ]


@pytest.mark.asyncio
async def test_send_formatted_honors_retry_after_and_retries_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies: list[dict[str, Any]] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(
                429, json={"ok": False, "parameters": {"retry_after": 6}}
            )
        return httpx.Response(200, json={"ok": True, "result": {}})

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    api = _api(handler)
    try:
        await send_formatted(api, "7", "x" * 5000)
    finally:
        await api.close()

    assert sleeps == [6]
    # Two chunks: the first is flood-controlled once, then both are sent.
    assert len(bodies) == 3


@pytest.mark.asyncio
async def test_send_formatted_retry_after_beyond_bound_drops_with_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(429, json={"ok": False, "retry_after": 31})

    caplog.set_level(logging.ERROR, logger="sake.server.telegram.format")
    api = _api(handler)
    try:
        await send_formatted(api, "7", "x" * 5000)
    finally:
        await api.close()

    assert requests == 1
    assert any(
        record.levelno == logging.ERROR and "dropping" in record.getMessage()
        for record in caplog.records
    )
