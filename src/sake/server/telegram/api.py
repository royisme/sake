"""Small async client for the Telegram Bot API."""

from __future__ import annotations

import asyncio
import json
import logging
import traceback
from typing import Any

import httpx

log = logging.getLogger(__name__)


class _TokenRedactionFilter(logging.Filter):
    """Scrub the bot token out of records before a handler formats them.

    Every request URL embeds the token (``/bot<token>/<method>``), so httpx's
    own INFO records and logged exception chains can carry it. A filter sees
    the record first, so the message, its arguments and the rendered exception
    text are all scrubbed here.
    """

    def __init__(self, token: str) -> None:
        super().__init__()
        self._token = token

    def _scrub(self, text: str) -> str:
        return text.replace(self._token, "<redacted>") if self._token else text

    def _scrub_value(self, value: Any) -> Any:
        """Scrub a log argument, including URL objects rendered by ``%s``."""
        if isinstance(value, str):
            return self._scrub(value)
        if not self._token:
            return value
        try:
            rendered = str(value)
        except Exception:
            # Logging must never raise from a redaction filter.
            return value
        return self._scrub(rendered) if self._token in rendered else value

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._token:
            return True
        if isinstance(record.msg, str):
            record.msg = self._scrub(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(self._scrub_value(arg) for arg in record.args)
        elif isinstance(record.args, dict):
            record.args = {
                key: self._scrub_value(value) for key, value in record.args.items()
            }
        if record.exc_info and not record.exc_text:
            rendered = "".join(traceback.format_exception(*record.exc_info))
            record.exc_text = "\n" + self._scrub(rendered)
        elif isinstance(record.exc_text, str):
            record.exc_text = self._scrub(record.exc_text)
        if isinstance(record.stack_info, str):
            record.stack_info = self._scrub(record.stack_info)
        return True


class TelegramError(Exception):
    """Base exception for Telegram Bot API failures."""


class TelegramBadRequest(TelegramError):
    """Telegram rejected a request whose formatting can be retried plainly."""

    def __init__(self, description: str) -> None:
        self.description = description
        super().__init__(description)


class TelegramNetworkError(TelegramError):
    """The Telegram API could not be reached."""


class TelegramRetryAfter(TelegramError):
    """Telegram requested a retry delay too long to hold dispatch ordering."""

    def __init__(self, seconds: int) -> None:
        self.seconds = seconds
        super().__init__(f"Telegram requested retry after {seconds} seconds")


class TelegramApi:
    """Async wrapper around the small Telegram Bot API surface sake needs."""

    def __init__(
        self,
        token: str,
        *,
        base_url: str = "https://api.telegram.org",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._token = token
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=10.0)
        )
        self._install_token_redaction()

    def _install_token_redaction(self) -> None:
        """Install the scrubbing filter on this module's and httpx's loggers.

        httpx logs every request URL at INFO level, and this layer logs
        exception chains; both embed the token. The filter is scoped to this
        exact token, so unrelated records are untouched, and it is installed
        once per logger per token even when several APIs share a process.
        """
        redactor = _TokenRedactionFilter(self._token)
        for name in ("httpx", "httpcore", __name__):
            logger = logging.getLogger(name)
            if any(
                isinstance(existing, _TokenRedactionFilter)
                and existing._token == self._token
                for existing in logger.filters
            ):
                continue
            logger.addFilter(redactor)

    async def get_me(self) -> dict[str, Any]:
        """Return the current bot's Telegram user record."""
        _, payload = await self._request("GET", "getMe")
        return self._result_dict(payload)

    async def get_updates(
        self, offset: int | None, timeout: int = 50
    ) -> list[dict[str, Any]]:
        """Long-poll message updates, optionally resuming from ``offset``."""
        params: dict[str, str | int] = {
            "timeout": timeout,
            "allowed_updates": '["message", "callback_query"]',
        }
        if offset is not None:
            params["offset"] = offset
        _, payload = await self._request("GET", "getUpdates", params=params)
        result = self._result(payload)
        if not isinstance(result, list) or not all(
            isinstance(update, dict) for update in result
        ):
            raise TelegramError("Telegram API returned an invalid updates result")
        return result

    async def send_message(
        self,
        chat_id: str,
        text: str,
        *,
        parse_mode: str | None = None,
        reply_to: int | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send one message, retrying one brief Telegram flood-control delay."""
        data: dict[str, str | int] = {"chat_id": chat_id, "text": text}
        if parse_mode is not None:
            data["parse_mode"] = parse_mode
        if reply_to is not None:
            data["reply_to_message_id"] = reply_to
        if reply_markup is not None:
            data["reply_markup"] = json.dumps(reply_markup)

        for attempt in range(2):
            status_code, payload = await self._request("POST", "sendMessage", json=data)
            if payload.get("ok") is True:
                result = payload.get("result")
                if isinstance(result, dict):
                    return result
                raise TelegramError("Telegram API returned an invalid send result")

            if status_code == 400:
                raise TelegramBadRequest(self._description(payload))
            if status_code == 429:
                seconds = self._retry_after(payload)
                if attempt == 0 and seconds <= 5:
                    await asyncio.sleep(seconds)
                    continue
                raise TelegramRetryAfter(seconds)
            raise TelegramError(self._description(payload))

        raise AssertionError("unreachable")

    async def send_chat_action(self, chat_id: str, action: str = "typing") -> None:
        """Send a best-effort chat action without disrupting a running turn."""
        try:
            await self._request(
                "POST", "sendChatAction", json={"chat_id": chat_id, "action": action}
            )
        except Exception:
            log.debug("Telegram sendChatAction failed", exc_info=True)

    async def answer_callback_query(
        self, callback_query_id: str, text: str | None = None
    ) -> None:
        """Best-effort ack of a callback query (stops the client spinner)."""
        data: dict[str, str | int] = {"callback_query_id": callback_query_id}
        if text is not None:
            data["text"] = text
        try:
            await self._request("POST", "answerCallbackQuery", json=data)
        except Exception:
            log.debug("Telegram answerCallbackQuery failed", exc_info=True)

    async def edit_message_text(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        *,
        reply_markup: dict[str, Any] | None = None,
    ) -> None:
        """Edit a sent message's text (and keyboard; None removes it)."""
        data: dict[str, str | int] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
        }
        if reply_markup is not None:
            data["reply_markup"] = json.dumps(reply_markup)

        status_code, payload = await self._request("POST", "editMessageText", json=data)
        if payload.get("ok") is not True:
            if status_code == 400:
                raise TelegramBadRequest(self._description(payload))
            raise TelegramError(self._description(payload))

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, str | int] | None = None,
        json: dict[str, str | int] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        try:
            response = await self._client.request(
                method,
                f"{self._base_url}/bot{self._token}/{endpoint}",
                params=params,
                json=json,
            )
        except httpx.HTTPError as error:
            # Drop the exception chain: httpx errors can name the request URL,
            # which embeds the bot token. The class name keeps diagnostics.
            raise TelegramNetworkError(
                f"Telegram API request failed ({type(error).__name__})"
            ) from None

        try:
            payload = response.json()
        except ValueError:
            raise TelegramError("Telegram API returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise TelegramError("Telegram API returned an invalid response")
        return response.status_code, payload

    def _result_dict(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = self._result(payload)
        if not isinstance(result, dict):
            raise TelegramError("Telegram API returned an invalid object result")
        return result

    def _result(self, payload: dict[str, Any]) -> Any:
        if payload.get("ok") is not True:
            raise TelegramError(self._description(payload))
        return payload.get("result")

    @staticmethod
    def _description(payload: dict[str, Any]) -> str:
        description = payload.get("description")
        return description if isinstance(description, str) else "Telegram API error"

    @staticmethod
    def _retry_after(payload: dict[str, Any]) -> int:
        parameters = payload.get("parameters")
        value = parameters.get("retry_after") if isinstance(parameters, dict) else None
        if value is None:
            value = payload.get("retry_after")
        return int(value) if isinstance(value, int | float) else 0
