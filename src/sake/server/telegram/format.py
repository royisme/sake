"""Telegram-specific outbound message formatting."""

from __future__ import annotations

import asyncio
import logging

from sake.server.telegram.api import TelegramApi, TelegramBadRequest, TelegramRetryAfter

log = logging.getLogger(__name__)

# Longest flood-control wait worth blocking a chunk on. Telegram asks for
# seconds-to-minutes; beyond this bound the reply is dropped loudly rather than
# stalling the channel indefinitely.
MAX_RETRY_AFTER_SECONDS = 30.0


def utf16_len(text: str) -> int:
    """Return the number of UTF-16 code units in ``text``."""
    return sum(2 if ord(char) > 0xFFFF else 1 for char in text)


def split_message(text: str, limit: int = 4096) -> list[str]:
    """Split ``text`` into Telegram-sized, UTF-16-aware chunks."""
    if utf16_len(text) <= limit:
        return [text]

    part_count = 2
    while True:
        suffix_size = len(str(part_count)) * 2 + 4
        if suffix_size >= limit:
            raise ValueError("limit is too small for numbered message parts")
        parts = _split_raw(text, limit - suffix_size)
        if len(parts) == part_count:
            return [
                f"{part} ({index}/{part_count})" for index, part in enumerate(parts, 1)
            ]
        part_count = len(parts)


def _split_raw(text: str, limit: int) -> list[str]:
    """Split at a newline before the UTF-16 ``limit`` where possible."""
    parts: list[str] = []
    remainder = text
    while remainder:
        used = 0
        end = 0
        last_newline = 0
        for index, char in enumerate(remainder, 1):
            char_size = 2 if ord(char) > 0xFFFF else 1
            if used + char_size > limit:
                break
            used += char_size
            end = index
            if char == "\n":
                last_newline = index
        if end == len(remainder):
            parts.append(remainder)
            break
        split_at = last_newline or end
        parts.append(remainder[:split_at])
        remainder = remainder[split_at:]
    return parts


async def _send_chunk(api: TelegramApi, chat_id: str, chunk: str) -> None:
    """Send one chunk, falling back from Markdown to plain text on 400."""
    try:
        await api.send_message(chat_id, chunk, parse_mode="Markdown")
    except TelegramBadRequest:
        await api.send_message(chat_id, chunk, parse_mode=None)


async def send_formatted(api: TelegramApi, chat_id: str, text: str) -> None:
    """Send Markdown chunks, retrying bad Markdown once as plain text.

    A chunk Telegram flood-controls is retried after the requested wait when
    that wait is within :data:`MAX_RETRY_AFTER_SECONDS`; the remaining chunks
    are dropped with an explicit error only beyond that bound (or when the
    retry is itself flood-controlled), never silently.
    """
    chunks = split_message(text)
    for index, chunk in enumerate(chunks):
        try:
            try:
                await _send_chunk(api, chat_id, chunk)
            except TelegramRetryAfter as error:
                if error.seconds > MAX_RETRY_AFTER_SECONDS:
                    raise
                log.warning(
                    "Telegram flood control; retrying chunk after %ss",
                    error.seconds,
                )
                await asyncio.sleep(error.seconds)
                await _send_chunk(api, chat_id, chunk)
        except TelegramRetryAfter as error:
            log.error(
                "dropping %d remaining Telegram chunk(s) after retry-after=%ss "
                "(bound %.0fs)",
                len(chunks) - index,
                error.seconds,
                MAX_RETRY_AFTER_SECONDS,
            )
            return
