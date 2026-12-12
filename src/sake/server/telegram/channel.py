"""Telegram long-polling channel (C-C Slice 2).

Implements the ``Channel`` protocol over a ``TelegramApi``: one long-polling
loop, per-update filtering (allowlist deny-by-default, own-message skip,
non-text -> placeholder note), and per-message handler tasks with a typing
heartbeat.  Outbound replies route through an ``OutboundDispatcher`` when one
is injected; otherwise ``self.dispatch`` is the identity fallback.

SPEC decisions (locked, ``docs/tasks/c-c-telegram-plan.md``):
- Decision 2: long polling ``timeout=50``; cold-start flush with ``offset=-1``
  discards backlog; mid-life reconnects preserve offset.
- Decision 3: backoff ladder 5->10->20->40->60s cap on ``TelegramNetworkError``.
- Decision 7: policy gate BEFORE any processing (Slice 3: TelegramPolicy
  with group/mention/bot rules; empty allowed_users -> deny all).
- Decision 10: ``getMe`` at start -> drop own messages + non-message updates.
- Decision 11: no streaming v1; typing heartbeat every 5s while a turn runs.
- Decision 12: ``ask_user=auto_deny`` for v1 (wired in the composition root).

# ponytail: edit-based streaming, media download are deferred per SPEC.
# Inline-keyboard approval landed in Slice 4 (TelegramAsker).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import Any

from sake.config import TelegramPolicy
from sake.host.types import Source
from sake.server.dispatch import OutboundDispatcher
from sake.server.telegram.api import TelegramApi, TelegramNetworkError
from sake.server.telegram.ask import TelegramAsker
from sake.server.telegram.auth import admit_message
from sake.server.telegram.format import send_formatted
from sake.server.types import Envelope, InboundHandler

log = logging.getLogger(__name__)

# Backoff ladder (decision 3): 5 -> 10 -> 20 -> 40 -> 60s cap.
_BACKOFF_LADDER: tuple[int, ...] = (5, 10, 20, 40, 60)

# Long-poll timeout (decision 2) and typing heartbeat interval (decision 11).
_POLL_TIMEOUT = 50
_HEARTBEAT_INTERVAL = 5

_ACTIONABLE_DENIALS = frozenset(
    {"dm-user-not-allowed", "group-not-allowed", "group-user-not-allowed"}
)


class _StopRequested(Exception):
    """Internal sentinel: ``stop_event`` fired during a poll race."""


class TelegramChannel:
    """Long-polling Telegram channel adapter."""

    name = "telegram"
    needs_debounce = True

    def __init__(
        self,
        api: TelegramApi,
        handler: InboundHandler,
        *,
        policy: TelegramPolicy,
        dispatcher: OutboundDispatcher | None = None,
        asker: TelegramAsker | None = None,
    ) -> None:
        self._api = api
        self._handler = handler
        self._policy = policy
        self._dispatcher = dispatcher
        self._asker = asker
        self._bot_id: int | None = None
        self._bot_username: str | None = None
        self._offset: int | None = None
        self._handler_tasks: set[asyncio.Task[None]] = set()
        if dispatcher is not None:
            dispatcher.register(self)

    async def start(self, stop_event: asyncio.Event) -> None:
        """Run the polling loop until ``stop_event`` is set."""
        await self._resolve_bot_id(stop_event)
        if stop_event.is_set():
            return

        if not self._policy.allowed_users:
            log.warning(
                "Telegram allowed_users empty - all inbound denied - "
                "run: sake telegram setup"
            )

        await self._cold_start_flush()

        backoff_index = 0
        while not stop_event.is_set():
            try:
                updates = await self._race_poll(stop_event)
            except _StopRequested:
                break
            except TelegramNetworkError:
                delay = _BACKOFF_LADDER[min(backoff_index, len(_BACKOFF_LADDER) - 1)]
                backoff_index += 1
                log.warning("Telegram network error; backing off %ds", delay)
                await self._sleep(delay, stop_event)
                continue
            except Exception:
                delay = _BACKOFF_LADDER[min(backoff_index, len(_BACKOFF_LADDER) - 1)]
                backoff_index += 1
                log.exception(
                    "Unexpected error during get_updates; backing off %ds", delay
                )
                await self._sleep(delay, stop_event)
                continue

            backoff_index = 0
            for update in updates:
                try:
                    await self._process_update(update)
                except Exception:
                    # One malformed/failing update must not kill long polling:
                    # log it and continue with the rest of the batch.
                    update_id = (
                        update.get("update_id") if isinstance(update, dict) else None
                    )
                    log.exception(
                        "Unexpected error processing Telegram update "
                        "(update_id=%s); continuing",
                        update_id,
                    )

    async def stop(self) -> None:
        """Cancel in-flight handler tasks and close the API. Idempotent."""
        tasks = list(self._handler_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._handler_tasks.clear()
        if self._asker is not None:
            await self._asker.close()
        await self._api.close()

    async def dispatch(self, envelope: Envelope) -> None:
        """Send one outbound envelope as formatted Telegram message(s)."""
        if not envelope.content:
            return
        await send_formatted(self._api, envelope.chat_id, envelope.content)

    # -- internal: startup --------------------------------------------------

    async def _resolve_bot_id(self, stop_event: asyncio.Event) -> None:
        """Call ``get_me`` with backoff until success or stop."""
        backoff_index = 0
        while not stop_event.is_set():
            try:
                me = await self._api.get_me()
            except TelegramNetworkError:
                delay = _BACKOFF_LADDER[min(backoff_index, len(_BACKOFF_LADDER) - 1)]
                backoff_index += 1
                log.warning("Telegram get_me failed; backing off %ds", delay)
                await self._sleep(delay, stop_event)
                continue
            bot_id = me.get("id")
            if isinstance(bot_id, int):
                self._bot_id = bot_id
            bot_username = me.get("username")
            if isinstance(bot_username, str):
                self._bot_username = bot_username
            return

    async def _cold_start_flush(self) -> None:
        """Drop pending updates by fetching once with ``offset=-1``."""
        try:
            updates = await self._api.get_updates(offset=-1, timeout=0)
        except TelegramNetworkError:
            log.info("Cold-start flush failed (network); assuming no backlog")
            return
        if updates:
            last_id = updates[-1].get("update_id")
            if isinstance(last_id, int):
                self._offset = last_id + 1

    # -- internal: poll loop ------------------------------------------------

    async def _race_poll(self, stop_event: asyncio.Event) -> list[dict[str, Any]]:
        """Race ``get_updates`` against ``stop_event``; return updates list.

        Raises ``_StopRequested`` when ``stop_event`` fires first.
        """
        poll_task = asyncio.create_task(
            self._api.get_updates(self._offset, timeout=_POLL_TIMEOUT)
        )
        wait_task = asyncio.create_task(stop_event.wait())
        try:
            done, _ = await asyncio.wait(
                {poll_task, wait_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if poll_task in done:
                return poll_task.result()
            # stop_event fired first.
            poll_task.cancel()
            raise _StopRequested
        finally:
            wait_task.cancel()

    async def _process_update(self, update: dict[str, Any]) -> None:
        """Filter and dispatch one update from the poll batch."""
        update_id = update.get("update_id")
        if isinstance(update_id, int):
            self._offset = update_id + 1

        callback_query = update.get("callback_query")
        if isinstance(callback_query, dict) and self._asker is not None:
            await self._asker.handle_callback(callback_query)
            return

        message = update.get("message")
        if not isinstance(message, dict):
            return

        from_user = message.get("from")
        from_id = from_user.get("id") if isinstance(from_user, dict) else None

        # Decision 10: skip own messages.
        if from_id == self._bot_id:
            return

        # Policy gate (decision 7, Slice 3) - before any processing.
        result = admit_message(
            message,
            policy=self._policy,
            bot_id=self._bot_id,
            bot_username=self._bot_username,
        )
        if not result.allowed:
            user_id = from_user.get("id") if isinstance(from_user, dict) else None
            user_name = (
                from_user.get("username") or from_user.get("first_name")
                if isinstance(from_user, dict)
                else None
            )
            chat = message.get("chat")
            chat_id = chat.get("id") if isinstance(chat, dict) else None
            if result.reason in _ACTIONABLE_DENIALS:
                log.warning(
                    "Telegram inbound denied: %s (user_id=%s user_name=%s chat_id=%s)"
                    " - allow with: sake telegram allow %s",
                    result.reason,
                    user_id,
                    user_name,
                    chat_id,
                    user_id,
                )
            else:
                log.info(
                    "Telegram inbound denied: %s (user_id=%s user_name=%s chat_id=%s)",
                    result.reason,
                    user_id,
                    user_name,
                    chat_id,
                )
            return

        # Use mention-stripped content; fall back to placeholder for non-text.
        raw_text = message.get("text")
        if isinstance(raw_text, str):
            text = result.content
        else:
            text = "[unsupported message type]"

        chat = message.get("chat")
        chat_id = str(chat.get("id")) if isinstance(chat, dict) else ""

        user_name = ""
        if isinstance(from_user, dict):
            name = from_user.get("first_name") or from_user.get("username")
            if isinstance(name, str):
                user_name = name

        message_id = message.get("message_id")

        envelope = Envelope(
            channel="telegram",
            chat_id=chat_id,
            content=text,
            metadata={
                "user_id": from_id,
                "user_name": user_name,
                "message_id": message_id,
            },
            source=Source.USER,
        )

        task = asyncio.create_task(self._handle_with_heartbeat(envelope, chat_id))
        self._handler_tasks.add(task)
        task.add_done_callback(self._handler_tasks.discard)

    async def _handle_with_heartbeat(self, envelope: Envelope, chat_id: str) -> None:
        """Run the inbound handler with a typing heartbeat; route replies."""
        heartbeat = asyncio.create_task(self._typing_heartbeat(chat_id))
        try:
            replies = await self._handler(envelope)
        except Exception:
            log.exception("Telegram handler raised for chat_id=%s", chat_id)
            return
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat

        for reply in replies:
            if not reply.content:
                continue
            if self._dispatcher is not None:
                await self._dispatcher.dispatch(reply)
            else:
                await self.dispatch(reply)

    async def _typing_heartbeat(self, chat_id: str) -> None:
        """Send a typing indicator every ``_HEARTBEAT_INTERVAL`` until cancelled."""
        while True:
            await self._api.send_chat_action(chat_id)
            await asyncio.sleep(_HEARTBEAT_INTERVAL)

    async def _sleep(self, delay: float, stop_event: asyncio.Event) -> None:
        """Sleep for ``delay`` but return early if ``stop_event`` is set."""
        with suppress(TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=delay)
