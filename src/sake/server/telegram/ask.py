"""Inline-keyboard question/approval flow for the Telegram channel (C-C Slice 4).

Renders any ``Question`` as a Telegram inline keyboard (one button per choice,
one per row) and resolves the answer via ``callback_query`` updates.  Imports
only stdlib + ``sake.agent.harness`` + ``sake.config`` + ``.api`` - never
``sake.app`` (server-layer rule).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote
from uuid import uuid4

from sake.agent.harness.ask import Question, auto_deny
from sake.config import TelegramPolicy
from sake.server.telegram.api import TelegramApi, TelegramError
from sake.swarm.service import SwarmService

log = logging.getLogger(__name__)

# Fallback approval wait. The composition root should pass the live
# ``RuntimeConfig.approval_timeout_seconds`` via ``timeout_seconds=`` so the
# inline keyboard and the executor deny at the same instant; a separate
# module constant silently drifted from the runtime config.
ASK_TIMEOUT_SECONDS = 300.0


@dataclass
class _PendingAsk:
    """In-flight question awaiting a button press."""

    question: Question
    chat_id: str
    message_id: int | None
    future: asyncio.Future[str]


class TelegramAsker:
    """Render ``Question`` objects as inline keyboards and resolve via callbacks."""

    def __init__(
        self,
        api: TelegramApi,
        *,
        policy: TelegramPolicy,
        timeout_seconds: float | None = None,
    ) -> None:
        self._api = api
        self._policy = policy
        self._timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else ASK_TIMEOUT_SECONDS
        )
        self._pending: dict[str, _PendingAsk] = {}

    async def ask(self, question: Question, chat_id: str) -> str:
        """Send *question* as an inline keyboard and await the pressed choice.

        Returns the chosen ``Choice.value``.  On timeout or send failure,
        returns ``auto_deny(question)`` so the caller's turn never hangs.
        """
        qid = uuid4().hex[:8]
        keyboard: dict[str, Any] = {
            "inline_keyboard": [
                [{"text": choice.label[:64], "callback_data": f"ask:{qid}:{i}"}]
                for i, choice in enumerate(question.options)
            ]
        }

        try:
            result = await self._api.send_message(
                chat_id, question.prompt, reply_markup=keyboard
            )
        except TelegramError:
            log.warning("TelegramAsker: failed to send question prompt")
            return await auto_deny(question)

        message_id = result.get("message_id") if isinstance(result, dict) else None

        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._pending[qid] = _PendingAsk(
            question=question,
            chat_id=chat_id,
            message_id=message_id,
            future=future,
        )

        try:
            return await asyncio.wait_for(future, self._timeout_seconds)
        except TimeoutError:
            self._pending.pop(qid, None)
            if message_id is not None:
                with suppress(Exception):
                    await self._api.edit_message_text(
                        chat_id,
                        message_id,
                        f"{question.prompt}\n\n⌛ expired (no response)",
                    )
            return await auto_deny(question)
        finally:
            # Belt-and-suspenders: no path leaks an entry.
            self._pending.pop(qid, None)

    async def handle_callback(self, callback_query: dict[str, Any]) -> None:
        """Process one ``callback_query`` update from the poll loop."""
        cq_id = callback_query.get("id")
        data = callback_query.get("data")
        from_raw = callback_query.get("from")
        presser_id = from_raw.get("id") if isinstance(from_raw, dict) else None

        # Defensive: malformed callback structure.
        if not isinstance(from_raw, dict) or presser_id is None:
            if cq_id is not None:
                await self._api.answer_callback_query(cq_id)
            return

        # Parse callback_data: must be ``ask:{qid}:{idx}``.
        if not isinstance(data, str) or not data.startswith("ask:"):
            if cq_id is not None:
                await self._api.answer_callback_query(cq_id)
            return
        parts = data.split(":", 2)
        if len(parts) != 3:
            if cq_id is not None:
                await self._api.answer_callback_query(cq_id)
            return
        qid = parts[1]
        try:
            idx = int(parts[2])
        except ValueError:
            if cq_id is not None:
                await self._api.answer_callback_query(cq_id)
            return

        # Authorization fail-closed (decision 4): owner-only even in groups.
        if presser_id not in self._policy.allowed_users:
            if cq_id is not None:
                await self._api.answer_callback_query(cq_id, text="⛔ Not authorized")
            return

        # Validate idx range BEFORE popping (peek first).
        pending = self._pending.get(qid)
        if pending is None:
            if cq_id is not None:
                await self._api.answer_callback_query(
                    cq_id, text="Already resolved or expired"
                )
            return
        # Bind the press to the chat the question was sent to: an allowlisted
        # user in another chat who learns a qid must not approve a tool call
        # asked elsewhere. Missing chat info fails closed (no message on the
        # callback query = cannot prove origin).
        callback_chat = _callback_chat_id(callback_query)
        if callback_chat != pending.chat_id:
            log.warning(
                "TelegramAsker: ignoring approval for chat %s pressed from %s",
                pending.chat_id,
                callback_chat if callback_chat is not None else "unknown chat",
            )
            if cq_id is not None:
                await self._api.answer_callback_query(cq_id, text="⛔ Not authorized")
            return
        if idx < 0 or idx >= len(pending.question.options):
            if cq_id is not None:
                await self._api.answer_callback_query(cq_id)
            return

        # Valid press: pop, answer, edit, resolve.
        pending = self._pending.pop(qid)
        choice = pending.question.options[idx]
        first_name = from_raw.get("first_name", "owner")
        if not isinstance(first_name, str):
            first_name = "owner"

        if cq_id is not None:
            await self._api.answer_callback_query(cq_id, text=choice.label[:200])

        prefix = "❌" if choice.value == "deny" else "✅"
        if pending.message_id is not None:
            edited_text = (
                f"{pending.question.prompt}\n\n{prefix} {choice.label} - {first_name}"
            )
            with suppress(Exception):
                await self._api.edit_message_text(
                    pending.chat_id,
                    pending.message_id,
                    edited_text,
                )

        if not pending.future.done():
            pending.future.set_result(choice.value)

    async def close(self) -> None:
        """Resolve all pending asks with the deny default; shutdown never hangs."""
        for pending in self._pending.values():
            if not pending.future.done():
                deny_value = _deny_default(pending.question)
                pending.future.set_result(deny_value)
        self._pending.clear()


def _callback_chat_id(callback_query: dict[str, Any]) -> str | None:
    """Return the chat id of the message the pressed button belongs to."""
    message = callback_query.get("message")
    chat = message.get("chat") if isinstance(message, dict) else None
    chat_id = chat.get("id") if isinstance(chat, dict) else None
    return str(chat_id) if isinstance(chat_id, int | str) else None


def _deny_default(question: Question) -> str:
    """Same rule as ``auto_deny``: deny option if present, else first option."""
    for option in question.options:
        if option.value == "deny":
            return option.value
    return question.options[0].value


def chat_id_for_session(session_id: str | None) -> str | None:
    """Extract the Telegram chat id from a session key.

    Session keys are shaped ``{profile}:telegram:{chat_id}`` where the chat id
    is percent-encoded by ``SessionManager.resolve_session``; the tail is
    unquoted here.  Returns ``None`` when *session_id* is missing or not a
    Telegram session.  Group chat ids are negative integers as strings.
    """
    if session_id and ":telegram:" in session_id:
        return unquote(session_id.rsplit(":", 1)[-1])
    return None


def resolve_owner_chat(host: object, session_id: str | None) -> str | None:
    """Resolve the owner Telegram chat for a (possibly worker) session.

    A worker session is not a Telegram session key: it resolves through its
    swarm roster, where the member's ``owner_session_id`` is the coordinator
    session and the coordinator key carries the owner's chat id. Unknown or
    non-Telegram sessions fail closed with ``None``.
    """
    if session_id is None:
        return None
    direct = chat_id_for_session(session_id)
    if direct is not None:
        return direct
    for service in getattr(host, "services", ()):
        if not isinstance(service, SwarmService):
            continue
        for member in service.roster.members():
            if member.session_id == session_id:
                return chat_id_for_session(member.owner_session_id)
    return None
