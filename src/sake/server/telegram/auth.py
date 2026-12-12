"""Channel admission policy for the Telegram channel (C-C Slice 3).

Pure function so ``channel.py`` stays small and the policy is unit-testable
without a channel. Imports only stdlib + :mod:`sake.config` (no cycle:
config.py does not import server code).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sake.config import TelegramPolicy


@dataclass(frozen=True)
class Admit:
    """Result of admitting a Telegram message.

    Attributes:
        allowed: Whether the message passes the policy gate.
        reason: Short kebab string for the log line, e.g. "group-not-allowed".
        content: Message text with the @mention stripped (empty when the
            message has no ``text`` key).
    """

    allowed: bool
    reason: str
    content: str = ""


def _utf16_slice(text: str, offset: int, length: int) -> str:
    """Slice *text* at Telegram's UTF-16 code-unit offsets."""
    encoded = text.encode("utf-16-le")
    return encoded[offset * 2 : (offset + length) * 2].decode("utf-16-le")


def _find_mention(message: dict[str, Any], bot_username: str | None) -> int | None:
    """Return the entity index of the bot @mention, or ``None``."""
    if not bot_username:
        return None
    entities = message.get("entities")
    if not isinstance(entities, list):
        return None
    text = message.get("text")
    if not isinstance(text, str):
        return None
    target = f"@{bot_username}".lower()
    for i, entity in enumerate(entities):
        if not isinstance(entity, dict) or entity.get("type") != "mention":
            continue
        offset, length = entity.get("offset"), entity.get("length")
        if not isinstance(offset, int) or not isinstance(length, int):
            continue
        try:
            if _utf16_slice(text, offset, length).lower() == target:
                return i
        except (IndexError, UnicodeDecodeError):
            continue
    return None


def _is_reply_to_bot(message: dict[str, Any], bot_id: int | None) -> bool:
    """Check whether *message* is a reply to the bot."""
    if bot_id is None:
        return False
    reply = message.get("reply_to_message")
    if not isinstance(reply, dict):
        return False
    reply_from = reply.get("from")
    if not isinstance(reply_from, dict):
        return False
    rid = reply_from.get("id")
    return isinstance(rid, int) and rid == bot_id


def _strip_mention(text: str, offset: int, length: int) -> str:
    """Remove the UTF-16 slice [offset, offset+length) from *text*; strip ws.

    An entity whose offset/length splits a surrogate pair (astral-plane emoji)
    cannot be decoded; treat that as having no mention text and return the
    message unchanged rather than raising out of the poll loop.
    """
    encoded = text.encode("utf-16-le")
    try:
        before = encoded[: offset * 2].decode("utf-16-le")
        after = encoded[(offset + length) * 2 :].decode("utf-16-le")
    except (IndexError, UnicodeDecodeError):
        return text.strip()
    return (before + after).strip()


def admit_message(
    message: dict[str, Any],
    *,
    policy: TelegramPolicy,
    bot_id: int | None,
    bot_username: str | None,
) -> Admit:
    """Apply the channel admission policy to one Telegram message.

    Rules (deny-by-default at every step):

    1. ``from.is_bot`` and not ``allow_bots`` -> "bot-sender".
    2. DM (``chat.type == "private"``): ``from.id in allowed_users`` required
       -> "dm-user-not-allowed" or "ok".
    3. Group (``chat.type in {"group", "supergroup"}``):
       a. ``chat.id in group_allowed_chats`` required (empty list -> all
          groups denied) -> "group-not-allowed".
       b. ``from.id in allowed_users`` unless ``group_allow_all_members``
          -> "group-user-not-allowed".
       c. ``require_mention`` -> must @mention the bot (an ``entities`` item
          of type "mention" whose UTF-16 text slice equals
          ``@<bot_username>`` case-insensitively) or be a reply to the bot
          (``reply_to_message.from.id == bot_id``) -> "mention-required".
       Mention is stripped from the content before returning.
    4. ``channel`` chat type -> "channel-chat" (broadcast channels excluded).

    For non-text messages in mention-required groups, reply-to-bot is the
    only admission path (a non-text message cannot carry a mention entity).

    Returns an :class:`Admit` with ``content`` set to the mention-stripped
    text (or ``""`` when the message has no ``text`` key).
    """
    # --- malformed check ---
    from_user = message.get("from")
    if not isinstance(from_user, dict):
        return Admit(False, "malformed")
    from_id = from_user.get("id")
    if not isinstance(from_id, int):
        return Admit(False, "malformed")

    chat = message.get("chat")
    if not isinstance(chat, dict):
        return Admit(False, "malformed")
    chat_id = chat.get("id")
    if not isinstance(chat_id, int):
        return Admit(False, "malformed")
    chat_type = chat.get("type")
    if not isinstance(chat_type, str):
        return Admit(False, "malformed")

    has_text = isinstance(message.get("text"), str)
    raw_text = message.get("text", "") if has_text else ""

    # --- rule 1: bot sender ---
    if from_user.get("is_bot") and not policy.allow_bots:
        return Admit(False, "bot-sender")

    # --- rule 4: channel chat ---
    if chat_type == "channel":
        return Admit(False, "channel-chat")

    # --- rule 2: DM ---
    if chat_type == "private":
        if from_id in policy.allowed_users:
            return Admit(True, "ok", raw_text)
        return Admit(False, "dm-user-not-allowed")

    # --- rule 3: group ---
    if chat_type in ("group", "supergroup"):
        # 3a: chat gate
        if chat_id not in policy.group_allowed_chats:
            return Admit(False, "group-not-allowed")
        # 3b: sender gate
        if not policy.group_allow_all_members and from_id not in policy.allowed_users:
            return Admit(False, "group-user-not-allowed")
        # 3c: mention requirement
        if policy.require_mention:
            idx = _find_mention(message, bot_username)
            if idx is not None:
                entity = message["entities"][idx]
                if has_text:
                    content = _strip_mention(
                        raw_text, entity["offset"], entity["length"]
                    )
                    return Admit(True, "ok", content)
                return Admit(True, "ok", "")
            if _is_reply_to_bot(message, bot_id):
                return Admit(True, "ok", raw_text)
            return Admit(False, "mention-required")
        return Admit(True, "ok", raw_text)

    # Unknown chat type.
    return Admit(False, "malformed")
