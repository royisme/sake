"""Tests for the Telegram channel admission policy (C-C Slice 3).

Pure-function tests for :func:`admit_message` - each SPEC rule in both
directions, mention stripping, and the critical UTF-16 entity-offset case.
"""

from __future__ import annotations

from typing import Any

from sake.config import TelegramPolicy
from sake.server.telegram.auth import admit_message

BOT_ID = 100
BOT_USERNAME = "mybot"


def _msg(
    *,
    from_id: int = 1,
    is_bot: bool = False,
    chat_id: int = 200,
    chat_type: str = "private",
    text: str | None = "hello",
    entities: list[dict[str, Any]] | None = None,
    reply_to_message: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Telegram message dict for admission tests."""
    msg: dict[str, Any] = {
        "message_id": 1,
        "from": {"id": from_id, "is_bot": is_bot, "first_name": "Tester"},
        "chat": {"id": chat_id, "type": chat_type},
    }
    if text is not None:
        msg["text"] = text
    if entities is not None:
        msg["entities"] = entities
    if reply_to_message is not None:
        msg["reply_to_message"] = reply_to_message
    return msg


# --- rule 1: bot sender ----------------------------------------------------


def test_bot_sender_denied() -> None:
    msg = _msg(is_bot=True)
    policy = TelegramPolicy(allowed_users=[1])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "bot-sender"


def test_bot_sender_allowed_with_allow_bots() -> None:
    msg = _msg(is_bot=True)
    policy = TelegramPolicy(allowed_users=[1], allow_bots=True)
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"


# --- rule 2: DM ------------------------------------------------------------


def test_dm_allowed() -> None:
    msg = _msg(from_id=1, chat_type="private")
    policy = TelegramPolicy(allowed_users=[1])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"
    assert result.content == "hello"


def test_dm_user_not_allowed() -> None:
    msg = _msg(from_id=999, chat_type="private")
    policy = TelegramPolicy(allowed_users=[1])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "dm-user-not-allowed"


# --- rule 3a: group chat gate ----------------------------------------------


def test_group_not_allowed() -> None:
    msg = _msg(chat_id=300, chat_type="supergroup")
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[400])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "group-not-allowed"


def test_group_empty_chats_denies_all() -> None:
    msg = _msg(chat_id=300, chat_type="group")
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "group-not-allowed"


def test_group_chat_allowed() -> None:
    msg = _msg(chat_id=300, chat_type="supergroup")
    policy = TelegramPolicy(
        allowed_users=[1], group_allowed_chats=[300], require_mention=False
    )
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"


# --- rule 3b: group member gate --------------------------------------------


def test_group_user_not_allowed() -> None:
    msg = _msg(from_id=999, chat_id=300, chat_type="supergroup")
    policy = TelegramPolicy(
        allowed_users=[1], group_allowed_chats=[300], require_mention=False
    )
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "group-user-not-allowed"


def test_group_allow_all_members() -> None:
    msg = _msg(from_id=999, chat_id=300, chat_type="supergroup")
    policy = TelegramPolicy(
        allowed_users=[],
        group_allowed_chats=[300],
        group_allow_all_members=True,
        require_mention=False,
    )
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"


# --- rule 3c: require_mention ----------------------------------------------


def test_mention_passes_and_stripped() -> None:
    msg = _msg(
        chat_id=300,
        chat_type="supergroup",
        text="@mybot do something",
        entities=[{"type": "mention", "offset": 0, "length": 6}],
    )
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"
    assert result.content == "do something"


def test_mention_case_insensitive() -> None:
    msg = _msg(
        chat_id=300,
        chat_type="supergroup",
        text="@MyBot do something",
        entities=[{"type": "mention", "offset": 0, "length": 6}],
    )
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"
    assert result.content == "do something"


def test_mention_reply_to_bot_passes() -> None:
    reply = {"message_id": 99, "from": {"id": BOT_ID, "first_name": "Bot"}}
    msg = _msg(
        chat_id=300,
        chat_type="supergroup",
        text="yes please",
        reply_to_message=reply,
    )
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"
    assert result.content == "yes please"  # unchanged - reply path doesn't strip


def test_mention_neither_mention_nor_reply_denied() -> None:
    msg = _msg(chat_id=300, chat_type="supergroup", text="hello")
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "mention-required"


def test_mention_not_required_passes_without_mention() -> None:
    msg = _msg(chat_id=300, chat_type="supergroup", text="hello")
    policy = TelegramPolicy(
        allowed_users=[1], group_allowed_chats=[300], require_mention=False
    )
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"
    assert result.content == "hello"


def test_mention_wrong_username_denied() -> None:
    """A mention of a different bot does not satisfy require_mention."""
    msg = _msg(
        chat_id=300,
        chat_type="supergroup",
        text="@otherbot do something",
        entities=[{"type": "mention", "offset": 0, "length": 10}],
    )
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "mention-required"


def test_mention_entity_straddling_astral_emoji_does_not_raise() -> None:
    """UTF-16 offsets that split a surrogate pair must not raise.

    ``a😀 @mybot`` has the emoji at UTF-16 units 1-2, so offset 2 cuts it in
    half.  An undecodable slice means "no mention text" (message unchanged).
    """
    from sake.server.telegram.auth import _strip_mention

    text = "a😀 @mybot"
    assert _strip_mention(text, 2, 1) == text

    msg = _msg(
        chat_id=300,
        chat_type="supergroup",
        text=text,
        entities=[{"type": "mention", "offset": 2, "length": 5}],
    )
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.reason == "mention-required"


# --- rule 4: channel chat --------------------------------------------------


def test_channel_chat_denied() -> None:
    msg = _msg(chat_id=500, chat_type="channel")
    policy = TelegramPolicy(allowed_users=[1], allow_bots=True)
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "channel-chat"


# --- malformed -------------------------------------------------------------


def test_malformed_from_absent() -> None:
    msg: dict[str, Any] = {"chat": {"id": 1, "type": "private"}}
    policy = TelegramPolicy(allowed_users=[1])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "malformed"


def test_malformed_chat_absent() -> None:
    msg: dict[str, Any] = {"from": {"id": 1, "first_name": "T"}}
    policy = TelegramPolicy(allowed_users=[1])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "malformed"


def test_malformed_non_int_from_id() -> None:
    msg = _msg()
    msg["from"]["id"] = "not-int"  # type: ignore[assignment]
    policy = TelegramPolicy(allowed_users=[1])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "malformed"


def test_malformed_non_int_chat_id() -> None:
    msg = _msg()
    msg["chat"]["id"] = "not-int"  # type: ignore[assignment]
    policy = TelegramPolicy(allowed_users=[1])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "malformed"


# --- CJK/emoji mention offset (CRITICAL) -----------------------------------


def test_mention_cjk_emoji_offset() -> None:
    """Entity offsets are UTF-16 code units, not Python str indices.

    Text: "你好😀 @mybot do X"
    - 你 = 1 UTF-16 unit, 好 = 1, 😀 = 2 (surrogate pair), space = 1
    - @mybot starts at UTF-16 offset 5, length 6
    A naive Python slice text[5:11] would give "ybot d" (wrong).
    """
    text = "你好😀 @mybot do X"
    msg = _msg(
        chat_id=300,
        chat_type="supergroup",
        text=text,
        entities=[{"type": "mention", "offset": 5, "length": 6}],
    )
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"
    # @mybot removed; surrounding whitespace stripped.
    assert result.content == "你好😀  do X"


# --- non-text messages -----------------------------------------------------


def test_non_text_dm_allowed_content_empty() -> None:
    msg = _msg(text=None, chat_type="private")
    policy = TelegramPolicy(allowed_users=[1])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"
    assert result.content == ""


def test_non_text_group_reply_to_bot_allowed() -> None:
    """Non-text in mention-required group: reply-to-bot is the only path."""
    reply = {"message_id": 99, "from": {"id": BOT_ID, "first_name": "Bot"}}
    msg = _msg(
        text=None,
        chat_id=300,
        chat_type="supergroup",
        reply_to_message=reply,
    )
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert result.allowed
    assert result.reason == "ok"
    assert result.content == ""


def test_non_text_group_no_reply_denied() -> None:
    """Non-text in mention-required group without reply -> denied."""
    msg = _msg(text=None, chat_id=300, chat_type="supergroup")
    policy = TelegramPolicy(allowed_users=[1], group_allowed_chats=[300])
    result = admit_message(msg, policy=policy, bot_id=BOT_ID, bot_username=BOT_USERNAME)
    assert not result.allowed
    assert result.reason == "mention-required"
