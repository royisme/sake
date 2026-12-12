"""Tests for the TelegramAsker inline-keyboard approval flow (C-C Slice 4)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from sake.agent.harness.ask import Choice, Question
from sake.config import TelegramPolicy
from sake.server.telegram import TelegramError
from sake.server.telegram.ask import TelegramAsker, chat_id_for_session

# --- FakeApi ---------------------------------------------------------------


class FakeApi:
    """In-memory TelegramApi double recording all method calls."""

    def __init__(self, *, send_error: TelegramError | None = None) -> None:
        self.sent_messages: list[dict[str, Any]] = []
        self.callback_answers: list[tuple[str, str | None]] = []
        self.edits: list[dict[str, Any]] = []
        self._send_error = send_error
        self._message_id_counter = 100

    async def send_message(
        self,
        chat_id: str,
        text: str,
        *,
        parse_mode: str | None = None,
        reply_to: int | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._send_error is not None:
            raise self._send_error
        self._message_id_counter += 1
        record: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "reply_markup": reply_markup,
            "result": {"message_id": self._message_id_counter},
        }
        self.sent_messages.append(record)
        return record["result"]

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
        self.edits.append(
            {
                "chat_id": chat_id,
                "message_id": message_id,
                "text": text,
                "reply_markup": reply_markup,
            }
        )


def _question(prompt: str = "Approve?", *, deny: bool = True) -> Question:
    options = [Choice(label="Allow once", value="once")]
    if deny:
        options.append(Choice(label="Deny", value="deny"))
    return Question(prompt=prompt, options=options)


def _callback(
    qid: str,
    idx: int,
    *,
    from_id: int = 1,
    first_name: str = "Owner",
    cq_id: str = "cq-1",
    data: str | None = None,
    chat_id: int | None = 200,
) -> dict[str, Any]:
    if data is None:
        data = f"ask:{qid}:{idx}"
    callback: dict[str, Any] = {
        "id": cq_id,
        "data": data,
        "from": {"id": from_id, "first_name": first_name},
    }
    if chat_id is not None:
        callback["message"] = {"chat": {"id": chat_id}}
    return callback


# --- ask() sends prompt with one-button-per-row keyboard -------------------


@pytest.mark.asyncio
async def test_ask_sends_prompt_with_one_button_per_row_keyboard() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    question = _question()

    # Start ask; it will block on the future.  We don't need to resolve it
    # for this assertion - just check the sent message.
    task = asyncio.create_task(asker.ask(question, "200"))
    await asyncio.sleep(0.05)  # let send_message execute
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(api.sent_messages) == 1
    sent = api.sent_messages[0]
    assert sent["chat_id"] == "200"
    assert sent["text"] == "Approve?"
    keyboard = sent["reply_markup"]
    assert keyboard is not None
    rows = keyboard["inline_keyboard"]
    assert len(rows) == 2  # one button per row
    assert len(rows[0]) == 1
    assert len(rows[1]) == 1
    # callback_data format: ask:{qid}:{idx}
    assert rows[0][0]["callback_data"].startswith("ask:")
    assert rows[0][0]["callback_data"].endswith(":0")
    assert rows[1][0]["callback_data"].endswith(":1")
    # Both share the same qid.
    qid0 = rows[0][0]["callback_data"].split(":")[1]
    qid1 = rows[1][0]["callback_data"].split(":")[1]
    assert qid0 == qid1
    await asker.close()


# --- label truncation at 64 chars ------------------------------------------


@pytest.mark.asyncio
async def test_ask_truncates_label_at_64_chars() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    long_label = "A" * 100
    question = Question(
        prompt="Pick",
        options=[
            Choice(label=long_label, value="a"),
            Choice(label="short", value="b"),
        ],
    )

    task = asyncio.create_task(asker.ask(question, "200"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    rows = api.sent_messages[0]["reply_markup"]["inline_keyboard"]
    assert len(rows[0][0]["text"]) == 64
    assert rows[1][0]["text"] == "short"
    await asker.close()


# --- Valid press by allowed user -> ask() returns choice.value -------------


@pytest.mark.asyncio
async def test_valid_press_returns_choice_value() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    question = _question()

    task = asyncio.create_task(asker.ask(question, "200"))
    await asyncio.sleep(0.05)

    # Extract qid from the sent keyboard.
    rows = api.sent_messages[0]["reply_markup"]["inline_keyboard"]
    qid = rows[0][0]["callback_data"].split(":")[1]

    # Press "Allow once" (idx=0).
    await asker.handle_callback(_callback(qid, 0, from_id=1, first_name="Alice"))

    result = await asyncio.wait_for(task, timeout=1)
    assert result == "once"

    # answerCallbackQuery called with the label.
    assert api.callback_answers == [("cq-1", "Allow once")]

    # Message edited with keyboard removed (reply_markup is None).
    assert len(api.edits) == 1
    edit = api.edits[0]
    assert edit["reply_markup"] is None
    assert "✅" in edit["text"]
    assert "Allow once" in edit["text"]
    assert "Alice" in edit["text"]


# --- Deny press -> "❌" in edited text -------------------------------------


@pytest.mark.asyncio
async def test_deny_press_shows_cross_in_edited_text() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    question = _question()

    task = asyncio.create_task(asker.ask(question, "200"))
    await asyncio.sleep(0.05)

    rows = api.sent_messages[0]["reply_markup"]["inline_keyboard"]
    qid = rows[1][0]["callback_data"].split(":")[1]  # deny button

    await asker.handle_callback(_callback(qid, 1, from_id=1))
    result = await asyncio.wait_for(task, timeout=1)
    assert result == "deny"

    assert len(api.edits) == 1
    assert "❌" in api.edits[0]["text"]
    assert "Deny" in api.edits[0]["text"]


# --- Unauthorized presser -> toast, pending NOT consumed -------------------


@pytest.mark.asyncio
async def test_unauthorized_press_does_not_consume_pending() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    question = _question()

    task = asyncio.create_task(asker.ask(question, "200"))
    await asyncio.sleep(0.05)

    rows = api.sent_messages[0]["reply_markup"]["inline_keyboard"]
    qid = rows[0][0]["callback_data"].split(":")[1]

    # Unauthorized presser (id=999 not in allowed_users).
    await asker.handle_callback(_callback(qid, 0, from_id=999, cq_id="bad-cq"))

    assert api.callback_answers == [("bad-cq", "⛔ Not authorized")]

    # Pending still alive - an authorized press should now work.
    await asker.handle_callback(_callback(qid, 0, from_id=1, cq_id="good-cq"))

    result = await asyncio.wait_for(task, timeout=1)
    assert result == "once"
    assert api.callback_answers[-1] == ("good-cq", "Allow once")


# --- Callback must come from the chat the question was sent to -------------


@pytest.mark.asyncio
async def test_callback_from_other_chat_is_rejected() -> None:
    """An allowlisted user in another chat must not approve a tool call asked
    elsewhere just by knowing its qid."""
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    task = asyncio.create_task(asker.ask(_question(), "200"))
    await asyncio.sleep(0.05)
    rows = api.sent_messages[0]["reply_markup"]["inline_keyboard"]
    qid = rows[0][0]["callback_data"].split(":")[1]

    await asker.handle_callback(_callback(qid, 0, from_id=1, chat_id=999))

    assert api.callback_answers == [("cq-1", "⛔ Not authorized")]
    assert qid in asker._pending
    assert not task.done()

    # The originating chat can still resolve it.
    await asker.handle_callback(
        _callback(qid, 0, from_id=1, chat_id=200, cq_id="origin-cq")
    )
    assert await asyncio.wait_for(task, timeout=1) == "once"


@pytest.mark.asyncio
async def test_callback_without_message_chat_fails_closed() -> None:
    """A callback that cannot name its originating chat is never trusted."""
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    task = asyncio.create_task(asker.ask(_question(), "200"))
    await asyncio.sleep(0.05)
    rows = api.sent_messages[0]["reply_markup"]["inline_keyboard"]
    qid = rows[0][0]["callback_data"].split(":")[1]

    await asker.handle_callback(_callback(qid, 0, from_id=1, chat_id=None))

    assert api.callback_answers == [("cq-1", "⛔ Not authorized")]
    assert qid in asker._pending
    await asker.close()
    assert await asyncio.wait_for(task, timeout=1) == "deny"


# --- Stale qid -> "Already resolved or expired" toast ----------------------


@pytest.mark.asyncio
async def test_stale_qid_answers_already_resolved() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))

    # No pending ask for this qid.
    await asker.handle_callback(_callback("deadbeef", 0, from_id=1))

    assert api.callback_answers == [("cq-1", "Already resolved or expired")]
    assert api.edits == []  # no edit attempted


# --- Malformed callback_data -----------------------------------------------


@pytest.mark.asyncio
async def test_malformed_callback_data_no_ask_prefix() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))

    await asker.handle_callback(
        {
            "id": "cq-1",
            "data": "something_else:0",
            "from": {"id": 1, "first_name": "Owner"},
        }
    )
    # Answered with no text, no edit, no crash.
    assert api.callback_answers == [("cq-1", None)]
    assert api.edits == []


@pytest.mark.asyncio
async def test_malformed_callback_data_non_int_idx() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))

    await asker.handle_callback(
        {
            "id": "cq-1",
            "data": "ask:abcd:xyz",
            "from": {"id": 1, "first_name": "Owner"},
        }
    )
    assert api.callback_answers == [("cq-1", None)]


@pytest.mark.asyncio
async def test_out_of_range_idx_pending_intact() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    question = _question()

    task = asyncio.create_task(asker.ask(question, "200"))
    await asyncio.sleep(0.05)

    rows = api.sent_messages[0]["reply_markup"]["inline_keyboard"]
    qid = rows[0][0]["callback_data"].split(":")[1]

    # idx=99 is out of range; pending should stay.
    await asker.handle_callback(_callback(qid, 99, from_id=1, cq_id="oob-cq"))
    assert api.callback_answers == [("oob-cq", None)]

    # A valid press should still work.
    await asker.handle_callback(_callback(qid, 0, from_id=1, cq_id="ok-cq"))
    result = await asyncio.wait_for(task, timeout=1)
    assert result == "once"


@pytest.mark.asyncio
async def test_malformed_from_field_answers_and_returns() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))

    # Missing "from" entirely.
    await asker.handle_callback({"id": "cq-1", "data": "ask:abc:0"})
    assert api.callback_answers == [("cq-1", None)]


# --- Timeout -> deny value, message edited to expired ----------------------


@pytest.mark.asyncio
async def test_timeout_returns_deny_and_edits_expired() -> None:
    api = FakeApi()
    asker = TelegramAsker(
        api, policy=TelegramPolicy(allowed_users=[1]), timeout_seconds=0.05
    )
    question = _question()

    result = await asker.ask(question, "200")

    assert result == "deny"
    assert len(api.edits) == 1
    assert "expired" in api.edits[0]["text"].lower()
    assert asker._pending == {}  # dict empty after timeout


# --- close() resolves pending ask with deny value --------------------------


@pytest.mark.asyncio
async def test_close_resolves_pending_with_deny_value() -> None:
    api = FakeApi()
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    question = _question()

    task = asyncio.create_task(asker.ask(question, "200"))
    await asyncio.sleep(0.05)

    await asker.close()

    result = await asyncio.wait_for(task, timeout=1)
    assert result == "deny"
    assert asker._pending == {}


# --- send failure -> returns deny value without hanging --------------------


@pytest.mark.asyncio
async def test_send_failure_returns_deny_value() -> None:
    api = FakeApi(send_error=TelegramError("boom"))
    asker = TelegramAsker(api, policy=TelegramPolicy(allowed_users=[1]))
    question = _question()

    result = await asker.ask(question, "200")
    assert result == "deny"
    assert asker._pending == {}


# --- chat_id_for_session ---------------------------------------------------


def test_chat_id_for_session_normal_dm() -> None:
    assert chat_id_for_session("coding:telegram:12345") == "12345"


def test_chat_id_for_session_negative_group_id() -> None:
    assert chat_id_for_session("coding:telegram:-100987") == "-100987"


def test_chat_id_for_session_percent_decodes_chat_id() -> None:
    assert chat_id_for_session("coding:telegram:a%2Fb") == "a/b"


def test_chat_id_for_session_none() -> None:
    assert chat_id_for_session(None) is None


def test_chat_id_for_session_non_telegram() -> None:
    assert chat_id_for_session("coding:acp:xyz") is None


def test_chat_id_for_session_empty_string() -> None:
    assert chat_id_for_session("") is None
