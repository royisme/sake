"""Tests for ``sake.agent.judge`` (G1).

Covers:
- Successful satisfied / not-satisfied / impossible verdicts.
- Markdown-fenced JSON replies parse correctly.
- Empty / invalid JSON / wrong-shape replies → fail-open.
- Provider exceptions → fail-open with the exception message.
- The judge passes ``temperature=0`` and the right message ordering.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from sake.agent.judge import JUDGE_SYSTEM, JudgeService, Verdict, judge_user
from sake.agent.judge.service import _parse_reply, _strip_code_fence
from sake.provider.types.completion_response import (
    Choice,
    CompletionResponse,
    FinishReason,
)
from sake.provider.types.enums import Role
from sake.provider.types.message import Message


def _make_response(text: str) -> CompletionResponse:
    """Build a minimal CompletionResponse the judge can parse."""
    return CompletionResponse(
        id="test-id",
        choices=[
            Choice(
                index=0,
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=text),
            )
        ],
        model="test-model",
    )


def _make_provider(
    response_text: str | None = None, *, raises: Exception | None = None
) -> Any:
    """Fake ProviderClient with a recorded ``create_chat_completion``."""
    provider = AsyncMock()
    provider.with_no_sdk_retries = MagicMock(return_value=provider)
    if raises is not None:
        provider.create_chat_completion = AsyncMock(side_effect=raises)
    else:
        provider.create_chat_completion = AsyncMock(
            return_value=_make_response(response_text or "")
        )
    return provider


class TestStripCodeFence:
    def test_strips_json_fence(self) -> None:
        assert _strip_code_fence('```json\n{"ok": true}\n```') == '{"ok": true}'

    def test_strips_bare_fence(self) -> None:
        assert _strip_code_fence('```\n{"ok": true}\n```') == '{"ok": true}'

    def test_passes_through_unfenced(self) -> None:
        assert _strip_code_fence('{"ok": true}') == '{"ok": true}'


class TestParseReply:
    def test_satisfied(self) -> None:
        v = _parse_reply('{"ok": true, "reason": "file exists"}')
        assert v.ok is True
        assert v.impossible is False
        assert v.reason == "file exists"
        assert v.judge_failed is False

    def test_not_satisfied(self) -> None:
        v = _parse_reply('{"ok": false, "reason": "file missing"}')
        assert v.ok is False
        assert v.impossible is False
        assert v.reason == "file missing"
        assert v.judge_failed is False

    def test_impossible(self) -> None:
        v = _parse_reply('{"ok": false, "impossible": true, "reason": "no internet"}')
        assert v.ok is False
        assert v.impossible is True
        assert v.reason == "no internet"
        assert v.judge_failed is False

    def test_handles_fenced_reply(self) -> None:
        v = _parse_reply('```json\n{"ok": true, "reason": "ok"}\n```')
        assert v.ok is True
        assert v.judge_failed is False

    def test_empty_reply_is_unverified(self) -> None:
        v = _parse_reply("")
        assert v.ok is False
        assert v.judge_failed is True
        assert "empty" in v.reason.lower()

    def test_invalid_json_is_unverified(self) -> None:
        v = _parse_reply("this is not json")
        assert v.ok is False
        assert v.judge_failed is True
        assert "json" in v.reason.lower()

    def test_missing_required_field_is_unverified(self) -> None:
        # Missing "ok" — required.
        v = _parse_reply('{"reason": "..."}')
        assert v.ok is False
        assert v.judge_failed is True

    def test_wrong_type_is_unverified(self) -> None:
        # ok must be bool.
        v = _parse_reply('{"ok": "yes", "reason": "..."}')
        assert v.ok is False
        assert v.judge_failed is True


class TestEvaluate:
    @pytest.mark.asyncio
    async def test_satisfied_round_trip(self) -> None:
        provider = _make_provider('{"ok": true, "reason": "done"}')
        judge = JudgeService(provider=provider, model="test-model")
        verdict = await judge.evaluate(
            condition="file foo.txt exists",
            transcript=[Message(role=Role.USER, content="prior turn")],
        )
        assert verdict == Verdict(ok=True, impossible=False, reason="done")

    @pytest.mark.asyncio
    async def test_provider_exception_is_unverified(self) -> None:
        provider = _make_provider(raises=RuntimeError("network down"))
        judge = JudgeService(provider=provider, model="test-model")
        verdict = await judge.evaluate(
            condition="anything",
            transcript=[],
        )
        assert verdict.ok is False
        assert verdict.judge_failed is True
        assert "network down" in verdict.reason

    @pytest.mark.asyncio
    async def test_no_choices_is_unverified(self) -> None:
        provider = AsyncMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            return_value=CompletionResponse(id="t", choices=[], model="test-model")
        )
        judge = JudgeService(provider=provider, model="test-model")
        verdict = await judge.evaluate(condition="x", transcript=[])
        assert verdict.ok is False
        assert verdict.judge_failed is True
        assert "no choices" in verdict.reason.lower()

    @pytest.mark.asyncio
    async def test_temperature_is_zero(self) -> None:
        provider = _make_provider('{"ok": true, "reason": "ok"}')
        judge = JudgeService(provider=provider, model="test-model")
        await judge.evaluate(condition="x", transcript=[])
        kwargs = provider.create_chat_completion.call_args.kwargs
        assert kwargs.get("temperature") == 0
        assert kwargs.get("model") == "test-model"

    @pytest.mark.asyncio
    async def test_message_order_is_system_transcript_user(self) -> None:
        provider = _make_provider('{"ok": true, "reason": "ok"}')
        judge = JudgeService(provider=provider, model="test-model")
        transcript = [
            Message(role=Role.USER, content="first user"),
            Message(role=Role.ASSISTANT, content="first reply"),
        ]
        await judge.evaluate(condition="my condition", transcript=transcript)
        # First positional arg is the messages list (already model_dump'd).
        sent = provider.create_chat_completion.call_args.args[0]
        # System first, then transcript verbatim, then trailing user with condition.
        assert sent[0]["role"] == Role.SYSTEM
        assert sent[0]["content"] == JUDGE_SYSTEM
        assert sent[1]["role"] == Role.USER
        assert sent[1]["content"] == "first user"
        assert sent[2]["role"] == Role.ASSISTANT
        assert sent[2]["content"] == "first reply"
        assert sent[-1]["role"] == Role.USER
        assert "my condition" in sent[-1]["content"]
        # Should match the prompt-helper output exactly.
        assert sent[-1]["content"] == judge_user("my condition")

    @pytest.mark.asyncio
    async def test_custom_system_prompt_is_honoured(self) -> None:
        provider = _make_provider('{"ok": true, "reason": "ok"}')
        judge = JudgeService(
            provider=provider,
            model="test-model",
            system_prompt="custom system prompt",
        )
        await judge.evaluate(condition="x", transcript=[])
        sent = provider.create_chat_completion.call_args.args[0]
        assert sent[0]["content"] == "custom system prompt"

    @pytest.mark.asyncio
    async def test_invalid_json_reply_is_unverified(self) -> None:
        provider = _make_provider("definitely not json {")
        judge = JudgeService(provider=provider, model="test-model")
        verdict = await judge.evaluate(condition="x", transcript=[])
        assert verdict.ok is False
        assert verdict.judge_failed is True

    @pytest.mark.asyncio
    async def test_impossible_verdict(self) -> None:
        provider = _make_provider(
            '{"ok": false, "impossible": true, "reason": "no internet"}'
        )
        judge = JudgeService(provider=provider, model="test-model")
        verdict = await judge.evaluate(condition="x", transcript=[])
        assert verdict.ok is False
        assert verdict.impossible is True
        assert verdict.judge_failed is False


class TestVerdictDataclass:
    def test_defaults(self) -> None:
        v = Verdict(ok=True)
        assert v.ok is True
        assert v.impossible is False
        assert v.reason == ""
        assert v.judge_failed is False

    def test_immutable(self) -> None:
        from dataclasses import FrozenInstanceError

        v = Verdict(ok=True)
        with pytest.raises(FrozenInstanceError):
            v.ok = False  # type: ignore[misc]


def test_judge_user_includes_condition() -> None:
    text = judge_user("file foo.txt exists")
    assert "file foo.txt exists" in text
    assert "transcript" in text.lower()
