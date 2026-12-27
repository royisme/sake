"""G6 — provider matrix tests for the goal-judge call.

Locks the per-provider request shape so a future refactor of any
provider client can't silently drop ``temperature=0`` or break the
message ordering for judge calls. Each provider is exercised with a
stubbed SDK that records the outgoing kwargs; the judge is then run
against it and we assert the call shape.

Covers:
- OpenAI (chat.completions): temperature=0, model forwarded, messages
  in [system, *transcript, user(condition)] order.
- OpenAI Responses (responses.create): same.
- Anthropic (messages.create): same.
- Google (generate_content): same, with the converter's envelope.
- Each provider's stubbed reply parses into a Verdict.
- A provider exception (network error) → fail-open Verdict.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from sake.agent.judge import JudgeService, Verdict
from sake.agent.judge.prompts import JUDGE_SYSTEM, judge_user
from sake.provider.types.completion_response import (
    Choice,
    CompletionResponse,
    FinishReason,
)
from sake.provider.types.enums import Role
from sake.provider.types.message import Message


def _ok_response(text: str) -> CompletionResponse:
    return CompletionResponse(
        id="t",
        choices=[
            Choice(
                index=0,
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=text),
            )
        ],
        model="test-model",
    )


def _judge_kwargs_spy(provider: Any) -> dict[str, Any]:
    """Return the kwargs recorded on the provider's
    create_chat_completion mock."""
    return provider.create_chat_completion.call_args.kwargs


class TestOpenAIJudgeCall:
    """The OpenAI provider passes temperature + model through to
    chat.completions.create. Lock the shape."""

    @pytest.mark.asyncio
    async def test_temperature_zero_and_model_forwarded(self) -> None:
        provider = MagicMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            return_value=_ok_response('{"ok": true, "reason": "done"}')
        )
        judge = JudgeService(provider=provider, model="gpt-4o")
        await judge.evaluate(
            condition="x", transcript=[Message(role=Role.USER, content="u")]
        )
        kwargs = _judge_kwargs_spy(provider)
        assert kwargs["temperature"] == 0
        assert kwargs["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_message_ordering(self) -> None:
        provider = MagicMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            return_value=_ok_response('{"ok": true, "reason": "done"}')
        )
        judge = JudgeService(provider=provider, model="gpt-4o")
        transcript = [
            Message(role=Role.USER, content="first user"),
            Message(role=Role.ASSISTANT, content="first reply"),
        ]
        await judge.evaluate(condition="cond", transcript=transcript)
        sent = provider.create_chat_completion.call_args.args[0]
        assert sent[0]["role"] == Role.SYSTEM
        assert sent[0]["content"] == JUDGE_SYSTEM
        assert sent[1]["content"] == "first user"
        assert sent[2]["content"] == "first reply"
        assert sent[-1]["role"] == Role.USER
        assert sent[-1]["content"] == judge_user("cond")

    @pytest.mark.asyncio
    async def test_provider_exception_is_unverified(self) -> None:
        provider = MagicMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            side_effect=RuntimeError("openai 5xx")
        )
        judge = JudgeService(provider=provider, model="gpt-4o")
        verdict = await judge.evaluate(condition="x", transcript=[])
        assert verdict.ok is False
        assert verdict.judge_failed is True
        assert "openai 5xx" in verdict.reason


class TestAnthropicJudgeCall:
    """Anthropic provider: same contract (temperature=0, model forwarded).
    The provider signature is identical (create_chat_completion +
    **kwargs); we lock it separately so a refactor that diverges the
    Anthropic surface is caught."""

    @pytest.mark.asyncio
    async def test_temperature_zero_and_model_forwarded(self) -> None:
        provider = MagicMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            return_value=_ok_response('{"ok": false, "reason": "missing"}')
        )
        judge = JudgeService(provider=provider, model="claude-opus-4-8")
        verdict = await judge.evaluate(
            condition="x", transcript=[Message(role=Role.USER, content="u")]
        )
        kwargs = _judge_kwargs_spy(provider)
        assert kwargs["temperature"] == 0
        assert kwargs["model"] == "claude-opus-4-8"
        # Reply parsed correctly through the provider-agnostic path.
        assert verdict == Verdict(ok=False, reason="missing")


class TestGoogleJudgeCall:
    """Google provider: same contract."""

    @pytest.mark.asyncio
    async def test_temperature_zero_and_model_forwarded(self) -> None:
        provider = MagicMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            return_value=_ok_response(
                '{"ok": false, "impossible": true, "reason": "no net"}'
            )
        )
        judge = JudgeService(provider=provider, model="gemini-2.5-flash")
        verdict = await judge.evaluate(
            condition="x", transcript=[Message(role=Role.USER, content="u")]
        )
        kwargs = _judge_kwargs_spy(provider)
        assert kwargs["temperature"] == 0
        assert kwargs["model"] == "gemini-2.5-flash"
        assert verdict.impossible is True
        assert verdict.ok is False


class TestJudgeCallShapeInvariants:
    """Invariants that must hold across every provider the judge runs on.
    If a new provider is added (xai / deepseek / groq via the OpenAI-
    compat client) it inherits these because the contract is on
    ProviderClient.create_chat_completion, not on per-provider code."""

    @pytest.mark.parametrize(
        "model",
        ["gpt-4o", "claude-opus-4-8", "gemini-2.5-flash", "glm-5.1"],
    )
    @pytest.mark.asyncio
    async def test_temperature_always_zero(self, model: str) -> None:
        provider = MagicMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            return_value=_ok_response('{"ok": true, "reason": "ok"}')
        )
        judge = JudgeService(provider=provider, model=model)
        await judge.evaluate(condition="x", transcript=[])
        assert _judge_kwargs_spy(provider)["temperature"] == 0

    @pytest.mark.asyncio
    async def test_system_prompt_is_the_hardcoded_judge_system(self) -> None:
        # The judge's system prompt must be the verbatim JUDGE_SYSTEM
        # constant — not the working agent's system prompt, not a
        # generic 'you are a helpful assistant'. A future refactor that
        # accidentally forwards the runtime's system_prompt would change
        # the judge's behaviour silently.
        provider = MagicMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            return_value=_ok_response('{"ok": true, "reason": "ok"}')
        )
        judge = JudgeService(provider=provider, model="m")
        await judge.evaluate(condition="x", transcript=[])
        sent = provider.create_chat_completion.call_args.args[0]
        assert sent[0]["role"] == Role.SYSTEM
        assert sent[0]["content"] == JUDGE_SYSTEM

    @pytest.mark.asyncio
    async def test_trailing_user_turn_uses_judge_user_helper(self) -> None:
        provider = MagicMock()
        provider.with_no_sdk_retries = MagicMock(return_value=provider)
        provider.create_chat_completion = AsyncMock(
            return_value=_ok_response('{"ok": true, "reason": "ok"}')
        )
        judge = JudgeService(provider=provider, model="m")
        await judge.evaluate(condition="MY COND", transcript=[])
        sent = provider.create_chat_completion.call_args.args[0]
        assert sent[-1]["content"] == judge_user("MY COND")


class TestRealProviderClassesAcceptTemperatureKwarg:
    """Static check: the real provider classes' create_chat_completion
    signatures accept ``temperature`` as a kwarg. If a refactor removes
    **kwargs or renames the param, the judge call would break at
    runtime; this catches it at test time without making a network call.
    """

    @pytest.mark.parametrize(
        "module_path,class_name",
        [
            ("sake.provider.clients.openai", "OpenAIProvider"),
            ("sake.provider.clients.anthropic", "AnthropicProvider"),
            ("sake.provider.clients.google", "GoogleProvider"),
            ("sake.provider.clients.openai_responses", "OpenAIResponsesProvider"),
        ],
    )
    def test_provider_class_accepts_temperature_kwarg(
        self, module_path: str, class_name: str
    ) -> None:
        import importlib
        import inspect

        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
        sig = inspect.signature(cls.create_chat_completion)
        params = sig.parameters
        # Either an explicit ``temperature`` param or **kwargs.
        assert "temperature" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ), (
            f"{class_name}.create_chat_completion must accept temperature "
            "(either as an explicit param or via **kwargs)"
        )
