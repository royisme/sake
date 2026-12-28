"""Single-shot side-channel LLM queries for harness and extension consumers.

The exchange never enters the conversation; only its usage is traced.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace
from typing import Protocol

from sake.agent.harness.subagents import (
    ModelSpecHost,
    resolve_model_spec,
    spec_profile,
)
from sake.agent.runtime.aux_metering import metered, no_sdk_retries
from sake.agent.runtime.nested import current_active_model_spec
from sake.agent.tools.types import ToolExecutionError
from sake.provider.exceptions import LlmError
from sake.provider.model_registry import vision_support
from sake.provider.types import (
    FinishReason,
    ImageAttachment,
    Message,
    ReasoningLevel,
    Role,
)
from sake.roles import resolve_role_model

logger = logging.getLogger(__name__)


@dataclass
class SideQueryStats:
    """Token and outcome counts for side-channel calls."""

    calls: int = 0
    failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class SideQueryLedger:
    """In-memory per-caller side-query usage ledger."""

    by_caller: dict[str, SideQueryStats] = field(default_factory=dict)

    def record(
        self,
        *,
        caller: str,
        ok: bool,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> None:
        stats = self.by_caller.setdefault(caller, SideQueryStats())
        stats.calls += 1
        if not ok:
            stats.failed += 1
        stats.prompt_tokens += prompt_tokens
        stats.completion_tokens += completion_tokens
        stats.cached_tokens += cached_tokens

    def total(self) -> SideQueryStats:
        result = SideQueryStats()
        for stats in self.by_caller.values():
            result.calls += stats.calls
            result.failed += stats.failed
            result.prompt_tokens += stats.prompt_tokens
            result.completion_tokens += stats.completion_tokens
            result.cached_tokens += stats.cached_tokens
        return result

    def snapshot(self) -> dict[str, SideQueryStats]:
        return {name: replace(self.by_caller[name]) for name in sorted(self.by_caller)}

    def cache_hit_pct(self) -> int | None:
        total = self.total()
        if total.prompt_tokens > 0 and total.cached_tokens > 0:
            return round(total.cached_tokens * 100 / total.prompt_tokens)
        return None

    def clear(self) -> None:
        self.by_caller.clear()


class SideQueryHost(ModelSpecHost, Protocol):
    """Session slice required to run an untaped side query."""


def _ledger_for(owner: SideQueryHost) -> SideQueryLedger | None:
    ledger = getattr(getattr(owner, "run_state", None), "side_query_ledger", None)
    return ledger if isinstance(ledger, SideQueryLedger) else None


async def side_query(
    owner: SideQueryHost,
    prompt: str,
    *,
    slot: str = "fast",
    max_tokens: int = 48,
    timeout_s: float = 8.0,
    reasoning: ReasoningLevel = ReasoningLevel.NONE,
    allow_default_fallback: bool = False,
    complete_only: bool = False,
    caller: str = "extension",
) -> str | None:
    """Run an unprojected, single-shot completion against a role slot.

    ``complete_only`` returns ``None`` instead of an answer cut off at the limit.
    """
    if owner.provider is None:
        return None
    if (
        not allow_default_fallback
        and resolve_role_model(slot, owner.role_models) is None
    ):
        return None
    ledger = _ledger_for(owner)
    try:
        client, model, _ = resolve_model_spec(owner, slot)
        client = no_sdk_retries(client)
        tape = getattr(getattr(owner, "session", None), "tape", None)
        provider = spec_profile(owner, slot)
        async with asyncio.timeout(timeout_s):
            prompt_tokens = 0
            completion_tokens = 0
            cached_tokens = 0
            if callable(getattr(client, "request_options", None)) and callable(
                getattr(client, "create_chat_completion", None)
            ):
                request_kwargs = client.request_options(
                    reasoning=reasoning, max_tokens=max_tokens
                )
                response = await metered(
                    client.create_chat_completion(
                        [{"role": Role.USER, "content": prompt}],
                        model=model,
                        **request_kwargs,
                    ),
                    tape,
                    source="side_query",
                    caller=caller,
                    model=model,
                    provider=provider,
                )
                text = (
                    (response.choices[0].message.content or "")
                    if response.choices
                    else ""
                )
                if complete_only and any(
                    choice.finish_reason == FinishReason.LENGTH
                    for choice in response.choices
                ):
                    logger.debug("side_query %s hit max_tokens", slot)
                    text = ""
                usage = response.usage
                if usage is not None:
                    prompt_tokens = usage.prompt_tokens or 0
                    completion_tokens = usage.completion_tokens or 0
                    details = usage.prompt_tokens_details
                    cached_tokens = (details.cached_tokens or 0) if details else 0
            else:
                text = await metered(
                    client.complete_simple(
                        prompt,
                        model=model,
                        reasoning=reasoning,
                        max_tokens=max_tokens,
                    ),
                    tape,
                    source="side_query",
                    caller=caller,
                    model=model,
                    provider=provider,
                )
    except (LlmError, TimeoutError, RuntimeError, KeyError) as exc:
        if ledger is not None:
            ledger.record(caller=caller, ok=False)
        logger.debug("side_query %s failed: %s", slot, exc)
        return None
    if ledger is not None:
        ledger.record(
            caller=caller,
            ok=True,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )
    return text.strip() or None


async def ask_image_question(
    owner: SideQueryHost,
    image: ImageAttachment,
    question: str,
    *,
    max_tokens: int = 1024,
    timeout_s: float = 60.0,
) -> str:
    """Delegate an image ``?q=`` question to the ``vision`` role (or default model)."""
    if owner.provider is None:
        raise ToolExecutionError("No provider is configured to answer image questions.")
    if resolve_role_model("vision", owner.role_models):
        spec = "vision"
    else:
        spec = current_active_model_spec() or "default"
    try:
        client, model, _ = resolve_model_spec(owner, spec)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise ToolExecutionError(
            f"Cannot resolve vision model for '{spec}': {exc}"
        ) from exc
    if vision_support(model) is False:
        raise ToolExecutionError(
            f"Resolved model '{model}' does not support image input. "
            "Configure a vision-capable model with `/roles vision <model>`."
        )
    client = no_sdk_retries(client)
    tape = getattr(getattr(owner, "session", None), "tape", None)
    provider = spec_profile(owner, spec)
    ledger = _ledger_for(owner)
    message = Message(role=Role.USER, content=question, images=[image])
    try:
        async with asyncio.timeout(timeout_s):
            request_kwargs = (
                client.request_options(
                    reasoning=ReasoningLevel.NONE, max_tokens=max_tokens
                )
                if callable(getattr(client, "request_options", None))
                else {}
            )
            response = await metered(
                client.create_chat_completion(
                    [message],
                    model=model,
                    **request_kwargs,
                ),
                tape,
                source="side_query",
                caller="read_image_question",
                model=model,
                provider=provider,
            )
            text = (
                (response.choices[0].message.content or "").strip()
                if response.choices
                else ""
            )
            usage = response.usage
            if ledger is not None:
                details = usage.prompt_tokens_details if usage is not None else None
                ledger.record(
                    caller="read_image_question",
                    ok=bool(text),
                    prompt_tokens=(usage.prompt_tokens or 0) if usage else 0,
                    completion_tokens=(usage.completion_tokens or 0) if usage else 0,
                    cached_tokens=(details.cached_tokens or 0) if details else 0,
                )
            if not text:
                raise ToolExecutionError(
                    "Vision model returned an empty answer for the image question."
                )
            return text
    except TimeoutError as exc:
        if ledger is not None:
            ledger.record(caller="read_image_question", ok=False)
        raise ToolExecutionError(
            f"Image question timed out after {timeout_s:g}s."
        ) from exc
    except LlmError as exc:
        if ledger is not None:
            ledger.record(caller="read_image_question", ok=False)
        raise ToolExecutionError(f"Vision model request failed: {exc}") from exc
