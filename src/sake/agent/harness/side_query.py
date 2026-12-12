"""Untaped single-shot side-channel LLM queries for harness and extension consumers."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace
from typing import Protocol

from sake.agent.harness.subagents import ModelSpecHost, resolve_model_spec
from sake.provider.exceptions import LlmError
from sake.provider.types import ReasoningLevel, Role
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
    caller: str = "extension",
) -> str | None:
    """Run an untaped, single-shot completion against a role slot."""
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
                response = await client.create_chat_completion(
                    [{"role": Role.USER, "content": prompt}],
                    model=model,
                    **request_kwargs,
                )
                text = (
                    (response.choices[0].message.content or "")
                    if response.choices
                    else ""
                )
                usage = response.usage
                if usage is not None:
                    prompt_tokens = usage.prompt_tokens or 0
                    completion_tokens = usage.completion_tokens or 0
                    details = usage.prompt_tokens_details
                    cached_tokens = (details.cached_tokens or 0) if details else 0
            else:
                text = await client.complete_simple(
                    prompt,
                    model=model,
                    reasoning=reasoning,
                    max_tokens=max_tokens,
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
