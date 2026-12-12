"""Untaped single-shot side-channel LLM queries for harness and extension consumers."""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from sake.agent.harness.subagents import ModelSpecHost, resolve_model_spec
from sake.provider.exceptions import LlmError
from sake.provider.types import ReasoningLevel
from sake.roles import resolve_role_model

logger = logging.getLogger(__name__)


class SideQueryHost(ModelSpecHost, Protocol):
    """Session slice required to run an untaped side query."""


async def side_query(
    owner: SideQueryHost,
    prompt: str,
    *,
    slot: str = "fast",
    max_tokens: int = 48,
    timeout_s: float = 8.0,
    reasoning: ReasoningLevel = ReasoningLevel.NONE,
    allow_default_fallback: bool = False,
) -> str | None:
    """Run an untaped, single-shot completion against a role slot."""
    if owner.provider is None:
        return None
    if (
        not allow_default_fallback
        and resolve_role_model(slot, owner.role_models) is None
    ):
        return None
    try:
        client, model, _ = resolve_model_spec(owner, slot)
        async with asyncio.timeout(timeout_s):
            text = await client.complete_simple(
                prompt,
                model=model,
                reasoning=reasoning,
                max_tokens=max_tokens,
            )
    except (LlmError, TimeoutError, RuntimeError, KeyError) as exc:
        logger.debug("side_query %s failed: %s", slot, exc)
        return None
    return text.strip() or None
