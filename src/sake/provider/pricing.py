"""KV-cache-aware usage pricing and an idempotent per-session cost meter."""

from __future__ import annotations

import math
from typing import Any, Protocol

from pydantic import BaseModel, Field

from sake.provider import model_registry
from sake.provider.model_registry import UNKNOWN, ModelInfo

_CACHED_TOKEN_KEYS = ("cached_tokens", "cache_read_input_tokens")
_CACHE_WRITE_KEYS = ("cache_write_tokens", "cache_creation_input_tokens")


class Usage(Protocol):
    """Token accounting of one completion; ``CompletionUsage`` satisfies it."""

    prompt_tokens: int | None
    completion_tokens: int | None


class ModelRegistry(Protocol):
    """Model metadata lookup; ``sake.provider.model_registry`` satisfies it."""

    def lookup(self, model: str | None) -> ModelInfo: ...


class CostBreakdown(BaseModel):
    """Per-call cost, split by token class."""

    model: str
    prompt_tokens: int
    cached_tokens: int
    cache_write_tokens: int = 0
    uncached_prompt_tokens: int
    completion_tokens: int
    input_cost_usd: float
    cached_cost_usd: float
    cache_write_cost_usd: float = 0.0
    output_cost_usd: float
    total_cost_usd: float
    cache_hit_ratio: float


class ModelMeter(BaseModel):
    """Accumulated calls, tokens and cost for one model."""

    calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    cache_hit_ratio: float = 0.0


class MeterSummary(BaseModel):
    """JSON-serializable session cost roll-up."""

    total_calls: int = 0
    total_cost_usd: float = 0.0
    overall_cache_hit_ratio: float = 0.0
    by_model: dict[str, ModelMeter] = Field(default_factory=dict)


def _amount(value: object) -> float:
    """A non-negative finite number, else ``0.0``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value) if math.isfinite(value) and value >= 0 else 0.0


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _usage_fields(usage: Usage | dict[str, Any] | None) -> dict[str, Any]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return usage
    if isinstance(usage, BaseModel):
        return usage.model_dump()
    return dict(getattr(usage, "__dict__", {}))


def _nested_int(fields: dict[str, Any], *keys: str) -> int:
    for key in keys:
        if (value := fields.get(key)) is not None:
            return int(_amount(value))
    for details in fields.values():
        if isinstance(details, dict):
            for key in keys:
                if (value := details.get(key)) is not None:
                    return int(_amount(value))
    return 0


def cache_write_rate(info: ModelInfo, input_rate: float) -> float:
    """Anthropic bills a 5-minute cache write at 1.25x input; others at 1.0x."""
    return input_rate * (1.25 if info.provider_kind == "anthropic" else 1.0)


def compute_usage_cost(
    model: str | None,
    usage: Usage | dict[str, Any] | None,
    *,
    registry: ModelRegistry | None = None,
) -> CostBreakdown:
    """Price one completion from its token usage and registry unit prices.

    Never raises: unknown models, missing fields and negative or non-finite
    counts or prices price at zero. Cached tokens are capped at the prompt and
    cache writes at the tokens left after cache reads.
    """
    fields = _usage_fields(usage)
    prompt = int(_amount(fields.get("prompt_tokens")))
    cached = min(prompt, _nested_int(fields, *_CACHED_TOKEN_KEYS))
    cache_write = min(prompt - cached, _nested_int(fields, *_CACHE_WRITE_KEYS))
    uncached = prompt - cached - cache_write
    completion = int(_amount(fields.get("completion_tokens")))
    info = (registry or model_registry).lookup(model or "")
    if not isinstance(info, ModelInfo):
        info = UNKNOWN
    input_rate = _amount(info.input_cost_per_token)
    cached_rate = _amount(info.cache_read_input_token_cost) or input_rate
    input_cost = uncached * input_rate
    cached_cost = cached * cached_rate
    cache_write_cost = cache_write * cache_write_rate(info, input_rate)
    output_cost = completion * _amount(info.output_cost_per_token)
    return CostBreakdown(
        model=model or "",
        prompt_tokens=prompt,
        cached_tokens=cached,
        cache_write_tokens=cache_write,
        uncached_prompt_tokens=uncached,
        completion_tokens=completion,
        input_cost_usd=input_cost,
        cached_cost_usd=cached_cost,
        cache_write_cost_usd=cache_write_cost,
        output_cost_usd=output_cost,
        total_cost_usd=input_cost + cached_cost + cache_write_cost + output_cost,
        cache_hit_ratio=_ratio(cached, prompt),
    )


class SessionTokenMeter:
    """Accumulates :class:`CostBreakdown` values across a session's turns.

    ``add`` is idempotent per ``call_id``: a replayed call is ignored and
    reported with ``False``. Breakdowns without a ``call_id`` are always
    counted.
    """

    def __init__(self) -> None:
        self._seen_calls: set[str] = set()
        self._meters: dict[str, ModelMeter] = {}

    def add(self, breakdown: CostBreakdown, *, call_id: str | None = None) -> bool:
        if call_id is not None:
            if call_id in self._seen_calls:
                return False
            self._seen_calls.add(call_id)
        meter = self._meters.setdefault(breakdown.model, ModelMeter())
        meter.calls += 1
        meter.prompt_tokens += max(0, breakdown.prompt_tokens)
        meter.cached_tokens += max(0, breakdown.cached_tokens)
        meter.completion_tokens += max(0, breakdown.completion_tokens)
        meter.total_cost_usd += max(0.0, breakdown.total_cost_usd)
        return True

    def summary(self) -> MeterSummary:
        meters = list(self._meters.values())
        for meter in meters:
            meter.cache_hit_ratio = _ratio(meter.cached_tokens, meter.prompt_tokens)
        cached = sum(meter.cached_tokens for meter in meters)
        prompt = sum(meter.prompt_tokens for meter in meters)
        return MeterSummary(
            total_calls=sum(meter.calls for meter in meters),
            total_cost_usd=sum(meter.total_cost_usd for meter in meters),
            overall_cache_hit_ratio=_ratio(cached, prompt),
            by_model={name: meter.model_copy() for name, meter in self._meters.items()},
        )
