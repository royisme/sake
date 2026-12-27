"""Cache-efficiency arithmetic: tape records, aggregation, reporting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from sake.agent.runtime.tape import TapeEntryKind
from sake.provider import model_registry
from sake.provider.model_registry import UNKNOWN, ModelInfo
from sake.provider.pricing import compute_usage_cost

_SPIKE_DROP = 0.30
_SPIKE_MIN_PROMPT = 1000


@dataclass
class CacheRecord:
    model: str
    prompt_tokens: int
    cached_tokens: int | None
    cache_write_tokens: int | None
    completion_tokens: int
    latency_ms: float | None = None
    preceding_event: str | None = None

    @property
    def covered(self) -> bool:
        return self.cached_tokens is not None or self.cache_write_tokens is not None

    @property
    def hit_ratio(self) -> float | None:
        if self.cached_tokens is None or self.prompt_tokens <= 0:
            return None
        return min(self.cached_tokens, self.prompt_tokens) / self.prompt_tokens


@dataclass
class ModelStats:
    model: str
    calls: int = 0
    covered_calls: int = 0
    total_input: int = 0
    cached_read: int = 0
    cache_write: int = 0
    has_write_data: bool = False
    completion_tokens: int = 0
    cost_usd: float = 0.0
    baseline_usd: float = 0.0
    steady_input: int = 0
    steady_cached: int = 0
    # Prefill-rate samples: only prefill-dominated calls (see _fold_stats).
    pref_latency_ms_sum: float = 0.0
    pref_uncached_sum: int = 0


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _as_int(value: object) -> int:
    number = _finite_float(value)
    return max(0, int(number)) if number is not None else 0


def _first_int(*values: object) -> int | None:
    for value in values:
        number = _finite_float(value)
        if number is not None:
            return max(0, int(number))
    return None


def _usage_model(payload: dict[str, Any]) -> str:
    for key in ("model", "served_model"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return "unknown"


_BREAK_KINDS = {
    TapeEntryKind.COMPACTION.value,
    TapeEntryKind.PRUNE.value,
    TapeEntryKind.MODEL_CHANGE.value,
}
_BOUNDARY_EVENTS = {
    "loop.turn.start",
    "loop.turn.finish",
    "loop.finish",
    "trace.turn_outcome",
}


def extract_records(entries: list[Any]) -> list[CacheRecord]:
    """Fold tape entries into per-call cache records, in tape order.

    ``USAGE`` entries are the one record per call. A ``trace.llm_call``
    event never creates a record — it only enriches the nearest usage
    record with latency (before or after it in the tape), so the two
    sources can never double-count a call.
    """
    records: list[CacheRecord] = []
    pending_latency: float | None = None
    last_break: str | None = None
    prev_tool_count: int | None = None
    can_backfill = False
    for entry in entries:
        kind = getattr(entry, "kind_value", None) or getattr(entry, "kind", None)
        payload = getattr(entry, "payload", None) or {}
        if not isinstance(payload, dict):
            continue
        kind_value = str(getattr(kind, "value", kind))
        if kind_value in _BREAK_KINDS:
            last_break = kind_value
            pending_latency = None
            can_backfill = False
            continue
        if kind_value == TapeEntryKind.EVENT.value:
            event_type = payload.get("type")
            if not isinstance(event_type, str):
                continue
            data = payload.get("data")
            data = data if isinstance(data, dict) else {}
            if event_type in _BOUNDARY_EVENTS or event_type == "runtime.context.build":
                # Latency pairing never crosses a turn/context boundary.
                pending_latency = None
                can_backfill = False
            if event_type == "runtime.context.build":
                # Emitted before every call; only a tool-count change can
                # invalidate the reusable prefix.
                tool_count = data.get("tool_count")
                if (
                    isinstance(tool_count, int)
                    and not isinstance(tool_count, bool)
                    and prev_tool_count is not None
                    and tool_count != prev_tool_count
                ):
                    last_break = f"tool set changed ({prev_tool_count}->{tool_count})"
                if isinstance(tool_count, int) and not isinstance(tool_count, bool):
                    prev_tool_count = tool_count
            elif "compact" in event_type or event_type == "loop.model_change":
                last_break = event_type
                pending_latency = None
                can_backfill = False
            elif event_type == "trace.llm_call":
                if not data.get("is_error"):
                    latency = _finite_float(data.get("latency_ms"))
                    if latency is not None and latency > 0:
                        if can_backfill and records and records[-1].latency_ms is None:
                            records[-1].latency_ms = latency
                        else:
                            pending_latency = latency
                # One trace event pairs with at most one call, win or lose.
                can_backfill = False
            continue
        if kind_value != TapeEntryKind.USAGE.value:
            pending_latency = None
            can_backfill = False
            continue
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            continue
        details = usage.get("prompt_tokens_details")
        details = details if isinstance(details, dict) else {}
        records.append(
            CacheRecord(
                model=_usage_model(payload),
                prompt_tokens=_as_int(usage.get("prompt_tokens")),
                cached_tokens=_first_int(
                    details.get("cached_tokens"),
                    usage.get("cached_tokens"),
                    usage.get("cache_read_input_tokens"),
                ),
                cache_write_tokens=_first_int(
                    details.get("cache_write_tokens"),
                    usage.get("cache_write_tokens"),
                    usage.get("cache_creation_input_tokens"),
                ),
                completion_tokens=_as_int(usage.get("completion_tokens")),
                latency_ms=pending_latency,
                preceding_event=last_break,
            )
        )
        pending_latency = None
        last_break = None
        can_backfill = True
    return records


def _baseline_cost(model: str, prompt: int, completion: int) -> float:
    info = model_registry.lookup(model or "")
    if not isinstance(info, ModelInfo):
        info = UNKNOWN
    input_rate = _finite_float(info.input_cost_per_token) or 0.0
    output_rate = _finite_float(info.output_cost_per_token) or 0.0
    return prompt * max(0.0, input_rate) + completion * max(0.0, output_rate)


def _fold_stats(stats: ModelStats, record: CacheRecord, *, first: bool) -> None:
    prompt = record.prompt_tokens
    cached = min(record.cached_tokens or 0, prompt) if record.covered else 0
    stats.calls += 1
    stats.covered_calls += 1 if record.covered else 0
    stats.total_input += prompt
    stats.cached_read += cached
    stats.completion_tokens += record.completion_tokens
    if record.cache_write_tokens is not None:
        stats.has_write_data = True
        stats.cache_write += min(record.cache_write_tokens, max(0, prompt - cached))
    if not first:
        stats.steady_input += prompt
        stats.steady_cached += cached
    uncached = max(0, prompt - cached)
    # Only prefill-dominated calls may price a token: with mostly-cached
    # prompts the latency is decode/network bound and the per-token ratio
    # explodes. completion <= uncached keeps decode from dominating.
    if (
        record.latency_ms
        and record.latency_ms > 0
        and uncached >= 500
        and record.completion_tokens <= uncached
    ):
        stats.pref_latency_ms_sum += record.latency_ms
        stats.pref_uncached_sum += uncached


def aggregate_records(records: list[CacheRecord]) -> dict[str, ModelStats]:
    """Aggregate records per model; steady-state sums skip each model's first call."""
    models: dict[str, ModelStats] = {}
    seen_first: set[str] = set()
    for record in records:
        stats = models.get(record.model)
        if stats is None:
            stats = models[record.model] = ModelStats(model=record.model)
        first = record.model not in seen_first
        seen_first.add(record.model)
        _fold_stats(stats, record, first=first)
        _price_fold(stats, record)
    return models


def _pct(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator > 0 else 0.0


def _price_fold(stats: ModelStats, record: CacheRecord) -> None:
    usage: dict[str, Any] = {
        "prompt_tokens": record.prompt_tokens,
        "completion_tokens": record.completion_tokens,
    }
    if record.cached_tokens is not None:
        usage["cached_tokens"] = record.cached_tokens
    if record.cache_write_tokens is not None:
        usage["cache_write_tokens"] = record.cache_write_tokens
    stats.cost_usd += compute_usage_cost(record.model, usage).total_cost_usd
    stats.baseline_usd += _baseline_cost(
        record.model, record.prompt_tokens, record.completion_tokens
    )


def _model_line(stats: ModelStats) -> str:
    coverage = _pct(stats.covered_calls, stats.calls)
    parts = [
        f"{stats.model}: calls={stats.calls}",
        f"coverage={coverage:.1f}%",
        f"overall-hit={_pct(stats.cached_read, stats.total_input):.1f}%",
    ]
    if stats.steady_input > 0:
        parts.append(f"steady-hit={_pct(stats.steady_cached, stats.steady_input):.1f}%")
    parts.append(
        "write="
        + (
            f"{_pct(stats.cache_write, stats.total_input):.1f}%"
            if stats.has_write_data
            else "n/a"
        )
    )
    if stats.baseline_usd > 0:
        saved = stats.baseline_usd - stats.cost_usd
        saved_pct = 100.0 * saved / stats.baseline_usd
        parts.append(f"saved=${saved:.4f} ({saved_pct:.1f}%)")
    elif stats.pref_uncached_sum > 0 and stats.cached_read > 0:
        ms_per_token = stats.pref_latency_ms_sum / stats.pref_uncached_sum
        seconds = stats.cached_read * ms_per_token / 1000.0
        parts.append(f"est. prefill saved={seconds:.1f}s")
    return f"  {' · '.join(parts)}"


def render_report(
    models: dict[str, ModelStats],
    *,
    scope: str,
    records: list[CacheRecord] | None = None,
) -> str:
    """Render the ``/cache`` text report for aggregated ``models``."""
    lines = [f"Cache efficiency ({scope})"]
    total_calls = sum(s.calls for s in models.values())
    covered = sum(s.covered_calls for s in models.values())
    if total_calls == 0:
        lines.append("No model calls recorded yet.")
        return "\n".join(lines)
    lines.append(
        f"Calls: {total_calls} · cache fields present in {covered} "
        f"({_pct(covered, total_calls):.1f}%)"
    )
    if covered == 0:
        lines.append(
            "This endpoint does not report cache usage; token totals below "
            "are uncached prompt totals only."
        )
    for stats in models.values():
        lines.append(_model_line(stats))
    if any(s.has_write_data and s.baseline_usd > 0 for s in models.values()):
        lines.append(
            "Note: cache writes are billed at 1.25x the input rate on Anthropic "
            "models, 1.0x elsewhere."
        )
    if records:
        lines.extend(_trend_lines(records))
    return "\n".join(lines)


def _trend_lines(records: list[CacheRecord]) -> list[str]:
    lines = ["Recent calls (hit% per call):"]
    previous_by_model: dict[str, CacheRecord] = {}
    start = max(0, len(records) - 20)
    for index, record in enumerate(records):
        previous = previous_by_model.get(record.model)
        previous_by_model[record.model] = record
        if index < start:
            continue
        ratio = record.hit_ratio
        label = f"#{index + 1} {record.model} prompt={record.prompt_tokens:,}"
        label += f" hit={ratio * 100:.1f}%" if ratio is not None else " hit=n/a"
        if (
            ratio is not None
            and previous is not None
            and previous.hit_ratio is not None
            and record.prompt_tokens >= _SPIKE_MIN_PROMPT
            and previous.hit_ratio - ratio > _SPIKE_DROP
        ):
            cause = record.preceding_event or "no tape marker"
            label += f"  <- cache break (after {cause})"
        lines.append(f"  {label}")
    return lines
