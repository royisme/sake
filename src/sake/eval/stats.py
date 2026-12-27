"""Tape accounting for eval trials: tokens, top-level and nested calls, bytes."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.capability.tools.ptc_envelope import CHANNELS_KEY
from sake.capability.tools.ptc_receipt import EFFECTS_KEY
from sake.capability.tools.ptc_types import TOOL_NAME
from sake.eval.models import UsageTotals

_NEVER_RAN = frozenset({"denied", "invalid_arguments", "unknown_tool"})
_WRITE_SIDE_EFFECTS = frozenset({"write", "git"})
_NESTED_FIELDS = (
    "nested_tool_calls",
    "nested_tool_errors",
    "nested_write_effects",
    "nested_unknown_effects",
)
_WORKER_FIELDS = ("worker_output_bytes", "worker_stdout_bytes")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


class _Tally:
    """Sums reported integers and counts how many reports each sum covers."""

    def __init__(self) -> None:
        self.totals: dict[str, int] = {}
        self.coverage: Counter[str] = Counter()

    def add(self, name: str, value: Any) -> None:
        if type(value) is not int or value < 0:
            return
        self.totals[name] = self.totals.get(name, 0) + value
        self.coverage[name] += 1


def _usage_tokens(usage: Mapping[str, Any]) -> dict[str, Any]:
    details = _mapping(usage.get("prompt_tokens_details"))

    def first(*values: Any) -> Any:
        return next((value for value in values if value is not None), None)

    return {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "cached_read_tokens": first(
            details.get("cached_tokens"),
            usage.get("cached_tokens"),
            usage.get("cache_read_input_tokens"),
        ),
        "cache_write_tokens": first(
            details.get("cache_write_tokens"),
            usage.get("cache_write_tokens"),
            usage.get("cache_creation_input_tokens"),
        ),
    }


def _trace_tokens(trace: Mapping[str, Any]) -> dict[str, Any]:
    """``trace.llm_call`` writes 0 for a missing value, so its 0 proves nothing."""
    return {
        "input_tokens": trace.get("prompt_tokens") or None,
        "output_tokens": trace.get("completion_tokens") or None,
        "cached_read_tokens": trace.get("cached_tokens") or None,
        "cache_write_tokens": trace.get("cache_write_tokens") or None,
    }


def _answered(llm_traces: Sequence[Mapping[str, Any]]) -> int:
    return sum(1 for t in llm_traces if not t.get("is_error"))


def _count_tokens(
    tally: _Tally,
    usages: Sequence[Mapping[str, Any]],
    llm_traces: Sequence[Mapping[str, Any]],
) -> None:
    reports = (
        [_usage_tokens(u) for u in usages]
        if usages
        else [_trace_tokens(t) for t in llm_traces]
    )
    for tokens in reports:
        for name, value in tokens.items():
            tally.add(name, value)
    tally.coverage["llm_calls"] = max(len(usages), _answered(llm_traces))


def _cost_totals(
    usages: Sequence[Mapping[str, Any]],
    llm_traces: Sequence[Mapping[str, Any]],
    aux_traces: Sequence[Mapping[str, Any]],
) -> tuple[float, float | None, bool]:
    """Return total cost, its auxiliary share, and whether every call is priced.

    Providers report no ``USAGE.cost``, so traces are authoritative; a tape
    without them falls back to it. Fewer answered traces than ``USAGE`` entries
    means some call has no trace, so its cost is missing from the total.
    """
    main = (
        [t.get("cost_usd") for t in llm_traces]
        if llm_traces
        else [u.get("cost") for u in usages]
    )
    aux = [t.get("cost_usd") for t in aux_traces]
    aux_cost = sum(float(c or 0.0) for c in aux)
    complete = all(c is not None for c in main) and not any(
        t.get("cost_unknown") for t in (*llm_traces, *aux_traces)
    )
    if llm_traces and len(usages) > _answered(llm_traces):
        complete = False
    total = sum(float(c or 0.0) for c in main) + aux_cost
    return total, aux_cost if aux else None, complete


def _effect_counts(effects: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "nested_write_effects": sum(
            e.get("state") == "completed"
            and e.get("side_effect") in _WRITE_SIDE_EFFECTS
            for e in effects
        ),
        "nested_unknown_effects": sum(
            e.get("state") == "unknown" and e.get("side_effect") != "read"
            for e in effects
        ),
    }


def _receipt_counts(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Nested counts of a run without traces; its errors are not recoverable."""
    calls = metadata.get("dispatch_count")
    counts: dict[str, Any] = {
        "nested_tool_calls": calls,
        "nested_tool_errors": 0 if calls == 0 else None,
    }
    effects = metadata.get(EFFECTS_KEY)
    if isinstance(effects, list) and not metadata.get(f"{EFFECTS_KEY}_omitted"):
        counts.update(_effect_counts([_mapping(effect) for effect in effects]))
    return counts


def _count_nested(
    tally: _Tally,
    results: Sequence[Mapping[str, Any]],
    dispatches: Iterable[Mapping[str, Any]],
) -> None:
    by_run: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for dispatch in dispatches:
        by_run[str(dispatch.get("parent_call_id"))].append(dispatch)
    runs = [
        r
        for r in results
        if r.get("tool_name") == TOOL_NAME and r.get("status") not in _NEVER_RAN
    ]
    run_ids = {str(r.get("tool_call_id")) for r in runs}
    tally.coverage["worker_runs"] = len(run_ids | by_run.keys())
    if not tally.coverage["worker_runs"]:
        tally.totals.update(dict.fromkeys((*_NESTED_FIELDS, *_WORKER_FIELDS), 0))
        return
    for group in by_run.values():
        tally.add("nested_tool_calls", len(group))
        tally.add("nested_tool_errors", sum(d.get("status") != "ok" for d in group))
        for name, value in _effect_counts(group).items():
            tally.add(name, value)
    for run in runs:
        metadata = _mapping(run.get("metadata"))
        if str(run.get("tool_call_id")) not in by_run:
            for name, value in _receipt_counts(metadata).items():
                tally.add(name, value)
        channels = _mapping(metadata.get(CHANNELS_KEY))
        tally.add("worker_output_bytes", metadata.get("full_bytes"))
        tally.add("worker_stdout_bytes", channels.get("stdout_bytes"))


def collect_usage(entries: Sequence[TapeEntry]) -> tuple[UsageTotals, float]:
    """Return one trial's accounting and its total cost in USD."""
    if not entries:
        return UsageTotals(), 0.0
    usages: list[Mapping[str, Any]] = []
    results: list[Mapping[str, Any]] = []
    traces: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for entry in entries:
        kind, payload = entry.kind_value, entry.payload
        if kind == TapeEntryKind.USAGE:
            usages.append(_mapping(payload.get("usage")))
        elif kind == TapeEntryKind.TOOL_RESULT:
            results.append(payload)
        elif kind == TapeEntryKind.EVENT:
            traces[str(payload.get("type"))].append(_mapping(payload.get("data")))
    tally = _Tally()
    _count_tokens(tally, usages, traces["trace.llm_call"])
    cost, aux_cost, complete = _cost_totals(
        usages, traces["trace.llm_call"], traces["trace.aux_llm_call"]
    )
    _count_nested(tally, results, traces["trace.ptc_dispatch"])
    totals = UsageTotals(
        tool_calls=len(results),
        tool_errors=sum(r.get("status") != "ok" for r in results),
        tool_result_bytes=sum(
            len(str(r.get("content") or "").encode("utf-8", errors="replace"))
            for r in results
        ),
        aux_cost_usd=aux_cost,
        cost_complete=complete,
        coverage=dict(tally.coverage),
        **tally.totals,
    )
    return totals, cost


def sum_usage(items: Iterable[UsageTotals]) -> UsageTotals:
    """Add totals up, leaving a field ``None`` only when no item reported it."""
    totals: dict[str, float] = {}
    coverage: Counter[str] = Counter()
    complete = True
    for item in items:
        coverage.update(item.coverage)
        complete = complete and item.cost_complete
        for name in UsageTotals.model_fields:
            value = getattr(item, name)
            if name not in ("coverage", "cost_complete") and value is not None:
                totals[name] = totals.get(name, 0) + value
    return UsageTotals.model_validate(
        {**totals, "cost_complete": complete, "coverage": dict(coverage)}
    )
