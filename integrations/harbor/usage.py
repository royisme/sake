"""Tape parsing and per-call usage accounting for the Harbor adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_SOURCES = ("main", "subagent", "side_query", "compaction")


def parse_tape(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Parse a Sake JSONL tape, tolerating a torn final line."""
    meta: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    partial = False
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return meta, entries, True
    nonempty = [line for line in lines if line.strip()]
    for index, line in enumerate(nonempty):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            partial = True
            if index == len(nonempty) - 1:
                break
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("kind") == "SESSION_META" and isinstance(obj.get("meta"), dict):
            meta = obj["meta"]
            continue
        entry = obj.get("entry") if isinstance(obj.get("entry"), dict) else obj
        if isinstance(entry, dict) and "kind" in entry and "payload" in entry:
            entries.append(entry)
    return meta, entries, partial


def int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def float_or_none(value: Any) -> float | None:
    return (
        float(value)
        if isinstance(value, int | float) and not isinstance(value, bool)
        else None
    )


def empty_usage() -> dict[str, Any]:
    return {
        "calls": 0,
        "input": 0,
        "cache_read": 0,
        "cache_write": 0,
        "output": 0,
        "cost_usd": 0.0,
    }


def events_of(entries: list[dict[str, Any]], event_type: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for entry in entries:
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        if entry.get("kind") == "event" and payload.get("type") == event_type:
            data = payload.get("data")
            if isinstance(data, dict):
                found.append(data)
    return found


def _new_call(has_assistant: bool) -> dict[str, Any]:
    return {
        "has_assistant": has_assistant,
        "usage_payload": None,
        "usage": None,
        "trace": None,
    }


def reconcile_calls(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair assistant, usage and successful trace rows into per-call records.

    A usage row is written right after its assistant row, while a trace may
    precede its assistant (streaming) or follow the usage row, so usages bind
    to the most recent assistant lacking one and traces bind in call order
    to the earliest call lacking one, with early traces queued for the next
    assistant.
    """
    calls: list[dict[str, Any]] = []
    pending_traces: list[dict[str, Any]] = []

    def last_lacking(
        key: str, *, assistant_only: bool = False
    ) -> dict[str, Any] | None:
        for call in reversed(calls):
            if call[key] is None and (call["has_assistant"] or not assistant_only):
                return call
        return None

    def first_lacking(key: str) -> dict[str, Any] | None:
        for call in calls:
            if call[key] is None:
                return call
        return None

    for entry in entries:
        kind = str(entry.get("kind") or "")
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        if kind == "assistant":
            call = _new_call(True)
            calls.append(call)
            if pending_traces:
                call["trace"] = pending_traces.pop(0)
        elif kind == "usage" and isinstance(payload.get("usage"), dict):
            target = last_lacking("usage", assistant_only=True)
            if target is None:
                target = _new_call(False)
                calls.append(target)
            target["usage_payload"] = payload
            target["usage"] = payload["usage"]
        elif kind == "event" and payload.get("type") == "trace.llm_call":
            data = payload.get("data")
            if not isinstance(data, dict) or data.get("is_error"):
                continue
            target = first_lacking("trace")
            if target is None:
                pending_traces.append(data)
            else:
                target["trace"] = data
    for data in pending_traces:
        call = _new_call(False)
        call["trace"] = data
        calls.append(call)
    return calls


def call_identity(call: dict[str, Any], fallback: str | None = None) -> str | None:
    trace = call.get("trace") if isinstance(call.get("trace"), dict) else {}
    payload = (
        call.get("usage_payload") if isinstance(call.get("usage_payload"), dict) else {}
    )
    for value in (
        trace.get("served_model"),
        payload.get("served_model"),
        trace.get("model"),
        payload.get("model"),
        fallback,
    ):
        if isinstance(value, str) and value:
            return value
    return None


def call_token_counts(call: dict[str, Any]) -> dict[str, int | None]:
    """Token counts for one call, preferring its usage row over its trace."""
    usage = call.get("usage") if isinstance(call.get("usage"), dict) else {}
    trace = call.get("trace") if isinstance(call.get("trace"), dict) else {}
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}

    def pick(usage_value: Any, trace_value: Any) -> int | None:
        picked = int_or_none(usage_value)
        return picked if picked is not None else int_or_none(trace_value)

    return {
        "input": pick(usage.get("prompt_tokens"), trace.get("prompt_tokens")),
        "cache_read": pick(
            details.get("cached_tokens", usage.get("cached_tokens")),
            trace.get("cached_tokens"),
        ),
        "cache_write": pick(
            details.get("cache_write_tokens", usage.get("cache_write_tokens")),
            trace.get("cache_write_tokens"),
        ),
        "output": pick(usage.get("completion_tokens"), trace.get("completion_tokens")),
    }


def call_cost(call: dict[str, Any]) -> tuple[float | None, bool]:
    """Return (known cost, unknown flag); an unknown trace price never counts."""
    trace = call.get("trace") if isinstance(call.get("trace"), dict) else None
    if trace is not None and trace.get("cost_unknown"):
        return None, True
    if trace is not None:
        cost = float_or_none(trace.get("cost_usd"))
        return (cost, False) if cost is not None else (None, True)
    usage = call.get("usage") if isinstance(call.get("usage"), dict) else None
    if usage is not None:
        cost = float_or_none(usage.get("cost"))
        return (cost, False) if cost is not None else (None, True)
    return None, True


def _add_to_bucket(
    bucket: dict[str, Any],
    tokens: dict[str, int | None],
    cost: float | None,
    cost_unknown: bool,
) -> None:
    bucket["calls"] += 1
    bucket["input"] += tokens.get("input") or 0
    bucket["cache_read"] += tokens.get("cache_read") or 0
    bucket["cache_write"] += tokens.get("cache_write") or 0
    bucket["output"] += tokens.get("output") or 0
    if cost is not None and not cost_unknown:
        bucket["cost_usd"] += cost


def _trace_tokens(trace: dict[str, Any]) -> dict[str, int | None]:
    return {
        "input": int_or_none(trace.get("prompt_tokens")),
        "cache_read": int_or_none(trace.get("cached_tokens")),
        "cache_write": int_or_none(trace.get("cache_write_tokens")),
        "output": int_or_none(trace.get("completion_tokens")),
    }


def _trace_cost(trace: dict[str, Any]) -> tuple[float | None, bool]:
    if trace.get("cost_unknown"):
        return None, True
    cost = float_or_none(trace.get("cost_usd"))
    return (cost, False) if cost is not None else (None, True)


def _per_model_buckets(
    calls: list[dict[str, Any]], aux_traces: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], int]:
    buckets: dict[str, dict[str, Any]] = {}
    unattributed = 0

    def bucket_for(model: str | None) -> dict[str, Any] | None:
        nonlocal unattributed
        if model is None:
            unattributed += 1
            return None
        bucket = buckets.setdefault(model, {**empty_usage(), "cost_complete": True})
        return bucket

    for call in calls:
        bucket = bucket_for(call_identity(call))
        if bucket is None:
            continue
        cost, unknown = call_cost(call)
        _add_to_bucket(bucket, call_token_counts(call), cost, unknown)
        if unknown:
            bucket["cost_complete"] = False
    for trace in aux_traces:
        if trace.get("is_error"):
            continue
        model = trace.get("served_model") or trace.get("model")
        bucket = bucket_for(model if isinstance(model, str) and model else None)
        if bucket is None:
            continue
        cost, unknown = _trace_cost(trace)
        _add_to_bucket(bucket, _trace_tokens(trace), cost, unknown)
        if unknown:
            bucket["cost_complete"] = False
    return buckets, unattributed


def summary_totals(summary: dict[str, Any]) -> tuple[int, int, int, int, float | None]:
    """Sum a report's usage buckets; cost is None unless the report is complete."""
    usage = summary.get("usage") if isinstance(summary.get("usage"), dict) else {}
    prompt = completion = cached = cache_write = 0
    for bucket in usage.values():
        if not isinstance(bucket, dict):
            continue
        prompt += int_or_none(bucket.get("input")) or 0
        cached += int_or_none(bucket.get("cache_read")) or 0
        cache_write += int_or_none(bucket.get("cache_write")) or 0
        completion += int_or_none(bucket.get("output")) or 0
    cost = float_or_none(summary.get("cost_usd"))
    if not summary.get("cost_complete"):
        cost = None
    return prompt, completion, cached, cache_write, cost


def per_model_usage(
    entries: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    report_present: bool,
) -> dict[str, dict[str, Any]] | None:
    """Attribute usage per served model (requested model as fallback).

    Returns None when the tape split cannot be reconciled with the report
    totals and more than one model could be involved, so callers never guess
    a split from aggregates alone.
    """
    calls = reconcile_calls(entries)
    aux = [t for t in events_of(entries, "trace.aux_llm_call") if not t.get("is_error")]
    buckets, unattributed = _per_model_buckets(calls, aux)
    if not report_present:
        return buckets or None
    prompt, completion, cached, cache_write, _cost = summary_totals(summary)
    tape_totals = (
        sum(b["input"] for b in buckets.values()),
        sum(b["output"] for b in buckets.values()),
        sum(b["cache_read"] for b in buckets.values()),
        sum(b["cache_write"] for b in buckets.values()),
    )
    report_totals = (prompt, completion, cached, cache_write)
    if unattributed == 0 and tape_totals == report_totals:
        if summary.get("cost_complete"):
            total_cost = float_or_none(summary.get("cost_usd"))
            known = sum(
                float(b["cost_usd"]) for b in buckets.values() if b["cost_complete"]
            )
            complete = all(b["cost_complete"] for b in buckets.values())
            if (
                total_cost is not None
                and complete
                and math.isclose(known, total_cost, rel_tol=0.0, abs_tol=1e-9)
            ):
                return buckets
            if len(buckets) == 1 and total_cost is not None:
                only = next(iter(buckets.values()))
                only["cost_usd"] = total_cost
                only["cost_complete"] = True
                return buckets
        return buckets or None
    served = summary.get("served_models")
    served_ids = (
        [s for s in served if isinstance(s, str) and s]
        if isinstance(served, list)
        else []
    )
    model_ids = served_ids or list(buckets)
    usage = summary.get("usage") if isinstance(summary.get("usage"), dict) else {}
    has_aux_usage = any(
        name != "main"
        and isinstance(bucket, dict)
        and (
            any(
                (int_or_none(bucket.get(field)) or 0) != 0
                for field in ("calls", "input", "cache_read", "cache_write", "output")
            )
            or (float_or_none(bucket.get("cost_usd")) or 0.0) != 0.0
        )
        for name, bucket in usage.items()
    )
    tape_names_other_model = (
        any(model != model_ids[0] for model in buckets) if len(model_ids) == 1 else True
    )
    if len(model_ids) == 1 and not has_aux_usage and not tape_names_other_model:
        calls_total = sum(
            int_or_none(b.get("calls")) or 0
            for b in usage.values()
            if isinstance(b, dict)
        )
        complete = bool(summary.get("cost_complete"))
        bucket = {
            "calls": calls_total,
            "input": prompt,
            "cache_read": cached,
            "cache_write": cache_write,
            "output": completion,
            "cost_usd": (float_or_none(summary.get("cost_usd")) or 0.0)
            if complete
            else 0.0,
            "cost_complete": complete,
        }
        return {model_ids[0]: bucket}
    return None


def rebuild_summary_from_tape(tape_path: str | Path) -> dict[str, Any]:
    """Rebuild a report-shaped summary from tape alone (SIGKILL fallback).

    A missing report always yields incomplete cost with a null total, even
    when every surviving call is priced, because unseen calls may exist.
    """
    meta, entries, partial = parse_tape(tape_path)
    usage_by_source: dict[str, Any] = {name: empty_usage() for name in _SOURCES}
    calls = reconcile_calls(entries)
    served: set[str] = set()
    for call in calls:
        cost, unknown = call_cost(call)
        _add_to_bucket(usage_by_source["main"], call_token_counts(call), cost, unknown)
        identity = call_identity(call)
        if identity:
            served.add(identity)
    aux = events_of(entries, "trace.aux_llm_call")
    for trace in aux:
        if trace.get("is_error"):
            continue
        source = str(trace.get("source") or "subagent")
        bucket = usage_by_source.setdefault(source, empty_usage())
        cost, unknown = _trace_cost(trace)
        _add_to_bucket(bucket, _trace_tokens(trace), cost, unknown)
        model = trace.get("served_model") or trace.get("model")
        if isinstance(model, str) and model:
            served.add(model)
    outcomes = events_of(entries, "trace.turn_outcome")
    exit_reason: str | None = None
    if outcomes:
        last = outcomes[-1]
        exit_reason = last.get("stop_reason") or last.get("outcome")
    if exit_reason is None:
        exit_reason = "partial" if partial else "unknown"
    assistant_count = sum(1 for e in entries if e.get("kind") == "assistant")
    model = meta.get("model") if isinstance(meta.get("model"), str) else None
    if model is None:
        for call in calls:
            trace = call.get("trace") if isinstance(call.get("trace"), dict) else {}
            payload = (
                call.get("usage_payload")
                if isinstance(call.get("usage_payload"), dict)
                else {}
            )
            candidate = trace.get("model") or payload.get("model")
            if isinstance(candidate, str) and candidate:
                model = candidate
                break
    buckets, _unattributed = _per_model_buckets(
        calls, [t for t in aux if not t.get("is_error")]
    )
    return {
        "schema_version": 1,
        "sake_version": None,
        "model": model,
        "served_models": sorted(served),
        "reasoning": None,
        "exit_reason": exit_reason,
        "error": None,
        "wall_seconds": None,
        "steps": {"main": assistant_count, "subagent": 0},
        "modes": {},
        "usage": usage_by_source,
        "usage_by_model": buckets,
        "cost_usd": None,
        "cost_complete": False,
        "session_tape": str(tape_path),
        "partial_tape": partial,
    }
