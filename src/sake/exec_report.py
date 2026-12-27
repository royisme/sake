"""Headless ``sake exec`` report schema v1, rebuilt from a session tape."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from sake import __version__
from sake.redact import REDACTED, redact_text

REPORT_SCHEMA_VERSION = 1
_BUCKETS = ("main", "subagent", "side_query", "compaction")
_AUX_SOURCES = frozenset({"subagent", "side_query", "compaction"})


def _load_tape(
    tape_path: Path | str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if tape_path is None:
        return {}, []
    path = Path(tape_path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}, []
    meta: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("kind") == "SESSION_META" and isinstance(obj.get("meta"), dict):
            meta = dict(obj["meta"])
        elif obj.get("kind") == "TAPE_ENTRY" and isinstance(obj.get("entry"), dict):
            entry = obj["entry"]
            entries.append(entry)
            if entry.get("kind") == "meta_update":
                changes = (entry.get("payload") or {}).get("changes")
                if isinstance(changes, dict):
                    meta.update({k: v for k, v in changes.items() if k != "id"})
    return meta, entries


def _empty_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "input": 0,
        "cache_read": 0,
        "cache_write": 0,
        "output": 0,
        "cost_usd": 0.0,
    }


def _normalize_modes(value: object) -> dict[str, Any]:
    raw = value if isinstance(value, Mapping) else {}
    codemode = raw.get("codemode", "off")
    context_mode = raw.get("context_mode", "off")
    return {
        "codemode": codemode if isinstance(codemode, str) else "off",
        "codemode_sandboxed": bool(raw.get("codemode_sandboxed", False)),
        "context_mode": context_mode if isinstance(context_mode, str) else "off",
    }


def _int(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


def _usage_tokens(usage: Mapping[str, Any]) -> dict[str, int]:
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details, Mapping) else {}

    def first(*values: Any) -> Any:
        return next((value for value in values if value is not None), None)

    return {
        "input": first(usage.get("prompt_tokens"), usage.get("input_tokens")),
        "output": first(usage.get("completion_tokens"), usage.get("output_tokens")),
        "cache_read": first(
            details.get("cached_tokens"),
            usage.get("cached_tokens"),
            usage.get("cache_read_input_tokens"),
        ),
        "cache_write": first(
            details.get("cache_write_tokens"),
            usage.get("cache_write_tokens"),
            usage.get("cache_creation_input_tokens"),
        ),
    }


def _add_trace(
    bucket: dict[str, Any],
    data: Mapping[str, Any],
    *,
    prompt_key: str,
    completion_key: str,
    cached_key: str,
    write_key: str,
) -> bool:
    bucket["calls"] += 1
    bucket["input"] += _int(data.get(prompt_key))
    bucket["output"] += _int(data.get(completion_key))
    bucket["cache_read"] += _int(data.get(cached_key))
    bucket["cache_write"] += _int(data.get(write_key))
    cost = data.get("cost_usd")
    if (
        data.get("cost_unknown") is True
        or isinstance(cost, bool)
        or not isinstance(cost, (int, float))
    ):
        return False
    bucket["cost_usd"] += float(cost)
    return True


def _infer_exit_reason(
    last_finish: Mapping[str, Any] | None,
    last_error: Mapping[str, Any] | None,
) -> str:
    source = last_finish or last_error
    if source is not None:
        status = source.get("status")
        if status == "completed":
            return "completed"
        if status == "max_steps":
            return "max_steps"
        if status == "provider_error":
            return "provider_error"
        if status == "cancelled":
            return "cancelled"
        if status == "tool_error":
            return (
                "loop_gate"
                if source.get("stop_reason") == "loop_gate"
                else "tool_error"
            )
    return "internal_error"


def _wall_from_entries(entries: list[dict[str, Any]]) -> float:
    stamps: list[datetime] = []
    for entry in entries:
        raw = entry.get("created_at")
        if not isinstance(raw, str):
            continue
        try:
            stamps.append(datetime.fromisoformat(raw))
        except ValueError:
            continue
    if len(stamps) < 2:
        return 0.0
    try:
        return max(0.0, (max(stamps) - min(stamps)).total_seconds())
    except TypeError:
        return 0.0


def build_exec_report_from_tape(
    tape_path: Path | str | None,
    *,
    model: str | None = None,
    reasoning: str | None = None,
    exit_reason: str | None = None,
    error: str | None = None,
    wall_seconds: float | None = None,
    modes: Mapping[str, Any] | None = None,
    sake_version: str | None = None,
) -> dict[str, Any]:
    """Rebuild the schema-v1 exec report from a JSONL session tape alone."""
    meta, entries = _load_tape(tape_path)
    buckets = {name: _empty_bucket() for name in _BUCKETS}
    usages: list[Mapping[str, Any]] = []
    llm_traces: list[Mapping[str, Any]] = []
    aux_traces: list[Mapping[str, Any]] = []
    served: list[str] = []
    main_steps = subagent_steps = turn_outcome_steps = 0
    turn_starts = 0
    cancelled_without_steps = False
    last_finish: Mapping[str, Any] | None = None
    last_error: Mapping[str, Any] | None = None
    saw_loop_start = saw_loop_finish = False
    start_data: dict[str, Any] = {}

    for entry in entries:
        kind = entry.get("kind")
        payload = entry.get("payload")
        if not isinstance(payload, Mapping):
            payload = {}
        if kind == "usage":
            usage = payload.get("usage")
            if isinstance(usage, Mapping):
                usages.append(usage)
            served_model = payload.get("served_model")
            if isinstance(served_model, str) and served_model:
                served.append(served_model)
            continue
        if kind != "event":
            continue
        etype = payload.get("type")
        data = payload.get("data")
        if not isinstance(data, Mapping):
            data = {}
        if etype == "exec.start":
            start_data = dict(data)
        elif etype == "loop.start":
            saw_loop_start = True
        elif etype == "loop.turn.start":
            main_steps += 1
            turn_starts += 1
        elif etype == "loop.finish":
            saw_loop_finish = True
            last_finish = data
        elif etype == "loop.error":
            last_error = data
        elif etype in ("subagent.finish", "subagent.cancelled"):
            if etype == "subagent.cancelled" and "steps" not in data:
                cancelled_without_steps = True
            subagent_steps += _int(data.get("steps"))
        elif etype == "trace.llm_call":
            llm_traces.append(data)
        elif etype == "trace.aux_llm_call":
            aux_traces.append(data)
        elif etype == "trace.turn_outcome":
            turn_outcome_steps += _int(data.get("steps"))

    cost_complete = True
    answered_main = 0
    for data in llm_traces:
        known = _add_trace(
            buckets["main"],
            data,
            prompt_key="prompt_tokens",
            completion_key="completion_tokens",
            cached_key="cached_tokens",
            write_key="cache_write_tokens",
        )
        cost_complete = cost_complete and known
        if not data.get("is_error"):
            answered_main += 1
        served_model = data.get("served_model")
        if (
            not data.get("is_error")
            and not data.get("error_code")
            and isinstance(served_model, str)
            and served_model
        ):
            served.append(served_model)

    aux_subagent_calls = 0
    for data in aux_traces:
        source = data.get("source")
        if source == "subagent":
            aux_subagent_calls += 1
        bucket_name = source if source in _AUX_SOURCES else "side_query"
        known = _add_trace(
            buckets[str(bucket_name)],
            data,
            prompt_key="prompt_tokens",
            completion_key="completion_tokens",
            cached_key="cached_tokens",
            write_key="cache_write_tokens",
        )
        cost_complete = cost_complete and known

    if cancelled_without_steps:
        subagent_steps = max(subagent_steps, aux_subagent_calls)

    if not llm_traces and usages:
        bucket = buckets["main"]
        for usage in usages:
            bucket["calls"] += 1
            tokens = _usage_tokens(usage)
            for field in ("input", "output", "cache_read", "cache_write"):
                bucket[field] += _int(tokens[field])
            cost = usage.get("cost")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                bucket["cost_usd"] += float(cost)
            else:
                cost_complete = False
    elif llm_traces and len(usages) > answered_main:
        cost_complete = False

    if turn_starts > len(llm_traces) or (saw_loop_start and not saw_loop_finish):
        cost_complete = False

    if main_steps == 0:
        main_steps = turn_outcome_steps

    inferred_reason = _infer_exit_reason(last_finish, last_error)
    if exit_reason is not None:
        final_reason = exit_reason
        final_error = error
    else:
        final_reason = inferred_reason
        final_error = error
        if final_error is None and last_error is not None:
            message = last_error.get("message")
            final_error = message if isinstance(message, str) else None

    resolved_model = model if model is not None else start_data.get("model")
    if not isinstance(resolved_model, str) or not resolved_model:
        meta_model = meta.get("model")
        if isinstance(meta_model, str) and meta_model:
            resolved_model = meta_model
        elif llm_traces:
            trace_model = llm_traces[-1].get("model")
            resolved_model = trace_model if isinstance(trace_model, str) else None
        else:
            resolved_model = None

    resolved_reasoning = (
        reasoning if reasoning is not None else start_data.get("reasoning")
    )
    if not isinstance(resolved_reasoning, str):
        resolved_reasoning = None

    if modes is not None:
        resolved_modes = _normalize_modes(modes)
    elif isinstance(start_data.get("modes"), Mapping):
        resolved_modes = _normalize_modes(start_data["modes"])
    else:
        resolved_modes = _normalize_modes(None)

    wall = wall_seconds if wall_seconds is not None else _wall_from_entries(entries)
    total_cost = (
        sum(bucket["cost_usd"] for bucket in buckets.values())
        if cost_complete
        else None
    )
    served_models = list(dict.fromkeys(served))
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "sake_version": sake_version or __version__,
        "model": resolved_model,
        "served_models": served_models,
        "reasoning": resolved_reasoning,
        "exit_reason": final_reason,
        "error": redact_text(final_error) if final_error is not None else None,
        "wall_seconds": round(float(wall), 3),
        "steps": {"main": main_steps, "subagent": subagent_steps},
        "modes": resolved_modes,
        "usage": buckets,
        "cost_usd": total_cost,
        "cost_complete": cost_complete,
        "session_tape": str(tape_path) if tape_path is not None else None,
    }


def redact_error_text(error: str | None, secrets: Any = ()) -> str | None:
    """Redact known secret patterns and exact configured secrets from an error."""
    if error is None:
        return None
    redacted = error
    for secret in secrets:
        if isinstance(secret, str) and secret:
            redacted = redacted.replace(secret, REDACTED)
    return redact_text(redacted)


def link_live_tape(source: Path, target: Path) -> None:
    target = Path(target)
    try:
        if target.resolve() == source.resolve():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.exists():
            target.unlink()
        target.symlink_to(os.path.relpath(source.resolve(), target.parent.resolve()))
    except OSError:
        pass


def copy_tape_file(source: Path, target: Path) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_symlink() and target.resolve() == source.resolve():
        return
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def last_assistant_text_from_tape(tape_path: Path | str | None) -> str:
    """Return the last non-empty assistant message content on the tape."""
    _, entries = _load_tape(tape_path)
    for entry in reversed(entries):
        if entry.get("kind") != "assistant":
            continue
        payload = entry.get("payload") or {}
        message = payload.get("message") if isinstance(payload, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, str) and content:
            return content
    return ""


def write_report_atomic(path: Path | str, report: Mapping[str, Any]) -> None:
    """Write ``report`` as JSON through a same-directory temp file and replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f"{target.name}.", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
