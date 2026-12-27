"""Convert a Sake session tape plus exec report to an ATIF-v1.8 trajectory."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    from integrations.harbor.usage import (
        call_cost,
        call_identity,
        call_token_counts,
        int_or_none,
        parse_tape,
        per_model_usage,
        rebuild_summary_from_tape,
        reconcile_calls,
        summary_totals,
    )
except ImportError:  # direct module load (no package context)
    from usage import (  # type: ignore[no-redef]
        call_cost,
        call_identity,
        call_token_counts,
        int_or_none,
        parse_tape,
        per_model_usage,
        rebuild_summary_from_tape,
        reconcile_calls,
        summary_totals,
    )

__all__ = [
    "REDACTED",
    "parse_tape",
    "per_model_usage",
    "rebuild_summary_from_tape",
    "redact_text",
    "redact_value",
    "tape_to_trajectory",
    "to_sake_model_spec",
    "write_trajectory",
]

REDACTED = "[REDACTED]"
_PATTERNS = (
    re.compile(r"Bearer\s+\S+", re.IGNORECASE),
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"AIza[A-Za-z0-9_\-]{8,}"),
)
_FORMAT_PROVIDER = {
    "openai_chat_completions": ("openai",),
    "openai_responses": ("openai", "openai-responses"),
    "anthropic_messages": ("anthropic",),
    "google_generate_content": ("google", "gemini"),
}
_REASONING_TEXT_FIELDS = ("reasoning_content", "reasoning", "reasoning_text")


def to_sake_model_spec(model_name: str, *, api_format: str | None = None) -> str:
    """Map a Harbor ``provider/model`` name to a Sake ``provider@model`` spec."""
    provider, sep, model_id = model_name.partition("/")
    provider = provider.strip().lower()
    model_id = model_id.strip()
    if not sep or not model_id:
        raise ValueError(
            f"model name must be in provider/model format, got {model_name!r}"
        )
    fmt = (api_format or "").strip().lower() or None
    if fmt is not None:
        allowed = _FORMAT_PROVIDER.get(fmt)
        if allowed is None or provider not in allowed:
            raise ValueError(
                f"incompatible model_api_format {fmt!r} for provider {provider!r}: "
                f"supported formats are {sorted(_FORMAT_PROVIDER)}"
            )
    if provider == "gemini":
        provider = "google"
    if provider == "openai":
        if fmt == "openai_responses":
            provider = "openai-responses"
    elif provider == "openai-responses":
        if fmt == "openai_chat_completions":
            raise ValueError(
                "incompatible model_api_format 'openai_chat_completions' for "
                "provider 'openai-responses'"
            )
    elif provider != "anthropic" and provider != "google":
        raise ValueError(
            f"unsupported provider {provider!r} for sake: "
            "supported providers are openai, openai-responses, anthropic, google"
        )
    return f"{provider}@{model_id}"


def redact_text(text: str, secrets: Any = ()) -> str:
    """Replace every nonempty supplied secret value and common key patterns."""
    result = text
    supplied = sorted(
        (s for s in secrets if isinstance(s, str) and s), key=len, reverse=True
    )
    for secret in supplied:
        result = result.replace(secret, REDACTED)
    for pattern in _PATTERNS:
        result = pattern.sub(
            lambda m: (
                "Bearer " + REDACTED
                if m.group(0).lower().startswith("bearer")
                else REDACTED
            ),
            result,
        )
    return result


def redact_value(value: Any, secrets: Any = ()) -> Any:
    """Redact strings in nested tool-argument data, including mapping keys."""
    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, dict):
        return {
            redact_text(key, secrets) if isinstance(key, str) else key: redact_value(
                item, secrets
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item, secrets) for item in value]
    return value


def _dict_or_empty(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return "" if content is None else str(content)


def _tool_call_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {}


def _assistant_parts(
    message: dict[str, Any], secrets: Any
) -> tuple[str, str | None, list[dict[str, Any]]]:
    text = redact_text(_text_content(message.get("content")), secrets)
    reasoning: str | None = None
    for field in _REASONING_TEXT_FIELDS:
        candidate = message.get(field)
        if isinstance(candidate, str) and candidate:
            reasoning = candidate
            break
    if reasoning is None:
        blocks = message.get("reasoning_blocks")
        if isinstance(blocks, list):
            joined = "\n".join(
                str(b.get("thinking"))
                for b in blocks
                if isinstance(b, dict) and isinstance(b.get("thinking"), str)
            )
            reasoning = joined or None
    if reasoning is not None:
        reasoning = redact_text(reasoning, secrets)
    tool_calls: list[dict[str, Any]] = []
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue
            function = _dict_or_empty(call.get("function"))
            call_id = call.get("id") or call.get("tool_call_id")
            name = function.get("name") or call.get("name")
            if not isinstance(call_id, str) or not isinstance(name, str):
                continue
            tool_calls.append(
                {
                    "tool_call_id": call_id,
                    "function_name": name,
                    "arguments": redact_value(
                        _tool_call_args(
                            function.get("arguments", call.get("arguments"))
                        ),
                        secrets,
                    ),
                }
            )
    return text, reasoning, tool_calls


def _reasoning_tokens_for(call: dict[str, Any] | None) -> int | None:
    if call is None:
        return None
    usage = _dict_or_empty(call.get("usage"))
    trace = _dict_or_empty(call.get("trace"))
    comp_details = _dict_or_empty(usage.get("completion_tokens_details"))
    out_details = _dict_or_empty(usage.get("output_tokens_details"))
    for candidate in (
        comp_details.get("reasoning_tokens"),
        out_details.get("reasoning_tokens"),
        usage.get("reasoning_tokens"),
        trace.get("reasoning_tokens"),
    ):
        value = int_or_none(candidate)
        if value is not None:
            return value
    return None


def _metrics_for(call: dict[str, Any] | None) -> dict[str, Any] | None:
    if call is None:
        return None
    tokens = call_token_counts(call)
    cost, unknown = call_cost(call)
    metrics: dict[str, Any] = {}
    if tokens["input"] is not None:
        metrics["prompt_tokens"] = tokens["input"]
    if tokens["output"] is not None:
        metrics["completion_tokens"] = tokens["output"]
    if tokens["cache_read"] is not None:
        metrics["cached_tokens"] = tokens["cache_read"]
    if cost is not None and not unknown:
        metrics["cost_usd"] = cost
    reasoning_tokens = _reasoning_tokens_for(call)
    if reasoning_tokens is not None:
        metrics["extra"] = {"reasoning_tokens": reasoning_tokens}
    return metrics or None


def tape_to_trajectory(
    tape_path: str | Path | None,
    report: dict[str, Any] | None = None,
    *,
    model_name: str | None = None,
    sake_version: str | None = None,
    session_id: str | None = None,
    reasoning_effort: str | None = None,
    secrets: Any = (),
) -> dict[str, Any]:
    """Build a valid ATIF-v1.8 trajectory dict from a Sake tape and report."""
    if tape_path is not None and Path(tape_path).exists():
        meta, entries, partial = parse_tape(tape_path)
        summary = report if report is not None else rebuild_summary_from_tape(tape_path)
    else:
        meta, entries, partial = {}, [], False
        summary = report if report is not None else {}
        partial = bool(summary.get("partial_tape"))
    if report is not None:
        partial = partial or bool(report.get("partial_tape"))

    calls = reconcile_calls(entries)
    assistant_calls = [c for c in calls if c["has_assistant"]]
    default_model = (
        model_name
        or (summary.get("model") if isinstance(summary.get("model"), str) else None)
        or (meta.get("model") if isinstance(meta.get("model"), str) else None)
    )
    steps: list[dict[str, Any]] = []
    call_steps: dict[str, dict[str, Any]] = {}
    assistant_index = 0
    cache_write_total = 0
    reasoning_total = 0
    has_reasoning_tokens = False

    def new_step(**fields: Any) -> dict[str, Any]:
        step = {"step_id": len(steps) + 1, **fields}
        steps.append(step)
        return step

    for entry in entries:
        kind = str(entry.get("kind") or "")
        payload = _dict_or_empty(entry.get("payload"))
        timestamp = (
            entry.get("created_at")
            if isinstance(entry.get("created_at"), str)
            else None
        )
        step_extra: dict[str, Any] = {
            "sake_kind": kind,
            "sake_entry_id": entry.get("id"),
        }
        if kind == "system":
            new_step(
                timestamp=timestamp,
                source="system",
                message=redact_text(_text_content(payload.get("content")), secrets),
                extra=step_extra,
            )
        elif kind == "user":
            new_step(
                timestamp=timestamp,
                source="user",
                message=redact_text(_text_content(payload.get("content")), secrets),
                extra=step_extra,
            )
        elif kind == "assistant":
            message = _dict_or_empty(payload.get("message"))
            text, reasoning, tool_calls = _assistant_parts(message, secrets)
            call = (
                assistant_calls[assistant_index]
                if assistant_index < len(assistant_calls)
                else None
            )
            tokens = call_token_counts(call) if call is not None else {}
            cache_write_total += tokens.get("cache_write") or 0
            step_reasoning = _reasoning_tokens_for(call)
            if step_reasoning is not None:
                has_reasoning_tokens = True
                reasoning_total += step_reasoning
            step_model = call_identity(call, default_model) if call else default_model
            fields: dict[str, Any] = {
                "timestamp": timestamp,
                "source": "agent",
                "message": text,
                "extra": step_extra,
            }
            if step_model:
                fields["model_name"] = step_model
            if reasoning_effort:
                fields["reasoning_effort"] = reasoning_effort
            if reasoning:
                fields["reasoning_content"] = reasoning
            if tool_calls:
                fields["tool_calls"] = tool_calls
                fields["observation"] = {"results": []}
            metrics = _metrics_for(call)
            if metrics:
                fields["metrics"] = metrics
                fields["llm_call_count"] = 1
            step = new_step(**fields)
            for tool_call in tool_calls:
                call_steps[tool_call["tool_call_id"]] = step
            assistant_index += 1
        elif kind == "tool_result":
            call_id = payload.get("tool_call_id")
            tool_name = payload.get("tool_name")
            result: dict[str, Any] = {
                "content": redact_text(_text_content(payload.get("content")), secrets),
                "extra": {
                    "tool_name": redact_text(tool_name, secrets)
                    if isinstance(tool_name, str)
                    else tool_name,
                    "status": payload.get("status"),
                    "is_error": payload.get("status") not in (None, "ok"),
                },
            }
            target = call_steps.get(call_id) if isinstance(call_id, str) else None
            if target is not None:
                result = {"source_call_id": call_id, **result}
                target.setdefault("observation", {"results": []})["results"].append(
                    result
                )
            else:
                new_step(
                    timestamp=timestamp,
                    source="agent",
                    message="",
                    observation={"results": [result]},
                    llm_call_count=0,
                    extra=step_extra,
                )
        elif kind == "compaction":
            fields2: dict[str, Any] = {
                "timestamp": timestamp,
                "source": "agent",
                "message": redact_text(_text_content(payload.get("content")), secrets),
                "extra": {**step_extra, "compacted": payload.get("compacted")},
            }
            if default_model:
                fields2["model_name"] = default_model
            new_step(**fields2)

    if not steps:
        steps.append({"step_id": 1, "source": "user", "message": ""})

    prompt_total, completion_total, cached_total, cache_write_report, cost_total = (
        summary_totals(summary)
    )
    usage_report = _dict_or_empty(summary.get("usage"))
    has_buckets = any(isinstance(b, dict) for b in usage_report.values())
    if not has_buckets:
        prompt_total = sum(
            int_or_none(s.get("metrics", {}).get("prompt_tokens")) or 0 for s in steps
        )
        completion_total = sum(
            int_or_none(s.get("metrics", {}).get("completion_tokens")) or 0
            for s in steps
        )
        cached_total = sum(
            int_or_none(s.get("metrics", {}).get("cached_tokens")) or 0 for s in steps
        )
    version = (
        sake_version
        or (
            summary.get("sake_version")
            if isinstance(summary.get("sake_version"), str)
            else None
        )
        or "unknown"
    )
    model_usage = summary.get("usage_by_model")
    if not isinstance(model_usage, dict):
        model_usage = per_model_usage(
            entries, summary, report_present=report is not None
        )
    final_extra: dict[str, Any] = {
        "partial_tape": partial,
        "cache_write_tokens": cache_write_report if has_buckets else cache_write_total,
        "usage_by_source": usage_report,
        "cost_complete": bool(summary.get("cost_complete")) if summary else False,
        "exit_reason": summary.get("exit_reason"),
        "sake_version": version,
        "modes": summary.get("modes") or {},
    }
    if has_reasoning_tokens:
        final_extra["reasoning_tokens"] = reasoning_total
    if summary.get("wall_seconds") is not None:
        final_extra["wall_seconds"] = summary["wall_seconds"]
    if summary.get("served_models") is not None:
        final_extra["served_models"] = summary["served_models"]
    if isinstance(model_usage, dict) and model_usage:
        overall_complete = bool(summary.get("cost_complete"))
        final_extra["usage_by_model"] = {
            model: {
                "calls": b.get("calls", 0),
                "input": b.get("input", 0),
                "cache_read": b.get("cache_read", 0),
                "cache_write": b.get("cache_write", 0),
                "output": b.get("output", 0),
                "cost_usd": b.get("cost_usd")
                if overall_complete and b.get("cost_complete")
                else None,
            }
            for model, b in model_usage.items()
            if isinstance(b, dict)
        }
    trajectory: dict[str, Any] = {
        "schema_version": "ATIF-v1.8",
        "session_id": session_id
        or (meta.get("id") if isinstance(meta.get("id"), str) else None),
        "agent": {
            "name": "sake",
            "version": version,
            **({"model_name": default_model} if default_model else {}),
        },
        "steps": steps,
        "final_metrics": {
            "total_prompt_tokens": prompt_total,
            "total_completion_tokens": completion_total,
            "total_cached_tokens": cached_total,
            "total_cost_usd": cost_total,
            "total_steps": len(steps),
            "extra": final_extra,
        },
    }
    return {k: v for k, v in trajectory.items() if v is not None}


def write_trajectory(path: str | Path, trajectory: dict[str, Any]) -> None:
    """Write a trajectory dict as JSON, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(trajectory, indent=2) + "\n", encoding="utf-8")
