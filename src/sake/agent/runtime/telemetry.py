"""Redacted ``trace.*`` observability events written to the runtime tape."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from typing import Any, cast

from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.events import RuntimeEvent
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.agent.runtime.tool_events import ToolEvent
from sake.provider import model_registry
from sake.provider.pricing import cache_write_rate
from sake.provider.types import CompletionResponse, CompletionUsage, StreamEvent
from sake.redact import (
    REDACTED as REDACTED,
)
from sake.redact import (
    SECRET_KEYS as SECRET_KEYS,
)
from sake.redact import (
    redact_secrets as redact_secrets,
)

_TOOL_STATUS = {
    "ok": "ok",
    "error": "error",
    "denied": "denied",
    "timeout": "timeout",
    "invalid_arguments": "error",
    "unknown_tool": "error",
}
_OUTCOME = {
    "completed": "completed",
    "cancelled": "cancelled",
    "tool_error": "tool_error",
    "max_steps": "max_steps",
}
_OBSERVER_ATTR = "_sake_telemetry_observer"


def estimate_call_cost(
    model: str | None,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    explicit_cost: float | None = None,
    cache_write_tokens: int = 0,
) -> float:
    """Return the USD cost of one completion, or ``0.0`` when unpriced."""
    if explicit_cost is not None:
        return float(explicit_cost)
    info = model_registry.lookup(model)
    if info.input_cost_per_token is None and info.output_cost_per_token is None:
        return 0.0
    cached = min(max(cached_tokens, 0), max(prompt_tokens, 0))
    write = min(max(cache_write_tokens, 0), max(0, prompt_tokens - cached))
    uncached = max(0, prompt_tokens - cached - write)
    in_price = info.input_cost_per_token or 0.0
    cache_price = (
        info.cache_read_input_token_cost
        if info.cache_read_input_token_cost is not None
        else in_price
    )
    out_price = info.output_cost_per_token or 0.0
    return float(
        uncached * in_price
        + write * cache_write_rate(info, in_price)
        + cached * cache_price
        + max(0, completion_tokens) * out_price
    )


def is_cost_unknown(model: str | None, usage: CompletionUsage | None) -> bool:
    """Whether a call cannot be priced in full; a reported zero is a real count."""
    if usage is None:
        return True
    if usage.cost is not None:
        return False
    if usage.prompt_tokens is None or usage.completion_tokens is None:
        return True
    info = model_registry.lookup(model)
    return info.input_cost_per_token is None and info.output_cost_per_token is None


class TelemetryObserver:
    """Observe one runtime session and persist redacted ``trace.*`` events."""

    def __init__(
        self,
        session: RuntimeSession,
        *,
        model_getter: Callable[[], str | None] | None = None,
        provider_getter: Callable[[], str | None] | None = None,
        compactor_getter: Callable[[], str] | None = None,
    ) -> None:
        self.session = session
        self._model_getter = model_getter
        self._provider_getter = provider_getter
        self._compactor_getter = compactor_getter
        self._unsubs: list[Callable[[], None]] = []
        self._orig_resp: Callable[..., Any] | None = None
        self._orig_append: Callable[..., TapeEntry] | None = None
        self._step = 0
        self._retry = 0
        self._attempt_at: float | None = None
        self._llm_done = False
        self._last_model: str | None = None
        self._prefix_fb = False
        self._overflow = False
        self._tools: dict[str, tuple[str | None, float]] = {}
        self._reset_turn()

    def _reset_turn(self) -> None:
        self._t_prompt = 0
        self._t_cached = 0
        self._t_write = 0
        self._t_comp = 0
        self._t_cost = 0.0
        self._t_start: float | None = None
        self._t_gate = False
        self._t_limit = False
        self._t_judge = False
        self._t_verif = False

    def attach(self) -> TelemetryObserver:
        """Subscribe to bus events and wrap assistant/tape appends idempotently."""
        bus = self.session.bus
        self._unsubs = [
            bus.subscribe(self._on_tool, event_type=ToolEvent),
            bus.subscribe(self._on_stream, event_type=StreamEvent),
            bus.subscribe(self._on_runtime_event, event_type=RuntimeEvent),
        ]
        self._orig_resp = self.session.append_assistant_response
        self._orig_append = self.session.tape.append
        orig_resp, orig_append = self._orig_resp, self._orig_append

        async def _resp(
            response: CompletionResponse, *, model: str | None = None
        ) -> None:
            await orig_resp(response, model=model)
            self._record_llm_success(response, model)

        def _append(
            kind: TapeEntryKind | str,
            payload: dict[str, Any],
            *,
            parent_id: int | None = None,
        ) -> TapeEntry:
            # Skip trace.* entries so emitting telemetry never recurses.
            if _is_trace(kind, payload):
                return orig_append(kind, payload, parent_id=parent_id)
            entry = orig_append(kind, payload, parent_id=parent_id)
            self._on_entry(entry)
            return entry

        self.session.append_assistant_response = cast(Any, _resp)
        self.session.tape.append = cast(Any, _append)
        setattr(self.session.tape, _OBSERVER_ATTR, self)
        return self

    def detach(self) -> None:
        """Restore original bus subscriptions and tape/session methods."""
        for unsub in self._unsubs:
            unsub()
        self._unsubs = []
        if self._orig_resp is not None:
            self.session.append_assistant_response = cast(Any, self._orig_resp)
        if self._orig_append is not None:
            self.session.tape.append = cast(Any, self._orig_append)
        tape = self.session.tape
        if getattr(tape, _OBSERVER_ATTR, None) is self:
            delattr(tape, _OBSERVER_ATTR)

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        clean = cast(dict[str, Any], redact_secrets(data))
        self.session.tape.append_event(event_type, clean)

    def _model(self) -> str | None:
        return self._model_getter() if self._model_getter else self._last_model

    def _provider(self) -> str | None:
        return self._provider_getter() if self._provider_getter else None

    def _emit_llm(self, **fields: Any) -> None:
        base: dict[str, Any] = {
            "step": max(1, self._step),
            "model": self._model(),
            "provider": self._provider(),
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "cost_unknown": True,
            "served_model": None,
            "latency_ms": _elapsed(self._attempt_at),
            "finish_reason": None,
            "is_error": False,
            "error_code": None,
            "retry_attempt": self._retry,
            "retries_exhausted": False,
        }
        base.update(fields)
        self._emit("trace.llm_call", base)

    def _record_llm_success(
        self, response: CompletionResponse, model: str | None
    ) -> None:
        if self._llm_done:
            return
        self._llm_done = True
        if model is not None:
            self._last_model = model
        usage = response.usage
        prompt = _int(getattr(usage, "prompt_tokens", None)) if usage else 0
        comp = _int(getattr(usage, "completion_tokens", None)) if usage else 0
        details = getattr(usage, "prompt_tokens_details", None)
        cached = _int(getattr(details, "cached_tokens", None))
        cache_write = _int(getattr(details, "cache_write_tokens", None))
        explicit_cost = getattr(usage, "cost", None) if usage else None
        cost = estimate_call_cost(
            self._model(),
            prompt,
            cached,
            comp,
            explicit_cost,
            cache_write,
        )
        self._t_start = self._t_start or self._attempt_at or time.monotonic()
        self._t_prompt += prompt
        self._t_cached += cached
        self._t_write += cache_write
        self._t_comp += comp
        self._t_cost += cost
        choice = response.choices[0] if response.choices else None
        self._emit_llm(
            prompt_tokens=prompt,
            cached_tokens=cached,
            cache_write_tokens=cache_write,
            completion_tokens=comp,
            cost_usd=cost,
            cost_unknown=is_cost_unknown(self._model(), usage),
            served_model=response.served_model or None,
            finish_reason=choice.finish_reason if choice else None,
        )

    def _on_stream(self, event: StreamEvent) -> None:
        if event.type == "done" and event.response is not None:
            self._record_llm_success(event.response, None)

    def _on_tool(self, event: ToolEvent) -> None:
        if event.phase == "start":
            raw = json.dumps(event.arguments or {}, sort_keys=True, default=str)
            self._tools[event.tool_call_id] = (
                hashlib.sha256(raw.encode()).hexdigest()[:16],
                time.monotonic(),
            )
        elif event.phase == "finish" and event.result is not None:
            args_hash, started = self._tools.pop(
                event.tool_call_id, (None, time.monotonic())
            )
            self._emit(
                "trace.tool_call",
                _tool_trace(max(1, self._step), event, args_hash, started),
            )

    async def _on_runtime_event(self, event: RuntimeEvent) -> None:
        data, kind = event.data, event.type
        if kind == "loop.start":
            self._overflow = False
            self._reset_turn()
        elif kind == "loop.turn.start":
            self._step = _int(data.get("turn"), self._step + 1)
            self._attempt_at = time.monotonic()
            self._llm_done = False
            self._retry = 0
        elif kind == "runtime.context.build" and self._attempt_at is None:
            self._attempt_at = time.monotonic()
        elif kind == "loop.provider_retry":
            self._retry = _int(data.get("attempt"), self._retry + 1)
            self._emit_llm(is_error=True, error_code=_str(data.get("error_type")))
            self._attempt_at = time.monotonic()
        elif kind == "loop.provider_interrupted" and not self._llm_done:
            self._llm_done = True
            self._emit_llm(is_error=True, error_code="CancelledError")
        elif (
            kind == "loop.error"
            and not self._llm_done
            and data.get("status") == "provider_error"
        ):
            self._emit_llm(
                is_error=True,
                error_code=_str(data.get("error_type")),
                retries_exhausted=True,
            )
            self._attempt_at = time.monotonic()
        elif kind == "loop.gate.tripped":
            self._t_gate = True
        elif kind == "goal.verdict":
            self._t_limit = self._t_limit or bool(data.get("capped"))
            self._t_judge = self._t_judge or (data.get("ok") is False)
        elif kind == "loop.finish":
            stop_reason = _str(data.get("stop_reason"))
            self._emit(
                "trace.turn_outcome",
                {
                    "outcome": _OUTCOME.get(str(data.get("status") or ""), "error"),
                    "stop_reason": stop_reason,
                    "steps": self._step,
                    "prompt_tokens": self._t_prompt,
                    "cached_tokens": self._t_cached,
                    "cache_write_tokens": self._t_write,
                    "completion_tokens": self._t_comp,
                    "total_cost_usd": self._t_cost,
                    "latency_ms": _elapsed(self._t_start),
                    "loop_gate": self._t_gate,
                    "goal_round_limit": self._t_limit,
                    "judge_rejected": self._t_judge,
                    "verification_failed": self._t_verif
                    or "verif" in (stop_reason or "").lower(),
                },
            )
            self._reset_turn()
            self._step = 0

    def _on_entry(self, entry: TapeEntry) -> None:
        kind, payload = entry.kind_value, entry.payload
        if kind == TapeEntryKind.COMPACTION.value:
            comp = (
                self._compactor_getter()
                if self._compactor_getter
                else str(self.session.config.compact_policy.compactor)
            )
            self._emit(
                "trace.compaction",
                {
                    "entry_id": entry.id,
                    "compacted": _int(payload.get("compacted")),
                    "kept_from": _int(payload.get("keep_from_id")),
                    "compactor": comp,
                    "prefix_reused": not self._prefix_fb,
                    "overflow_triggered": self._overflow,
                },
            )
            self._prefix_fb = False
        elif kind == TapeEntryKind.PRUNE.value:
            self._emit(
                "trace.prune",
                {
                    "entry_id": entry.id,
                    "before_id": _int(payload.get("before_id")),
                    "affected_count": len(payload.get("source_entry_ids") or []),
                },
            )
        elif kind == TapeEntryKind.EVENT.value:
            etype = payload.get("type")
            self._overflow = (
                True
                if etype == "context.overflow"
                else (
                    False if etype == "context.overflow.exhausted" else self._overflow
                )
            )
            if etype == "compaction.prefix_fallback":
                self._prefix_fb = True
            elif etype == "task.stop_gate_capped":
                self._t_limit = True


def _is_trace(kind: TapeEntryKind | str, payload: Mapping[str, Any]) -> bool:
    k = kind.value if isinstance(kind, TapeEntryKind) else str(kind)
    return k == TapeEntryKind.EVENT.value and str(payload.get("type", "")).startswith(
        "trace."
    )


def _tool_trace(
    step: int, event: ToolEvent, args_hash: str | None, started: float
) -> dict[str, Any]:
    res = event.result
    assert res is not None
    content = res.content or ""
    status = (
        "interrupted"
        if res.status == "error" and '"cancelled"' in content
        else _TOOL_STATUS.get(res.status, "error")
    )
    text = f"{content} {res.metadata.get('reason', '')}".lower()
    sandbox_denied = bool(res.metadata.get("sandbox_denied")) or (
        status == "denied"
        and any(k in text for k in ("sandbox_denied", "sandbox-exec", "sandbox denied"))
    )
    approval_blocked = bool(res.metadata.get("approval_blocked")) or (
        status == "denied" and ("approval" in text or "user denied" in text)
    )
    err_code = (
        "sandbox_denied"
        if sandbox_denied
        else (
            "approval_blocked"
            if approval_blocked
            else (
                "cancelled"
                if status == "interrupted"
                else (
                    status
                    if status in ("timeout", "denied")
                    else (
                        str(res.metadata.get("error") or res.status)
                        if status == "error"
                        else None
                    )
                )
            )
        )
    )
    dur = res.metadata.get("duration_ms")
    return {
        "step": step,
        "call_id": event.tool_call_id,
        "tool_name": event.tool_name,
        "status": status,
        "is_error": status != "ok",
        "error_code": err_code,
        "latency_ms": float(dur)
        if isinstance(dur, (int, float))
        else _elapsed(started),
        "spilled": bool(res.metadata.get("truncated"))
        or res.metadata.get("artifact_path") is not None,
        "sandbox_denied": sandbox_denied,
        "approval_blocked": approval_blocked,
        "loop_gate": False,
        "args_hash": args_hash,
    }


def _int(value: Any, default: int = 0) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _elapsed(started: float | None) -> float:
    return (
        round((time.monotonic() - started) * 1000.0, 3) if started is not None else 0.0
    )


def attach_telemetry(
    session: RuntimeSession,
    *,
    model_getter: Callable[[], str | None] | None = None,
    provider_getter: Callable[[], str | None] | None = None,
    compactor_getter: Callable[[], str] | None = None,
) -> TelemetryObserver:
    """Attach (idempotently) a telemetry observer to ``session``."""
    tape = session.tape
    existing = getattr(tape, _OBSERVER_ATTR, None)
    if existing is not None:
        if existing.session is session:
            return existing
        existing.detach()
    return TelemetryObserver(
        session,
        model_getter=model_getter,
        provider_getter=provider_getter,
        compactor_getter=compactor_getter,
    ).attach()
