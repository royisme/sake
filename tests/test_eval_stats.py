"""Tests for eval tape accounting: tokens, nested calls, and unknown values."""

from __future__ import annotations

from typing import Any

from sake.agent.runtime.tape import TapeEntry
from sake.eval import EvalReport, EvalSuite, build_eval_report
from sake.eval.models import CaseTrialResult, EvalCase, UsageTotals
from sake.eval.stats import collect_usage, sum_usage


def _tape(*items: tuple[str, dict[str, Any]]) -> list[TapeEntry]:
    return [
        TapeEntry(id=i, kind=kind, payload=payload)
        for i, (kind, payload) in enumerate(items)
    ]


def _usage(**usage: Any) -> tuple[str, dict[str, Any]]:
    return "usage", {"model": "fake", "usage": usage}


def _llm_trace(**data: Any) -> tuple[str, dict[str, Any]]:
    return "event", {"type": "trace.llm_call", "data": data}


def _dispatch(
    parent: str, status: str, side_effect: str, state: str
) -> tuple[str, dict[str, Any]]:
    return "event", {
        "type": "trace.ptc_dispatch",
        "data": {
            "parent_call_id": parent,
            "status": status,
            "side_effect": side_effect,
            "state": state,
        },
    }


def _result(
    call_id: str, name: str = "run_code", status: str = "ok", **metadata: Any
) -> tuple[str, dict[str, Any]]:
    return "tool_result", {
        "tool_call_id": call_id,
        "tool_name": name,
        "status": status,
        "content": "é",
        "metadata": metadata,
    }


def test_usage_wins_tokens_traces_win_cost_and_missing_cache_stays_unknown() -> None:
    totals, cost = collect_usage(
        _tape(
            _llm_trace(prompt_tokens=100, completion_tokens=5, cost_usd=0.5),
            _usage(
                prompt_tokens=100,
                completion_tokens=5,
                cost=0.5,
                prompt_tokens_details={"cached_tokens": 0},
            ),
            _usage(prompt_tokens=200, completion_tokens=7, cost=0.25),
        )
    )
    assert (totals.input_tokens, totals.output_tokens, cost) == (300, 12, 0.5)
    assert totals.cost_complete is False
    assert totals.cached_read_tokens == 0
    assert totals.cache_write_tokens is None
    assert totals.coverage["llm_calls"] == 2
    assert totals.coverage["cached_read_tokens"] == 1
    assert "cache_write_tokens" not in totals.coverage


def test_usage_reads_vendor_cache_field_names() -> None:
    totals, _ = collect_usage(
        _tape(
            _usage(cache_read_input_tokens=30, cache_creation_input_tokens=4),
            _usage(cached_tokens=10, prompt_tokens_details={"cache_write_tokens": 6}),
        )
    )
    assert (totals.cached_read_tokens, totals.cache_write_tokens) == (40, 10)


def test_trace_only_zero_counts_as_unknown() -> None:
    totals, cost = collect_usage(
        _tape(
            _llm_trace(prompt_tokens=80, cached_tokens=0, cost_usd=0.1),
            _llm_trace(is_error=True),
        )
    )
    assert totals.input_tokens == 80
    assert totals.output_tokens is None
    assert totals.cached_read_tokens is None
    assert totals.coverage["llm_calls"] == 1
    assert cost == 0.1


def test_nested_calls_are_counted_apart_from_top_level_calls() -> None:
    totals, _ = collect_usage(
        _tape(
            _dispatch("c1", "ok", "read", "completed"),
            _dispatch("c1", "ok", "write", "completed"),
            _dispatch("c1", "ok", "network", "completed"),
            _dispatch("c1", "error", "write", "unknown"),
            _dispatch("c1", "denied", "git", "denied"),
            _result(
                "c1",
                dispatch_count=5,
                full_bytes=900,
                codemode_channels={"stdout_bytes": 700},
            ),
            _result("c2", name="read", status="error"),
        )
    )
    assert (totals.tool_calls, totals.tool_errors) == (2, 1)
    assert (totals.nested_tool_calls, totals.nested_tool_errors) == (5, 2)
    assert (totals.nested_write_effects, totals.nested_unknown_effects) == (1, 1)
    assert (totals.worker_output_bytes, totals.worker_stdout_bytes) == (900, 700)
    assert totals.tool_result_bytes == 4


def test_receipt_fallback_leaves_unprovable_counts_unknown() -> None:
    effects = [
        {"side_effect": "write", "state": "completed"},
        {"side_effect": "network", "state": "unknown"},
    ]
    totals, _ = collect_usage(
        _tape(
            _result("c1", dispatch_count=3, codemode_effects=effects),
            _result("denied", status="denied"),
        )
    )
    assert totals.nested_tool_calls == 3
    assert totals.nested_tool_errors is None
    assert (totals.nested_write_effects, totals.nested_unknown_effects) == (1, 1)
    assert totals.coverage["worker_runs"] == 1
    assert totals.worker_output_bytes is None

    truncated, _ = collect_usage(
        _tape(
            _result(
                "c1",
                dispatch_count=60,
                codemode_effects=effects,
                codemode_effects_omitted=10,
            )
        )
    )
    assert truncated.nested_write_effects is None


def test_a_tape_without_worker_runs_has_known_zero_nested_calls() -> None:
    totals, _ = collect_usage(_tape(_result("c1", name="bash")))
    assert totals.nested_tool_calls == totals.nested_write_effects == 0
    assert totals.worker_output_bytes == 0
    assert collect_usage([])[0].nested_tool_calls is None


def test_sums_keep_unknown_apart_from_zero() -> None:
    total = sum_usage(
        [
            UsageTotals(input_tokens=5, coverage={"input_tokens": 1, "llm_calls": 1}),
            UsageTotals(coverage={"llm_calls": 2}),
        ]
    )
    assert total.input_tokens == 5
    assert total.output_tokens is None
    assert total.coverage == {"input_tokens": 1, "llm_calls": 3}


def test_report_totals_and_reports_saved_before_these_fields() -> None:
    case = EvalCase(id="c", group="golden", prompt="p")
    trials = [
        CaseTrialResult(
            case_id="c",
            trial_index=i,
            passed=True,
            tool_calls=2,
            tool_errors=1,
            nested_tool_calls=7,
        )
        for i in range(2)
    ]
    report = build_eval_report(
        run_id="r", suite=EvalSuite(name="s", cases=[case]), trials=trials
    )
    assert (report.tool_calls, report.nested_tool_calls) == (4, 14)
    assert report.case_summaries[0].nested_tool_calls == 14
    assert report.tool_error_rate == 0.5

    old = report.model_dump(exclude=set(UsageTotals.model_fields))
    assert EvalReport.model_validate(old).nested_tool_calls is None
