"""Per-mode totals and the Markdown table of a Code Mode comparison."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from sake.eval.models import CaseTrialResult, UsageTotals
from sake.eval.stats import sum_usage

CodeModeName = Literal["off", "on", "only"]
ContextModeName = Literal["off", "on"]


def mode_case_id(scenario: str, codemode: str, context_mode: str) -> str:
    """Name the case that runs ``scenario`` in one mode pair."""
    return f"{scenario}-{codemode}-{context_mode}"


class ModeComparison(UsageTotals):
    """Totals of one scenario in one mode pair."""

    scenario: str
    codemode: CodeModeName
    context_mode: ContextModeName
    trials: int
    pass_rate: float
    model_calls: int
    wall_ms: float
    mcp_peak_calls: int | None = None


def compare_modes(trials: Sequence[CaseTrialResult]) -> list[ModeComparison]:
    """Group trials by case and total each group, in first-seen order."""
    grouped: dict[str, list[CaseTrialResult]] = defaultdict(list)
    for trial in trials:
        grouped[trial.case_id].append(trial)
    rows: list[ModeComparison] = []
    for case_id, group in grouped.items():
        codemode = group[0].codemode or "off"
        context_mode = group[0].context_mode or "off"
        usage = sum_usage(group)
        rows.append(
            ModeComparison(
                scenario=case_id.removesuffix(mode_case_id("", codemode, context_mode)),
                codemode=codemode,
                context_mode=context_mode,
                trials=len(group),
                pass_rate=sum(t.passed for t in group) / len(group),
                model_calls=usage.coverage.get("llm_calls", 0),
                wall_ms=sum(t.latency_ms for t in group),
                **usage.model_dump(),
            )
        )
    return rows


def _cell(row: ModeComparison, name: str) -> str:
    value = getattr(row, name)
    if value is None:
        return "n/a"
    reports = "worker_runs" if name.startswith("nested") else "llm_calls"
    partial = row.coverage.get(name, 0) < row.coverage.get(reports, 0)
    return f"{value}+" if partial else str(value)


def format_comparison(rows: Sequence[ModeComparison]) -> str:
    """Render rows as a Markdown table; ``n/a`` is unknown, ``+`` a partial sum."""
    header = (
        "scenario | code mode | context mode | pass | model calls | calls (err) "
        "| nested (err) | input | output | cache read | cache write "
        "| result bytes | mcp peak | wall ms"
    )
    lines = [f"| {header} |", "|" + " --- |" * len(header.split("|"))]
    for row in rows:
        cells = [
            row.scenario,
            row.codemode,
            row.context_mode,
            f"{row.pass_rate:.0%}",
            str(row.model_calls),
            f"{row.tool_calls} ({row.tool_errors})",
            f"{_cell(row, 'nested_tool_calls')} ({_cell(row, 'nested_tool_errors')})",
            _cell(row, "input_tokens"),
            _cell(row, "output_tokens"),
            _cell(row, "cached_read_tokens"),
            _cell(row, "cache_write_tokens"),
            "n/a" if row.tool_result_bytes is None else str(row.tool_result_bytes),
            "n/a" if row.mcp_peak_calls is None else str(row.mcp_peak_calls),
            f"{row.wall_ms:.0f}",
        ]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)
