"""Tests for FileEvalReportStore and the expanded worktree benchmark suite."""

from __future__ import annotations

import json
import math
import re
import shlex
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sake.eval.checks import evaluate_checks, resolve_within
from sake.eval.metrics import diff_reports
from sake.eval.models import BaselineDiff, CaseSummary, EvalReport
from sake.eval.report_store import EvalTrendPoint, FileEvalReportStore
from sake.eval.suite import filter_eval_cases, load_eval_suite

BENCH_FIXTURE = (
    Path(__file__).resolve().parents[1] / "docs" / "evals" / "worktree-benchmarks.json"
)
ORIGINAL_SIX_IDS = {
    "bench-create-calculator",
    "bench-fix-multiply-bug",
    "bench-config-regex-constant",
    "bench-multi-file-greeting",
    "bench-holdout-json-serializer",
    "bench-holdout-preserve-existing-api",
}


def _make_report(
    run_id: str,
    *,
    suite_name: str = "worktree-coding-benchmarks",
    created_at: datetime | None = None,
    model: str | None = "claude-sonnet",
    profile: str | None = "coder",
    golden_rate: float = 1.0,
    holdout_rate: float = 1.0,
    avg_steps: float = 3.0,
    total_cost_usd: float = 0.05,
    tool_error_rate: float = 0.0,
) -> EvalReport:
    summaries = [
        CaseSummary(
            case_id="case-golden",
            group="golden",
            trials=1,
            passed_trials=1 if golden_rate >= 0.5 else 0,
            pass_rate=golden_rate,
            pass_at_k={"1": golden_rate},
            avg_steps=avg_steps,
            avg_cost_usd=total_cost_usd / 2,
            tool_error_rate=tool_error_rate,
        ),
        CaseSummary(
            case_id="case-holdout",
            group="holdout",
            trials=1,
            passed_trials=1 if holdout_rate >= 0.5 else 0,
            pass_rate=holdout_rate,
            pass_at_k={"1": holdout_rate},
            avg_steps=avg_steps,
            avg_cost_usd=total_cost_usd / 2,
            tool_error_rate=tool_error_rate,
        ),
    ]
    return EvalReport(
        run_id=run_id,
        suite_name=suite_name,
        created_at=created_at or datetime.now(UTC),
        model=model,
        profile=profile,
        case_summaries=summaries,
        overall_pass_rate=(golden_rate + holdout_rate) / 2,
        overall_pass_at_k={"1": (golden_rate + holdout_rate) / 2},
        avg_steps=avg_steps,
        total_cost_usd=total_cost_usd,
        tool_error_rate=tool_error_rate,
    )


@pytest.mark.asyncio
async def test_save_load_report_and_diff_roundtrip(tmp_path: Path) -> None:
    runs_dir = tmp_path / "eval" / "runs"
    store = FileEvalReportStore(runs_dir)
    base_time = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)

    baseline = _make_report(
        "run-001",
        created_at=base_time,
        golden_rate=1.0,
        holdout_rate=0.0,
        avg_steps=0.0,
        total_cost_usd=0.0,
        tool_error_rate=0.2,
    )
    saved_path = await store.save_report(baseline)
    assert saved_path == (runs_dir / "run-001" / "report.json").resolve()
    assert saved_path.is_file()
    assert not (runs_dir / "run-001" / "diff.json").exists()
    assert list((runs_dir / "run-001").glob("*.tmp")) == []

    loaded = await store.load_report("run-001")
    assert loaded == baseline
    assert await store.load_diff("run-001") is None

    candidate = _make_report(
        "run-002",
        created_at=base_time + timedelta(minutes=5),
        golden_rate=1.0,
        holdout_rate=1.0,
        avg_steps=4.0,
        total_cost_usd=0.12,
        tool_error_rate=0.05,
    )
    diff = diff_reports(baseline, candidate)
    assert math.isinf(diff.cost_ratio)
    assert math.isinf(diff.avg_steps_ratio)

    saved_cand = await store.save_report(candidate, diff=diff)
    assert saved_cand == (runs_dir / "run-002" / "report.json").resolve()
    diff_file = runs_dir / "run-002" / "diff.json"
    assert diff_file.is_file()
    raw_diff = json.loads(diff_file.read_text(encoding="utf-8"))
    assert raw_diff["cost_ratio"] == "Infinity"

    loaded_cand = await store.load_report("run-002")
    loaded_diff = await store.load_diff("run-002")
    assert loaded_cand == candidate
    assert isinstance(loaded_diff, BaselineDiff)
    assert loaded_diff.baseline_run_id == "run-001"
    assert loaded_diff.candidate_run_id == "run-002"
    assert loaded_diff.improved_cases == ["case-holdout"]
    assert math.isinf(loaded_diff.cost_ratio)

    with pytest.raises(FileNotFoundError):
        await store.load_report("missing-run")
    assert await store.load_diff("missing-run") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "   ",
        ".",
        "..",
        "../escape",
        "../../etc/passwd",
        "a/b",
        "a\\b",
        ".hidden",
        "run..id",
        "/abs/path",
        "run\x00id",
    ],
)
async def test_run_id_validation_blocks_path_traversal(
    tmp_path: Path, bad_id: str
) -> None:
    store = FileEvalReportStore(tmp_path / "runs")
    report = _make_report(bad_id)

    with pytest.raises(ValueError, match="Invalid run_id"):
        await store.save_report(report)
    with pytest.raises(ValueError, match="Invalid run_id"):
        await store.load_report(bad_id)
    with pytest.raises(ValueError, match="Invalid run_id"):
        await store.load_diff(bad_id)
    assert not (tmp_path / "escape").exists()


@pytest.mark.asyncio
async def test_run_id_symlink_escape_is_rejected(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    outside = tmp_path / "outside"
    runs_dir.mkdir()
    outside.mkdir()
    (runs_dir / "sneaky-link").symlink_to(outside)

    store = FileEvalReportStore(runs_dir)
    with pytest.raises(ValueError):
        await store.save_report(_make_report("sneaky-link"))
    assert not (outside / "report.json").exists()


@pytest.mark.asyncio
async def test_list_runs_sorts_descending_filters_and_skips_corrupt(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    store = FileEvalReportStore(runs_dir)
    assert await store.list_runs() == []

    t0 = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    r1 = _make_report("run-a1", suite_name="suite-a", created_at=t0, model="m1")
    r2 = _make_report(
        "run-b1",
        suite_name="suite-b",
        created_at=t0 + timedelta(hours=1),
        model="m2",
        profile="architect",
    )
    r3 = _make_report(
        "run-a2",
        suite_name="suite-a",
        created_at=datetime(2026, 12, 1, 10, 0),
        model="m3",
    )
    await store.save_report(r2)
    await store.save_report(r1)
    await store.save_report(r3)

    (runs_dir / "not-a-dir.txt").write_text("junk", encoding="utf-8")
    (runs_dir / ".hidden-dir").mkdir()
    (runs_dir / "empty-run").mkdir()
    corrupt_dir = runs_dir / "corrupt-run"
    corrupt_dir.mkdir()
    (corrupt_dir / "report.json").write_text("{not valid json", encoding="utf-8")

    all_runs = await store.list_runs()
    assert [p.run_id for p in all_runs] == ["run-a2", "run-b1", "run-a1"]
    assert all(isinstance(p, EvalTrendPoint) for p in all_runs)
    assert all_runs[1].profile == "architect"
    assert all_runs[1].model == "m2"
    dumped = all_runs[0].model_dump(mode="json")
    assert EvalTrendPoint.model_validate(dumped) == all_runs[0]

    suite_a = await store.list_runs(suite_name="suite-a")
    assert [p.run_id for p in suite_a] == ["run-a2", "run-a1"]

    limited = await store.list_runs(limit=2)
    assert [p.run_id for p in limited] == ["run-a2", "run-b1"]
    assert await store.list_runs(limit=0) == []


@pytest.mark.asyncio
async def test_latest_baseline_and_compare_with_latest(tmp_path: Path) -> None:
    store = FileEvalReportStore(tmp_path / "runs")
    t0 = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)

    r1 = _make_report(
        "run-1",
        suite_name="suite-main",
        created_at=t0,
        golden_rate=1.0,
        holdout_rate=0.5,
        avg_steps=4.0,
        total_cost_usd=0.10,
        tool_error_rate=0.10,
    )
    assert await store.latest_baseline("suite-main") is None
    assert await store.compare_with_latest(r1) is None

    await store.save_report(r1)
    r_other = _make_report(
        "run-other",
        suite_name="suite-other",
        created_at=t0 + timedelta(hours=5),
    )
    await store.save_report(r_other)

    r2 = _make_report(
        "run-2",
        suite_name="suite-main",
        created_at=t0 + timedelta(hours=1),
        golden_rate=1.0,
        holdout_rate=1.0,
        avg_steps=5.0,
        total_cost_usd=0.20,
        tool_error_rate=0.05,
    )
    await store.save_report(r2)

    latest = await store.latest_baseline("suite-main")
    assert latest is not None and latest.run_id == "run-2"
    prior = await store.latest_baseline("suite-main", exclude_run_id="run-2")
    assert prior is not None and prior.run_id == "run-1"

    r3 = _make_report(
        "run-3",
        suite_name="suite-main",
        created_at=t0 + timedelta(hours=2),
        golden_rate=0.0,
        holdout_rate=1.0,
        avg_steps=2.5,
        total_cost_usd=0.10,
        tool_error_rate=0.15,
    )
    diff_before_save = await store.compare_with_latest(r3)
    assert diff_before_save is not None
    assert diff_before_save.baseline_run_id == "run-2"
    assert diff_before_save.candidate_run_id == "run-3"
    assert diff_before_save.golden_regressions == ["case-golden"]
    assert diff_before_save.holdout_regressions == []
    assert diff_before_save.avg_steps_ratio == pytest.approx(0.5)
    assert diff_before_save.cost_ratio == pytest.approx(0.5)
    assert diff_before_save.tool_error_rate_delta == pytest.approx(0.10)

    await store.save_report(r3, diff=diff_before_save)
    diff_after_save = await store.compare_with_latest(r3)
    assert diff_after_save == diff_before_save


@pytest.mark.asyncio
async def test_worktree_benchmarks_suite_has_18_valid_stratified_cases(
    tmp_path: Path,
) -> None:
    suite = await load_eval_suite(BENCH_FIXTURE)
    assert len(suite.cases) == 18

    ids = {case.id for case in suite.cases}
    assert ORIGINAL_SIX_IDS.issubset(ids)

    golden = filter_eval_cases(suite, groups=["golden"])
    regression = filter_eval_cases(suite, groups=["regression"])
    holdout = filter_eval_cases(suite, groups=["holdout"])
    assert len(golden) >= 8
    assert len(regression) >= 5
    assert len(holdout) >= 5

    observed_check_kinds: set[str] = set()
    for case in suite.cases:
        assert case.prompt.strip()
        assert case.checks
        check_names = [c.name for c in case.checks]
        assert len(check_names) == len(set(check_names))

        case_dir = tmp_path / case.id
        case_dir.mkdir()
        for rel, content in case.fixture_files.items():
            target = resolve_within(case_dir, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        for check in case.checks:
            observed_check_kinds.add(check.kind)
            if check.kind == "regex_match":
                assert check.expected is not None
                re.compile(check.expected, re.M)
            if check.kind == "command":
                tokens = shlex.split(check.target)
                assert tokens[0] == "python3" and tokens[1] == "-c"
                compile(tokens[2], f"<{case.id}:{check.name}>", "exec")

        baseline_results = await evaluate_checks(case_dir, case.checks)
        assert not all(baseline_results.values()), (
            f"unmodified fixture for {case.id} unexpectedly passed all checks"
        )

    assert observed_check_kinds == {
        "file_exists",
        "file_contains",
        "file_not_contains",
        "regex_match",
        "command",
    }
