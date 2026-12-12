"""Tests for Layer A deterministic offline tape replay (``sake.eval.replay``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sake.eval.models import FailureKind, ReplayExpectation, ReplayScenario
from sake.eval.replay import run_replay_file, run_replay_scenario

REPLAY_FIXTURE = (
    Path(__file__).resolve().parents[1] / "docs" / "evals" / "replay-cases.json"
)


@pytest.mark.asyncio
async def test_replay_baseline_fixture_runs_fast_with_zero_tokens() -> None:
    report = await run_replay_file(REPLAY_FIXTURE)
    assert report.total >= 15
    assert report.failed == 0, [
        (r.scenario_id, r.failures) for r in report.results if not r.passed
    ]
    assert report.passed == report.total
    assert report.duration_ms < 5000.0

    detected_all = {k for r in report.results for k in r.detected_failures}
    assert len(detected_all) >= 8
    assert detected_all == set(FailureKind)


def test_replay_scenario_detects_contract_mismatch() -> None:
    scenario = ReplayScenario(
        id="bad-expectation",
        entries=[
            {"id": 1, "kind": "user", "payload": {"content": "hi"}},
            {
                "id": 2,
                "kind": "prune",
                "payload": {"before_id": 2, "protected_tools": []},
            },
        ],
        expectation=ReplayExpectation(
            expected_entry_ids=[1, 2],
            expected_pruned_before_id=99,
            expected_protected_tools=["read"],
            expected_failure_kinds=[FailureKind.SANDBOX_DENIED],
        ),
    )
    res = run_replay_scenario(scenario)
    assert not res.passed
    assert any("projected_ids" in f for f in res.failures)
    assert any("pruned_before_id" in f for f in res.failures)
    assert any("protected_tools" in f for f in res.failures)
    assert any("missing failure kinds" in f for f in res.failures)
