"""Tests for the ``sake eval`` and ``sake evolve`` sub-apps."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from sake import config
from sake.agent.memory.store import FileMemoryStore
from sake.cli_harness import register_harness_cli
from sake.eval.models import FailureKind
from sake.evolve.candidates import build_regression_case
from sake.evolve.distiller import cluster_id
from sake.evolve.models import (
    EvolutionProposal,
    EvolutionTier,
    FailureCluster,
    FilePatch,
    GateCheckResult,
    GateVerdict,
    ProposalStatus,
)
from sake.evolve.promoter import Promoter
from sake.session import FileTapeStore

ROOT = Path(__file__).resolve().parents[1]
REPLAY_SUITE = ROOT / "docs" / "evals" / "replay-cases.json"
SIGNATURE = "tool_schema_fight:edit_file:trace.tool_call.schema_error"
PROFILE = "work"
MODEL = "gpt-test"
NOW = datetime(2026, 12, 8, 12, tzinfo=UTC)
WORKFLOW = ".sake/profiles/fast/workflow.md"


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))


@dataclass(frozen=True)
class Output:
    exit_code: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        return self.stdout + self.stderr


def _invoke(*args: str | Path) -> Output | None:
    app = typer.Typer()
    register_harness_cli(app)
    result = CliRunner().invoke(app, [str(a) for a in args])
    return Output(result.exit_code, result.stdout, result.stderr)


def _json(result: Output | None) -> Any:
    assert result is not None
    assert result.exit_code == 0, result.output
    assert result.stdout.strip().startswith(("[", "{")), result.output
    return json.loads(result.stdout)


def _project(workspace: Path) -> Path:
    return config.project_dir(workspace)


def _store(workspace: Path) -> FileTapeStore:
    return FileTapeStore(_project(workspace) / "sessions")


def _session(
    workspace: Path, session_id: str, *, errors: int = 0, profile: str | None = PROFILE
) -> None:
    record = _store(workspace).create(
        cwd=workspace,
        title=session_id,
        session_id=session_id,
        profile=profile,
        model=MODEL,
    )
    for _ in range(errors):
        record.tape.append_event(
            "trace.tool_call",
            {"tool_name": "edit_file", "status": "invalid_arguments", "is_error": True},
        )


def _proposal(proposal_id: str, sessions: list[str] | None = None) -> EvolutionProposal:
    session_ids = sessions or ["s1", "s2"]
    cluster = FailureCluster(
        cluster_id=cluster_id(SIGNATURE),
        failure_kind=FailureKind.TOOL_SCHEMA_FIGHT,
        tool_name="edit_file",
        signature=SIGNATURE,
        hit_count=4,
        session_ids=session_ids,
        sample_entry_ids=[(session_ids[0], 1)],
    )
    return EvolutionProposal(
        id=proposal_id,
        created_at=NOW,
        tier=EvolutionTier.TIER1_PROMPT_PACK,
        cluster=cluster,
        title=f"Fix {proposal_id}",
        rationale="recurring schema fights",
        regression_case=build_regression_case(cluster),
        patches=[
            FilePatch(rel_path=WORKFLOW, operation="create", content="# Workflow\n")
        ],
        source_session_ids=cluster.session_ids,
    )


async def _stage(
    workspace: Path, *proposal_ids: str, sessions: list[str] | None = None
) -> Promoter:
    promoter = Promoter(
        workspace,
        _project(workspace) / "evolution",
        FileMemoryStore(_project(workspace) / "memory"),
    )
    for proposal_id in proposal_ids:
        proposal = _proposal(proposal_id, sessions)
        await promoter.stage(
            proposal,
            GateVerdict(
                proposal_id=proposal_id,
                passed=True,
                checked_at=NOW,
                checks=[GateCheckResult(name="golden", passed=True)],
                baseline_pass_rate=0.5,
                candidate_pass_rate=0.9,
            ),
        )
    return promoter


def test_replay_runs_the_default_suite_to_completion() -> None:
    result = _invoke("eval", "replay")

    assert result.exit_code == 0, result.output
    assert "16/16 passed, 0 failed" in result.stdout


def test_replay_json_report_is_parseable() -> None:
    report = _json(_invoke("eval", "replay", "--suite", REPLAY_SUITE, "--json"))

    assert report["total"] == 16
    assert report["passed"] == 16
    assert report["failed"] == 0
    assert len(report["results"]) == 16
    assert all(r["passed"] for r in report["results"])


def test_replay_failed_scenario_exits_non_zero(tmp_path: Path) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "suite": "broken",
                "scenarios": [
                    {
                        "id": "wrong-ids",
                        "entries": [
                            {"id": 1, "kind": "user", "payload": {"content": "hi"}}
                        ],
                        "expectation": {"expected_entry_ids": [99]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = _invoke("eval", "replay", "--suite", suite)

    assert result.exit_code == 1
    assert "broken: 0/1 passed, 1 failed" in result.stdout
    assert "FAIL wrong-ids: projected_ids=[1] != [99]" in result.stdout
    failed = _invoke("eval", "replay", "--suite", suite, "--json")
    assert failed is not None and failed.exit_code == 1
    report = json.loads(failed.stdout)
    assert (report["failed"], report["results"][0]["passed"]) == (1, False)


def test_replay_missing_suite_is_a_usage_error(tmp_path: Path) -> None:
    result = _invoke("eval", "replay", "--suite", tmp_path / "nope.json")

    assert result.exit_code == 2
    assert "replay suite not found" in result.output


def test_stats_aggregates_sessions_in_text_and_json(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    _session(workspace, "s1", errors=2)
    _session(workspace, "s2", errors=1)

    result = _invoke("eval", "stats", "--workspace", workspace)
    stats = _json(_invoke("eval", "stats", "--workspace", workspace, "--json"))
    one = _json(
        _invoke(
            "eval", "stats", "--workspace", workspace, "--session-id", "s1", "--json"
        )
    )
    empty = _json(_invoke("eval", "stats", "--workspace", tmp_path / "none", "--json"))

    assert result.exit_code == 0, result.output
    assert result is not None and "session_count=2 llm_calls=0" in result.stdout
    assert (
        "tool_calls=3 tool_errors=3 tool_error_rate=1.0 compactions=0" in result.stdout
    )
    assert "edit_file: calls=3 errors=3 error_rate=1.0" in result.stdout
    assert stats["session_count"] == 2
    assert (stats["tool_calls"], stats["tool_errors"]) == (3, 3)
    assert stats["by_tool"]["edit_file"] == {
        "calls": 3,
        "errors": 3,
        "error_rate": 1.0,
        "avg_latency_ms": 0.0,
    }
    assert (one["session_id"], one["session_count"], one["tool_calls"]) == (
        "s1",
        1,
        2,
    )
    assert empty["session_count"] == 0


def test_register_harness_cli_exposes_both_groups() -> None:
    for group in ("eval", "evolve"):
        result = _invoke(group, "--help")
        assert result.exit_code == 0, result.output
    assert "replay" in _invoke("eval", "--help").stdout
    assert "stats" in _invoke("eval", "--help").stdout
    evolve_help = _invoke("evolve", "--help").stdout
    for command in ("list", "diagnose", "monitor", "approve", "reject", "rollback"):
        assert command in evolve_help


def test_evolve_lifecycle_end_to_end_in_a_temp_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    asyncio.run(_stage(workspace, "p-live", "p-no"))

    empty = _invoke("evolve", "list", "--workspace", tmp_path / "none")
    assert (empty.exit_code, empty.stdout.strip()) == (0, "No proposals.")
    assert (
        _json(_invoke("evolve", "list", "--workspace", tmp_path / "none", "--json"))
        == []
    )

    pending = _json(
        _invoke(
            "evolve",
            "list",
            "--workspace",
            workspace,
            "--status",
            "pending_approval",
            "--json",
        )
    )
    assert sorted(p["id"] for p in pending) == ["p-live", "p-no"]
    assert {p["status"] for p in pending} == {"pending_approval"}
    text = _invoke("evolve", "list", "--workspace", workspace)
    assert text.exit_code == 0, text.output
    assert "p-live  tier1_prompt_pack  pending_approval  Fix p-live" in text.stdout
    assert (
        "No proposals."
        in _invoke(
            "evolve", "list", "--workspace", workspace, "--status", "promoted"
        ).stdout
    )

    approved = _json(
        _invoke("evolve", "approve", "p-live", "--workspace", workspace, "--json")
    )
    assert approved["status"] == "promoted"
    assert approved["revision_id"].startswith("rev-")
    assert approved["applied_paths"] == [WORKFLOW]
    assert (workspace / WORKFLOW).read_text(encoding="utf-8") == "# Workflow\n"
    approved_text = _invoke("evolve", "approve", "p-no", "--workspace", workspace)
    assert approved_text.stdout.startswith("promoted: p-no as rev-")

    not_pending = _invoke("evolve", "reject", "p-live", "--workspace", workspace)
    assert not_pending.exit_code == 1
    assert "proposal p-live is promoted" in not_pending.stderr

    revision = approved["revision_id"]
    rolled = _json(
        _invoke("evolve", "rollback", revision, "--workspace", workspace, "--json")
    )
    assert rolled["status"] == "rolled_back"
    assert not (workspace / WORKFLOW).exists()

    again = _invoke("evolve", "rollback", revision, "--workspace", workspace)
    assert again.exit_code == 1
    assert "rolled_back" in again.stderr
    promoter = Promoter(workspace, _project(workspace) / "evolution")
    statuses = {p.id: p.status for p in asyncio.run(promoter.list_proposals())}
    assert statuses == {
        "p-live": ProposalStatus.ROLLED_BACK,
        "p-no": ProposalStatus.PROMOTED,
    }


def test_evolve_reject_records_reason_and_blocks_approval(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    asyncio.run(_stage(workspace, "p-reject", "p-reject-json"))

    result = _invoke(
        "evolve",
        "reject",
        "p-reject",
        "--reason",
        "too small to matter",
        "--workspace",
        workspace,
    )
    payload = _json(
        _invoke(
            "evolve",
            "reject",
            "p-reject-json",
            "--reason",
            "too small to matter",
            "--workspace",
            workspace,
            "--json",
        )
    )

    assert result is not None and result.exit_code == 0, result.output
    assert result.stdout.strip() == "rejected: p-reject"
    assert payload["status"] == "rejected"
    ledger = (_project(workspace) / "evolution" / "ledger.jsonl").read_text(
        encoding="utf-8"
    )
    assert ledger.count('"reason": "too small to matter"') == 2
    blocked = _invoke("evolve", "approve", "p-reject", "--workspace", workspace)
    assert blocked is not None and blocked.exit_code == 1
    assert "proposal p-reject is rejected" in blocked.stderr
    assert not (workspace / WORKFLOW).exists()
    rejected = _json(
        _invoke(
            "evolve", "list", "--workspace", workspace, "--status", "rejected", "--json"
        )
    )
    assert sorted(p["id"] for p in rejected) == ["p-reject", "p-reject-json"]


def test_evolve_errors_exit_non_zero_with_a_json_free_message(tmp_path: Path) -> None:
    unknown = _invoke("evolve", "approve", "nope", "--workspace", tmp_path)
    bad_revision = _invoke("evolve", "rollback", "nope", "--workspace", tmp_path)
    bad_status = _invoke("evolve", "list", "--workspace", tmp_path, "--status", "bogus")

    assert unknown.exit_code == 1
    assert "unknown proposal: nope" in unknown.stderr
    assert bad_revision.exit_code == 1
    assert "unknown revision: nope" in bad_revision.stderr
    assert bad_status.exit_code == 2
    assert "unknown status 'bogus'" in bad_status.output


def test_evolve_diagnose_clusters_failures_across_sessions(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()

    empty = _invoke("evolve", "diagnose", "--workspace", workspace)
    assert (empty.exit_code, empty.stdout.strip()) == (0, "No failure clusters.")
    assert (
        _json(_invoke("evolve", "diagnose", "--workspace", workspace, "--json")) == []
    )

    _session(workspace, "s1", errors=2)
    _session(workspace, "s2", errors=1)

    result = _invoke("evolve", "diagnose", "--workspace", workspace)
    clusters = _json(_invoke("evolve", "diagnose", "--workspace", workspace, "--json"))

    assert result.exit_code == 0, result.output
    assert "tool_schema_fight  tool=edit_file  hits=3  sessions=2" in result.stdout
    [cluster] = [
        c
        for c in clusters
        if c["failure_kind"] == "tool_schema_fight" and c["tool_name"] == "edit_file"
    ]
    assert (cluster["hit_count"], cluster["signature"]) == (3, SIGNATURE)
    assert sorted(cluster["session_ids"]) == ["s1", "s2"]


def test_evolve_monitor_reports_drift_for_a_live_revision(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    for index in range(2):
        _session(workspace, f"base-{index}", errors=1 if index == 0 else 0)
    asyncio.run(_stage(workspace, "p-drift", sessions=["base-0", "base-1"]))
    approved = _json(
        _invoke("evolve", "approve", "p-drift", "--workspace", workspace, "--json")
    )
    time.sleep(0.01)
    for index in range(5):
        _session(workspace, f"new-{index}", errors=1)

    unattributed = _invoke("evolve", "monitor", "--workspace", workspace)
    other_model = _json(
        _invoke(
            "evolve",
            "monitor",
            "--workspace",
            workspace,
            "--profile",
            "personal",
            "--model",
            MODEL,
            "--json",
        )
    )
    alerts = _json(
        _invoke(
            "evolve",
            "monitor",
            "--workspace",
            workspace,
            "--profile",
            PROFILE,
            "--model",
            MODEL,
            "--json",
        )
    )
    text = _invoke(
        "evolve",
        "monitor",
        "--workspace",
        workspace,
        "--profile",
        PROFILE,
        "--model",
        MODEL,
    )

    assert unattributed.stdout.strip() == (
        "No profile or model selected; drift is not attributed."
    )
    assert other_model == []
    [alert] = alerts
    assert alert["revision_id"] == approved["revision_id"]
    assert alert["recommended_action"] == "warn_rollback"
    assert alert["baseline_rate"] < alert["current_rate"]
    assert text.exit_code == 0, text.output
    assert text.stdout.startswith(
        f"warn_rollback: {approved['revision_id']} (p-drift) edit_file failures"
    )
    assert "over 5 sessions" in text.stdout

    _invoke("evolve", "rollback", approved["revision_id"], "--workspace", workspace)
    assert (
        _json(
            _invoke(
                "evolve",
                "monitor",
                "--workspace",
                workspace,
                "--profile",
                PROFILE,
                "--model",
                MODEL,
                "--json",
            )
        )
        == []
    )
    assert (
        "No drift detected for work@gpt-test."
        in _invoke(
            "evolve",
            "monitor",
            "--workspace",
            workspace,
            "--profile",
            PROFILE,
            "--model",
            MODEL,
        ).stdout
    )
