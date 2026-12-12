"""Tests for versioned promotion, exact rollback, drift monitoring, and /evolve."""

from __future__ import annotations

import asyncio
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from sake import config
from sake.agent.memory.store import FileMemoryStore
from sake.app.build import build_app_runtime
from sake.app.commands import COMMANDS, SlashCommandRouter
from sake.eval.models import FailureKind
from sake.evolve.candidates import build_regression_case
from sake.evolve.distiller import cluster_id
from sake.evolve.models import (
    DriftAlert,
    EvolutionProposal,
    EvolutionTier,
    FailureCluster,
    FilePatch,
    GateCheckResult,
    GateVerdict,
    PromotionResult,
    ProposalStatus,
)
from sake.evolve.monitor import check_drift
from sake.evolve.promoter import Promoter, PromotionError
from sake.session import FileTapeStore
from sake.session.query import SessionQuery
from tests.test_architecture_boundaries import SRC_ROOT, violations_in

SIGNATURE = "tool_schema_fight:edit_file:trace.tool_call.schema_error"
SKILL = ".sake/skills/debug/SKILL.md"
PROFILE = "work"
MODEL = "gpt-test"
NOW = datetime(2026, 12, 8, 12, tzinfo=UTC)


def _cluster(sessions: list[str] | None = None) -> FailureCluster:
    return FailureCluster(
        cluster_id=cluster_id(SIGNATURE),
        failure_kind=FailureKind.TOOL_SCHEMA_FIGHT,
        tool_name="edit_file",
        signature=SIGNATURE,
        hit_count=4,
        session_ids=sessions or ["s1", "s2"],
        sample_entry_ids=[("s1", 1)],
    )


def _proposal(
    proposal_id: str,
    tier: EvolutionTier,
    *,
    patches: list[FilePatch] | None = None,
    sessions: list[str] | None = None,
    **overrides: Any,
) -> EvolutionProposal:
    cluster = _cluster(sessions)
    fields: dict[str, Any] = dict(
        id=proposal_id,
        created_at=NOW,
        tier=tier,
        cluster=cluster,
        title=f"Fix {proposal_id}",
        rationale="recurring schema fights",
        regression_case=build_regression_case(cluster),
        patches=patches or [],
        source_session_ids=cluster.session_ids,
    )
    return EvolutionProposal(**{**fields, **overrides})


def _verdict(proposal: EvolutionProposal, *, passed: bool = True) -> GateVerdict:
    return GateVerdict(
        proposal_id=proposal.id,
        passed=passed,
        checked_at=NOW,
        checks=[GateCheckResult(name="golden", passed=passed)],
        baseline_pass_rate=0.5,
        candidate_pass_rate=0.9 if passed else 0.1,
    )


def _skill_patch(content: str, operation: str = "create") -> list[FilePatch]:
    return [FilePatch(rel_path=SKILL, operation=operation, content=content)]


async def test_gate_failed_proposal_is_never_staged_or_promoted(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    promoter = Promoter(workspace, tmp_path / "evo")
    proposal = _proposal("p-fail", EvolutionTier.TIER1_SKILL, patches=_skill_patch("x"))

    staged = await promoter.stage(proposal, _verdict(proposal, passed=False))

    assert staged.status is ProposalStatus.GATE_FAILED
    assert (workspace / SKILL).exists() is False
    with pytest.raises(PromotionError, match="gate_failed"):
        await promoter.approve("p-fail")
    assert not (tmp_path / "evo" / "snapshots").exists()
    ledger = await promoter.load_ledger()
    assert [(row["proposal_id"], row["status"]) for row in ledger] == [
        ("p-fail", "gate_failed")
    ]
    assert await promoter.list_proposals(status=ProposalStatus.PENDING_APPROVAL) == []


async def test_stage_defaults_to_pending_and_auto_trial_needs_the_flag(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    proposal = _proposal(
        "p-trial", EvolutionTier.TIER1_SKILL, patches=_skill_patch("# Debug\n")
    )

    pending = await Promoter(workspace, tmp_path / "evo-a").stage(
        proposal, _verdict(proposal)
    )
    assert pending.status is ProposalStatus.PENDING_APPROVAL

    auto = Promoter(workspace, tmp_path / "evo-b", auto_promote_tier1=True)
    staged = await auto.stage(proposal, _verdict(proposal))

    assert staged.status is ProposalStatus.TRIAL_ACTIVE
    assert (workspace / SKILL).read_text(encoding="utf-8") == "# Debug\n"
    [row] = await auto.load_ledger()
    assert row["status"] == "trial_active"
    assert str(row["revision_id"]).startswith("rev-")

    rolled = await auto.rollback(str(row["revision_id"]))

    assert rolled.status is ProposalStatus.ROLLED_BACK
    assert not (workspace / SKILL).exists()


async def test_skill_promotion_snapshots_and_fires_the_reload_hook(
    tmp_path: Path,
) -> None:
    reloads: list[PromotionResult] = []

    async def on_promoted(result: PromotionResult) -> None:
        reloads.append(result)

    workspace = tmp_path / "ws"
    promoter = Promoter(workspace, tmp_path / "evo", on_promoted=on_promoted)
    proposal = _proposal(
        "p-skill", EvolutionTier.TIER1_SKILL, patches=_skill_patch("# Debug\n")
    )
    await promoter.stage(proposal, _verdict(proposal))

    [pending] = await promoter.list_proposals(status=ProposalStatus.PENDING_APPROVAL)
    assert pending.id == "p-skill"
    result = await promoter.approve("p-skill")

    assert result.status is ProposalStatus.PROMOTED
    assert result.requires_reload is True
    assert result.applied_paths == [SKILL]
    assert Path(str(result.snapshot_dir)).is_dir()
    assert (workspace / SKILL).read_text(encoding="utf-8") == "# Debug\n"
    assert [item.revision_id for item in reloads] == [result.revision_id]
    ledger = await promoter.load_ledger()
    assert [row["status"] for row in ledger] == ["pending_approval", "promoted"]
    assert ledger[-1]["revision_id"] == result.revision_id


async def test_rollback_restores_the_modified_skill_file_exactly(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    target = workspace / SKILL
    target.parent.mkdir(parents=True)
    target.write_text("original\n", encoding="utf-8")
    promoter = Promoter(workspace, tmp_path / "evo")
    proposal = _proposal(
        "p-update",
        EvolutionTier.TIER1_SKILL,
        patches=_skill_patch("regressed\n", "update"),
    )
    await promoter.stage(proposal, _verdict(proposal))

    result = await promoter.approve("p-update")
    assert target.read_text(encoding="utf-8") == "regressed\n"

    restored = await promoter.rollback(result.revision_id)

    assert restored.status is ProposalStatus.ROLLED_BACK
    assert restored.requires_reload is True
    assert target.read_text(encoding="utf-8") == "original\n"
    assert (await promoter.load_ledger())[-1]["status"] == "rolled_back"
    with pytest.raises(PromotionError, match="rolled_back"):
        await promoter.rollback(result.revision_id)


async def test_lesson_promotion_uses_memory_store_and_rollback_rebuilds_index(
    tmp_path: Path,
) -> None:
    reloads: list[PromotionResult] = []

    async def on_promoted(result: PromotionResult) -> None:
        reloads.append(result)

    memory = FileMemoryStore(tmp_path / "ws" / ".sake" / "memory")
    await memory.upsert("old", "old", "old fact")
    promoter = Promoter(
        tmp_path / "ws", tmp_path / "evo", memory, on_promoted=on_promoted
    )
    proposal = _proposal(
        "p-lesson",
        EvolutionTier.TIER1_LESSON,
        lesson_slug="debug-lesson",
        lesson_objective="Stop schema fights",
        lesson_fact="Always re-read the file before editing.",
        lesson_tags=["tools"],
    )
    await promoter.stage(proposal, _verdict(proposal))

    result = await promoter.approve("p-lesson")

    lesson = memory.lessons_dir / "debug-lesson.md"
    assert result.requires_reload is False
    assert result.applied_paths == [str(lesson)]
    assert "Always re-read the file before editing." in lesson.read_text(
        encoding="utf-8"
    )
    assert "debug-lesson" in memory.index_path.read_text(encoding="utf-8")
    assert reloads == []

    # Concurrent lesson added after promotion must survive rollback index rebuild.
    await memory.upsert("concurrent", "kept", "concurrent fact")

    await promoter.rollback(result.revision_id)

    assert not lesson.exists()
    assert memory.index_path.read_text(encoding="utf-8") == (
        "- [concurrent](lessons/concurrent.md) — kept\n- [old](lessons/old.md) — old\n"
    )


async def test_lesson_promotion_rejects_traversal_slug_before_snapshot(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "ws" / ".sake" / "outside.md"
    outside.parent.mkdir(parents=True)
    outside.write_text("do not overwrite", encoding="utf-8")
    memory = FileMemoryStore(tmp_path / "ws" / ".sake" / "memory")
    promoter = Promoter(tmp_path / "ws", tmp_path / "evo", memory)
    proposal = _proposal(
        "p-evil-slug",
        EvolutionTier.TIER1_LESSON,
        lesson_slug="../outside",
        lesson_objective="obj",
        lesson_fact="fact",
    )
    await promoter.stage(proposal, _verdict(proposal))

    with pytest.raises(PromotionError, match="invalid lesson slug"):
        await promoter.approve("p-evil-slug")

    assert outside.read_text(encoding="utf-8") == "do not overwrite"


async def test_reject_records_a_cooldown_row_and_blocks_approval(
    tmp_path: Path,
) -> None:
    promoter = Promoter(tmp_path / "ws", tmp_path / "evo")
    proposal = _proposal(
        "p-reject", EvolutionTier.TIER1_SKILL, patches=_skill_patch("x")
    )
    await promoter.stage(proposal, _verdict(proposal))

    rejected = await promoter.reject("p-reject", "not worth a lesson")

    assert rejected.status is ProposalStatus.REJECTED
    row = (await promoter.load_ledger())[-1]
    assert (row["status"], row["reason"], row["signature"]) == (
        "rejected",
        "not worth a lesson",
        SIGNATURE,
    )
    with pytest.raises(PromotionError, match="rejected"):
        await promoter.approve("p-reject")


async def test_unsafe_patch_path_is_refused_before_any_snapshot(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    promoter = Promoter(workspace, tmp_path / "evo")
    proposal = _proposal(
        "p-escape",
        EvolutionTier.TIER1_SKILL,
        patches=[
            FilePatch(rel_path="../escape/SKILL.md", operation="create", content="x")
        ],
    )
    await promoter.stage(proposal, _verdict(proposal))

    with pytest.raises(PromotionError, match="promotion of p-escape failed"):
        await promoter.approve("p-escape")

    assert not (tmp_path / "escape").exists()
    assert not (tmp_path / "evo" / "snapshots").exists()


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


async def test_tier3_commits_on_an_isolated_branch_and_never_touches_main(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")
    main_sha = _git(repo, "rev-parse", "main")

    created: list[tuple[str, str, str]] = []

    async def pr_creator(branch: str, title: str, body: str) -> str:
        created.append((branch, title, body))
        return "https://example.com/draft/1"

    promoter = Promoter(repo, tmp_path / "evo")
    proposal = _proposal(
        "p-code",
        EvolutionTier.TIER3_CODE_PR,
        patches=[
            FilePatch(
                rel_path="src/sake/thing.py", operation="create", content="V = 1\n"
            )
        ],
    )
    await promoter.stage(proposal, _verdict(proposal))

    result = await promoter.approve("p-code", pr_creator=pr_creator)

    assert result.branch_name == "evolve/p-code"
    assert result.pr_url == "https://example.com/draft/1"
    assert result.requires_reload is False
    assert created == [("evolve/p-code", "Fix p-code", "recurring schema fights")]
    assert _git(repo, "rev-parse", "main") == main_sha
    assert not (repo / "src/sake/thing.py").exists()
    assert _git(repo, "rev-parse", "evolve/p-code") != main_sha
    committed = _git(
        repo, "show", "--name-only", "--pretty=format:", "evolve/p-code"
    ).split()
    assert committed == ["src/sake/thing.py"]


def _session(
    store: FileTapeStore,
    cwd: Path,
    session_id: str,
    *,
    profile: str | None,
    model: str | None,
    errors: int = 0,
) -> None:
    record = store.create(
        cwd=cwd, title=session_id, session_id=session_id, profile=profile, model=model
    )
    for _ in range(errors):
        record.tape.append_event(
            "trace.tool_call",
            {"tool_name": "edit_file", "status": "invalid_arguments", "is_error": True},
        )


def _write_live_revision(
    root: Path,
    proposal: EvolutionProposal,
    *,
    status: str,
    recorded_at: datetime,
    revision_id: str = "rev-live",
) -> Path:
    ledger = root / "ledger.jsonl"
    proposals = root / "proposals"
    proposals.mkdir(parents=True, exist_ok=True)
    (proposals / f"{proposal.id}.json").write_text(
        json.dumps(proposal.model_dump(mode="json")), encoding="utf-8"
    )
    row = {
        "recorded_at": recorded_at.isoformat(),
        "proposal_id": proposal.id,
        "revision_id": revision_id,
        "status": status,
        "signature": SIGNATURE,
        "hit_count": 4,
    }
    ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return ledger


async def _drift_case(
    root: Path,
    status: str,
    *,
    base_total: int = 6,
    base_errors: int = 1,
    post_total: int = 6,
    post_errors: int = 6,
    attributed: bool = True,
) -> list[DriftAlert]:
    root.mkdir(parents=True, exist_ok=True)
    store = FileTapeStore(root / "sessions")
    cwd = root / "ws"
    cwd.mkdir()
    for index in range(base_total):
        _session(
            store,
            cwd,
            f"base-{index}",
            profile=PROFILE,
            model=MODEL,
            errors=base_errors if index == 0 else 0,
        )
    source = ["base-0"]
    if not attributed:
        _session(store, cwd, "foreign", profile="personal", model=MODEL, errors=1)
        source = ["foreign"]
    cut = datetime.now(UTC)
    await asyncio.sleep(0.01)
    for index in range(post_total):
        _session(
            store,
            cwd,
            f"new-{index}",
            profile=PROFILE,
            model=MODEL,
            errors=1 if index < post_errors else 0,
        )
    proposal = _proposal(
        "p-drift",
        EvolutionTier.TIER1_SKILL,
        patches=_skill_patch("# Debug\n"),
        sessions=source,
    )
    ledger = _write_live_revision(
        root / "evolution", proposal, status=status, recorded_at=cut
    )
    return await check_drift(
        SessionQuery(store.sessions_dir), ledger, profile=PROFILE, model=MODEL
    )


async def test_drift_skips_thin_windows_and_healthy_regressions(tmp_path: Path) -> None:
    thin = await _drift_case(tmp_path / "thin", "promoted", post_total=4)
    flat = await _drift_case(tmp_path / "flat", "promoted", post_errors=1)

    assert thin == []
    assert flat == []


async def test_drift_ignores_revisions_from_another_profile_or_model(
    tmp_path: Path,
) -> None:
    other_profile = await _drift_case(
        tmp_path / "profile", "promoted", attributed=False
    )
    store = FileTapeStore(tmp_path / "switched" / "sessions")
    cwd = tmp_path / "switched-ws"
    cwd.mkdir(parents=True)
    for index in range(6):
        _session(store, cwd, f"base-{index}", profile=PROFILE, model=MODEL)
    proposal = _proposal("p-drift", EvolutionTier.TIER1_SKILL, sessions=["base-0"])
    ledger = _write_live_revision(
        tmp_path / "switched" / "evolution",
        proposal,
        status="trial_active",
        recorded_at=datetime.now(UTC),
    )
    switched = await check_drift(
        SessionQuery(store.sessions_dir), ledger, profile=PROFILE, model="other-model"
    )

    assert other_profile == []
    assert switched == []


@pytest.mark.parametrize(
    ("status", "action"),
    (("promoted", "warn_rollback"), ("trial_active", "auto_rollback")),
)
async def test_drift_action_depends_on_how_the_revision_went_live(
    tmp_path: Path, status: str, action: str
) -> None:
    [alert] = await _drift_case(tmp_path / status, status)

    assert alert.recommended_action == action
    assert alert.revision_id == "rev-live"
    assert alert.proposal_id == "p-drift"
    assert (alert.profile, alert.model) == (PROFILE, MODEL)
    assert alert.failure_kind is FailureKind.TOOL_SCHEMA_FIGHT
    assert alert.sample_sessions == 6
    assert alert.baseline_rate < alert.current_rate
    assert "edit_file" in alert.detail


async def test_drift_drops_a_revision_once_the_ledger_says_rolled_back(
    tmp_path: Path,
) -> None:
    root = tmp_path / "rolled"
    [alert] = await _drift_case(root, "promoted")
    assert alert.recommended_action == "warn_rollback"

    ledger = root / "evolution" / "ledger.jsonl"
    row = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    row.update(status="rolled_back", recorded_at=datetime.now(UTC).isoformat())
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    query = SessionQuery(FileTapeStore(root / "sessions").sessions_dir)

    assert await check_drift(query, ledger, profile=PROFILE, model=MODEL) == []


async def test_evolve_commands_route_diagnose_list_approve_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    reloads: list[str] = []
    monkeypatch.setattr(runtime, "reload_extensions", lambda: reloads.append("reload"))

    assert "evolve" in COMMANDS
    assert "/evolve" in (await router.run("/help all")).message
    assert COMMANDS["evolve"].signature in (await router.run("/help evolve")).message
    assert (await router.run("/evolve")).message.startswith("Usage: /evolve")
    assert (await router.run("/evolve list")).message == "No proposals."
    assert (await router.run("/evolve list bogus")).message.startswith("Usage: /evolve")
    assert (await router.run("/evolve diagnose")).message == "No failure clusters."
    assert (await router.run("/evolve run")).message.startswith("No proposals:")
    assert (await router.run("/evolve monitor")).message.startswith(
        "No profile or model selected"
    )
    assert (await router.run("/evolve reject")).message.startswith("Usage: /evolve")
    assert (await router.run("/evolve approve nope")).message == (
        "/evolve approve failed: unknown proposal: nope"
    )
    assert (await router.run("/evolve rollback nope")).message == (
        "/evolve rollback failed: unknown revision: nope"
    )
    assert reloads == []

    memory = FileMemoryStore(config.project_dir(tmp_path) / "memory")
    promoter = Promoter(tmp_path, tmp_path / "evolution", memory)
    proposal = _proposal(
        "p-cli",
        EvolutionTier.TIER1_PROMPT_PACK,
        patches=[
            FilePatch(
                rel_path=".sake/profiles/fast/workflow.md",
                operation="create",
                content="# Workflow\n",
            )
        ],
    )
    await promoter.stage(proposal, _verdict(proposal))

    listed = (await router.run("/evolve list pending_approval")).message
    assert "p-cli" in listed
    assert "tier1_prompt_pack" in listed
    assert "pending_approval" in listed

    approved = (await router.run("/evolve approve p-cli")).message
    assert approved.startswith("promoted: p-cli as rev-")
    assert "extensions reloaded" in approved
    assert reloads == ["reload"]
    workflow = tmp_path / ".sake/profiles/fast/workflow.md"
    assert workflow.read_text(encoding="utf-8") == "# Workflow\n"

    revision_id = (await promoter.load_ledger())[-1]["revision_id"]
    rolled = (await router.run(f"/evolve rollback {revision_id}")).message
    assert rolled.startswith("rolled_back: p-cli as ")
    assert reloads == ["reload", "reload"]
    assert not workflow.exists()


async def test_evolve_commands_reject_a_pending_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    promoter = Promoter(
        tmp_path,
        tmp_path / "evolution",
        FileMemoryStore(config.project_dir(tmp_path) / "memory"),
    )
    proposal = _proposal(
        "p-no", EvolutionTier.TIER1_SKILL, patches=_skill_patch("# Debug\n")
    )
    await promoter.stage(proposal, _verdict(proposal))

    message = (await router.run("/evolve reject p-no too small to matter")).message

    assert message == "rejected: p-no"
    assert (await promoter.load_ledger())[-1]["reason"] == "too small to matter"
    assert not (tmp_path / SKILL).exists()


def test_promoter_and_monitor_keep_evolve_layer_boundaries() -> None:
    for name in ("promoter", "monitor"):
        source = (SRC_ROOT / "evolve" / f"{name}.py").read_text(encoding="utf-8")
        assert violations_in(source, package="sake.evolve") == [], name
        assert "# Card" not in source
        assert "# Phase" not in source
