"""Tests for the offline Distiller: thresholds, cooldown, D1 paths, sanitization."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from sake.eval.feedback import FeedbackRecord, FileFeedbackStore
from sake.eval.models import FailureKind, FailureTag
from sake.evolve import (
    CandidateError,
    Distiller,
    DistillerConfig,
    DriftAlert,
    EvolutionProposal,
    EvolutionTier,
    FailureCluster,
    FilePatch,
    GateCheckResult,
    GateVerdict,
    PromotionResult,
    ProposalStatus,
    build_regression_case,
    cluster_id,
    cluster_signature,
    draft_proposal,
    sanitize_patches,
    sanitize_text,
    validate_candidate,
)
from sake.session import FileTapeStore
from sake.session.query import SessionQuery

SIGNATURE = "tool_schema_fight:edit_file:trace.tool_call.schema_error"
NOW = datetime(2026, 12, 8, 12, tzinfo=UTC)


def _schema_errors(
    store: FileTapeStore,
    cwd: Path,
    session_id: str,
    count: int,
    *,
    tool: str = "edit_file",
) -> None:
    session = store.create(
        cwd=cwd, title=f"Session {session_id}", session_id=session_id
    )
    for _ in range(count):
        session.tape.append_event(
            "trace.tool_call",
            {"tool_name": tool, "status": "invalid_arguments", "is_error": True},
        )


def _cluster(hits: int, sessions: int = 2, **overrides: Any) -> FailureCluster:
    fields: dict[str, Any] = dict(
        cluster_id=cluster_id(SIGNATURE),
        failure_kind=FailureKind.TOOL_SCHEMA_FIGHT,
        tool_name="edit_file",
        signature=SIGNATURE,
        hit_count=hits,
        session_ids=[f"s{index}" for index in range(sessions)],
        sample_entry_ids=[("s0", 1)],
    )
    return FailureCluster(**{**fields, **overrides})


async def _cluster_failures(
    store: FileTapeStore,
    feedback_store: FileFeedbackStore | None = None,
    **kwargs: Any,
) -> list[FailureCluster]:
    query = SessionQuery(store.sessions_dir)
    return await Distiller().cluster_failures(query, feedback_store, **kwargs)


async def test_isolated_failures_never_trigger_proposals(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    _schema_errors(store, tmp_path, "solo", 3)
    _schema_errors(store, tmp_path, "a", 1, tool="read_file")
    _schema_errors(store, tmp_path, "b", 1, tool="read_file")

    clusters = await _cluster_failures(store)
    schema = {
        cluster.tool_name: cluster
        for cluster in clusters
        if cluster.failure_kind is FailureKind.TOOL_SCHEMA_FIGHT
    }
    stall = [c for c in clusters if c.failure_kind is FailureKind.REPEAT_TOOL_STALL]
    assert [c.session_ids for c in stall] == [["solo"]]
    assert schema["edit_file"].hit_count == 3
    assert schema["edit_file"].session_ids == ["solo"]
    assert schema["read_file"].hit_count == 2
    assert len(schema["read_file"].session_ids) == 2
    assert schema["edit_file"].signature == SIGNATURE
    assert schema["edit_file"].sample_entry_ids == [
        ("solo", 1),
        ("solo", 2),
        ("solo", 3),
    ]
    assert await Distiller().distill(clusters) == []


async def test_cross_session_threshold_yields_draft_with_regression_case(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    _schema_errors(store, tmp_path, "s1", 2)
    _schema_errors(store, tmp_path, "s2", 1)
    _schema_errors(store, tmp_path, "s3", 1, tool="read_file")

    clusters = await _cluster_failures(store)
    [proposal] = await Distiller().distill(clusters, now=NOW)
    assert proposal.tier is EvolutionTier.TIER1_LESSON
    assert proposal.status is ProposalStatus.DRAFT
    assert proposal.cluster.signature == SIGNATURE
    assert proposal.cluster.hit_count == 3
    assert sorted(proposal.source_session_ids) == ["s1", "s2"]
    assert proposal.regression_case.group == "regression"
    assert proposal.regression_case.id == f"reg-{proposal.cluster.cluster_id[:12]}"
    assert "edit_file" in proposal.regression_case.prompt
    assert "tool_schema_fight" in proposal.regression_case.prompt
    assert proposal.regression_case.tags == ["evolve", "tool_schema_fight", "edit_file"]
    assert (
        proposal.lesson_slug == f"tool-schema-fight-{proposal.cluster.cluster_id[:8]}"
    )
    assert proposal.lesson_fact and proposal.lesson_objective
    assert proposal.created_at is NOW
    assert EvolutionProposal.model_validate_json(proposal.model_dump_json()) == proposal


async def test_explicit_bad_feedback_triggers_single_session_cluster(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    session = store.create(cwd=tmp_path, title="One", session_id="only")
    entry = session.tape.append_user("please fix /Users/alice/secret")
    feedback_store = FileFeedbackStore(tmp_path / "feedback")
    record = await feedback_store.append(
        FeedbackRecord(session_id="only", entry_id=entry.id, rating="bad", note="wrong")
    )
    await feedback_store.append(FeedbackRecord(session_id="only", rating="good"))

    clusters = await _cluster_failures(store, feedback_store)
    [cluster] = clusters
    assert cluster.failure_kind is FailureKind.USER_NEGATIVE_FEEDBACK
    assert cluster.feedback_ids == [record.id]
    assert cluster.hit_count == 1
    assert cluster.session_ids == ["only"]
    assert cluster.sample_entry_ids == [("only", entry.id)]
    distiller = Distiller()
    assert await distiller.distill(clusters, now=NOW) == []
    assert (
        await distiller.distill(clusters, explicit_feedback_ids=["missing"], now=NOW)
        == []
    )
    [proposal] = await distiller.distill(
        clusters, explicit_feedback_ids=[record.id], now=NOW
    )
    assert proposal.cluster.failure_kind is FailureKind.USER_NEGATIVE_FEEDBACK


async def test_feedback_hits_count_each_bad_record(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, title="One", session_id="only")
    store.create(cwd=tmp_path, title="Two", session_id="second")
    feedback_store = FileFeedbackStore(tmp_path / "feedback")
    for session_id in ("only", "only", "second", "missing"):
        await feedback_store.append(FeedbackRecord(session_id=session_id, rating="bad"))

    clusters = await _cluster_failures(store, feedback_store)
    [cluster] = clusters
    assert cluster.hit_count == 3
    assert len(cluster.feedback_ids) == 3
    assert sorted(cluster.session_ids) == ["only", "second"]
    assert cluster.sample_entry_ids == []
    [proposal] = await Distiller().distill(clusters, now=NOW)
    assert proposal.cluster.failure_kind is FailureKind.USER_NEGATIVE_FEEDBACK


async def test_cooldown_blocks_rejected_signature_until_evidence_doubles() -> None:
    def row(status: str, days: int, hits: int, **overrides: Any) -> dict[str, Any]:
        return {
            "signature": SIGNATURE,
            "status": status,
            "hit_count": hits,
            "recorded_at": (NOW - timedelta(days=days)).isoformat(),
            **overrides,
        }

    distiller = Distiller()
    recent_rejection = [row("rejected", 2, 3)]
    assert (
        await distiller.distill(
            [_cluster(3)], existing_ledger=recent_rejection, now=NOW
        )
        == []
    )
    assert (
        await distiller.distill(
            [_cluster(5)], existing_ledger=recent_rejection, now=NOW
        )
        == []
    )
    [doubled] = await distiller.distill(
        [_cluster(6)], existing_ledger=recent_rejection, now=NOW
    )
    assert doubled.cluster.hit_count == 6
    assert await distiller.distill(
        [_cluster(3)], existing_ledger=[row("rejected", 8, 3)], now=NOW
    )
    assert await distiller.distill(
        [_cluster(3)], existing_ledger=[row("promoted", 0, 3)], now=NOW
    )
    assert await distiller.distill(
        [_cluster(3)],
        existing_ledger=[row("rejected", 0, 99, signature="other")],
        now=NOW,
    )
    assert await distiller.distill(
        [_cluster(3)],
        existing_ledger=[row("rejected", 0, 99, recorded_at="garbage")],
        now=NOW,
    )
    assert (
        await distiller.distill(
            [_cluster(3)],
            existing_ledger=[
                row("rejected", 1, 3, recorded_at=NOW - timedelta(days=1))
            ],
            now=NOW,
        )
        == []
    )
    assert (
        await distiller.distill(
            [_cluster(3)],
            existing_ledger=[row("rejected", 1, 3, recorded_at=1_700_000_000)],
            now=NOW,
        )
        != []
    )
    blocked = [
        row("rolled_back", 1, 3),
        {
            "signature": SIGNATURE,
            "status": ProposalStatus.REJECTED,
            "hit_count": 4,
            "created_at": (NOW - timedelta(days=1)).isoformat(),
        },
    ]
    assert (
        await distiller.distill([_cluster(5)], existing_ledger=blocked, now=NOW) == []
    )
    [unblocked] = await distiller.distill(
        [_cluster(8)], existing_ledger=blocked, now=NOW
    )
    assert unblocked.cluster.hit_count == 8


async def test_max_proposals_per_run_keeps_leading_clusters() -> None:
    config = DistillerConfig(max_proposals_per_run=1)
    proposals = await Distiller(config).distill([_cluster(9), _cluster(3)], now=NOW)
    assert [proposal.cluster.hit_count for proposal in proposals] == [9]


async def test_since_window_filters_stale_sessions(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    _schema_errors(store, tmp_path, "s1", 3)
    now = datetime.now(UTC)
    assert await _cluster_failures(store, since=now + timedelta(days=1)) == []
    clusters = await _cluster_failures(store, since=now - timedelta(days=1))
    schema = [c for c in clusters if c.failure_kind is FailureKind.TOOL_SCHEMA_FIGHT]
    assert [cluster.session_ids for cluster in schema] == [["s1"]]


async def test_empty_index_and_missing_feedback_store_yield_no_clusters(
    tmp_path: Path,
) -> None:
    query = SessionQuery(tmp_path / "sessions")
    assert await Distiller().cluster_failures(query) == []


def test_cluster_signature_and_id_are_deterministic() -> None:
    tag = FailureTag(
        kind=FailureKind.SANDBOX_DENIED, confidence=1.0, rule="r", tool_name="sh"
    )
    assert cluster_signature(tag) == "sandbox_denied:sh:r"
    assert (
        cluster_signature(tag.model_copy(update={"tool_name": None}))
        == "sandbox_denied:*:r"
    )
    assert cluster_id(SIGNATURE) == cluster_id(SIGNATURE)
    assert len(cluster_id(SIGNATURE)) == 16


def test_sanitize_text_redacts_secrets_and_home_paths() -> None:
    text = (
        "Authorization: Bearer tok123456789 api_key=abc /Users/alice/secret /home/bob/x"
    )
    assert sanitize_text(text) == (
        "Authorization: Bearer [REDACTED] api_key=[REDACTED] ~/secret ~/x"
    )


def test_sanitize_patches_redacts_content_and_keeps_metadata() -> None:
    patch = FilePatch(
        rel_path=".sake/skills/x/SKILL.md",
        operation="create",
        content="key=api_key=abc at /Users/alice/f",
        expected_sha256="deadbeef",
    )
    untouched = FilePatch(rel_path=".sake/profiles/p/style.md", operation="delete")
    [clean, kept] = sanitize_patches([patch, untouched])
    assert clean.content == "key=api_key=[REDACTED] at ~/f"
    assert clean.rel_path == patch.rel_path
    assert clean.operation is patch.operation
    assert clean.expected_sha256 == "deadbeef"
    assert kept is untouched


def test_draft_proposal_sanitizes_every_free_text_field() -> None:
    proposal = draft_proposal(
        _cluster(3),
        now=NOW,
        prompt="Fix /Users/alice/secret api_key=leaked",
    )
    assert proposal.regression_case.prompt == "Fix ~/secret api_key=[REDACTED]"
    assert proposal.title == "Address recurring tool_schema_fight on edit_file"
    assert (
        proposal.rationale
        == f"3 hits across 2 sessions share failure signature {SIGNATURE}."
    )
    assert proposal.lesson_objective == "Avoid tool_schema_fight on edit_file"
    assert SIGNATURE in proposal.lesson_fact
    assert proposal.lesson_tags == ["evolve", "tool_schema_fight", "edit_file"]
    assert proposal.patches == []
    assert build_regression_case(_cluster(3, cluster_id="abcdef0123456789")).prompt == (
        "Complete a task using tool `edit_file` without triggering tool_schema_fight "
        f"({SIGNATURE})."
    )
    assert build_regression_case(_cluster(3, tool_name=None)).tags == [
        "evolve",
        "tool_schema_fight",
    ]


@pytest.mark.parametrize(
    ("tier", "rel_path"),
    [
        (EvolutionTier.TIER3_CODE_PR, ".sake/extensions/evil.py"),
        (EvolutionTier.TIER3_CODE_PR, "src/sake/../pyproject.toml"),
        (EvolutionTier.TIER3_CODE_PR, "tests/test_x.py"),
        (EvolutionTier.TIER1_SKILL, "../.sake/skills/x/SKILL.md"),
        (EvolutionTier.TIER1_SKILL, "/abs/.sake/skills/x/SKILL.md"),
        (EvolutionTier.TIER1_SKILL, "C:/abs/SKILL.md"),
        (EvolutionTier.TIER1_SKILL, "~/.sake/skills/x/SKILL.md"),
        (EvolutionTier.TIER1_SKILL, ".sake/skills\\x\\SKILL.md"),
        (EvolutionTier.TIER1_SKILL, "./.sake/skills/x/SKILL.md"),
        (EvolutionTier.TIER1_SKILL, ".sake/skills/x/notes.md"),
        (EvolutionTier.TIER1_PROMPT_PACK, ".sake/extensions/x.py"),
        (EvolutionTier.TIER1_PROMPT_PACK, ".sake/profiles/default/soul.md"),
        (EvolutionTier.TIER1_LESSON, ".sake/skills/x/SKILL.md"),
    ],
)
def test_validate_candidate_rejects_tier_2_and_cross_tier_paths(
    tier: EvolutionTier, rel_path: str
) -> None:
    with pytest.raises(CandidateError):
        validate_candidate(tier, [FilePatch(rel_path=rel_path, operation="update")])


def test_validate_candidate_accepts_owned_paths_and_d1_has_no_tier_2() -> None:
    validate_candidate(
        EvolutionTier.TIER1_SKILL,
        [
            FilePatch(
                rel_path=".sake/skills/x/SKILL.md", operation="create", content="x"
            )
        ],
    )
    validate_candidate(
        EvolutionTier.TIER1_PROMPT_PACK,
        [
            FilePatch(
                rel_path=".sake/profiles/default/workflow.md", operation="create"
            ),
            FilePatch(rel_path=".sake/profiles/default/style.md", operation="delete"),
        ],
    )
    validate_candidate(
        EvolutionTier.TIER3_CODE_PR,
        [FilePatch(rel_path="src/sake/evolve/x.py", operation="delete")],
    )
    validate_candidate(EvolutionTier.TIER1_LESSON, [], lesson_fact="fact")
    with pytest.raises(ValueError):
        EvolutionTier("tier2_extension")


def test_validate_candidate_enforces_artifact_budget() -> None:
    big = "x" * 11
    with pytest.raises(CandidateError):
        validate_candidate(
            EvolutionTier.TIER1_LESSON, [], lesson_fact=big, max_artifact_chars=10
        )
    with pytest.raises(CandidateError):
        validate_candidate(
            EvolutionTier.TIER1_SKILL,
            [
                FilePatch(
                    rel_path=".sake/skills/x/SKILL.md", operation="create", content=big
                )
            ],
            max_artifact_chars=10,
        )
    validate_candidate(
        EvolutionTier.TIER1_LESSON, [], lesson_fact=big, max_artifact_chars=11
    )
    with pytest.raises(CandidateError):
        draft_proposal(_cluster(3), now=NOW, max_artifact_chars=10)


def test_evolve_dtos_round_trip_through_json() -> None:
    cluster = _cluster(3)
    verdict = GateVerdict(
        proposal_id="p",
        passed=True,
        checked_at=NOW,
        checks=[GateCheckResult(name="golden", passed=True)],
        baseline_pass_rate=0.0,
        candidate_pass_rate=1.0,
    )
    promotion = PromotionResult(
        revision_id="r",
        proposal_id="p",
        tier=EvolutionTier.TIER1_LESSON,
        status=ProposalStatus.PROMOTED,
    )
    drift = DriftAlert(
        revision_id="r",
        proposal_id="p",
        profile=None,
        model=None,
        failure_kind=FailureKind.TOOL_SCHEMA_FIGHT,
        sample_sessions=6,
        baseline_rate=0.1,
        current_rate=0.5,
        recommended_action="warn_rollback",
    )
    for model in (cluster, verdict, promotion, drift, draft_proposal(cluster, now=NOW)):
        dumped = model.model_dump(mode="json")
        assert "\x1b[" not in json.dumps(dumped)
        assert type(model).model_validate(dumped) == model
    assert FailureCluster.model_validate_json(
        cluster.model_dump_json()
    ).sample_entry_ids == [("s0", 1)]
