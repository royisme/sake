"""Candidate drafting, D1 path validation, and secret sanitization for evolution."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import PurePosixPath
from uuid import uuid4

from sake.eval.models import EvalCase
from sake.evolve.models import (
    EvolutionProposal,
    EvolutionTier,
    FailureCluster,
    FilePatch,
)
from sake.redact import redact_text

DEFAULT_MAX_ARTIFACT_CHARS = 8_000
TIER2_EXTENSION_PREFIX = ".sake/extensions/"
TIER3_SOURCE_PREFIX = "src/sake/"
_SKILL_PATH = re.compile(r"\.sake/skills/[^/]+/SKILL\.md")
_PROMPT_PACK_PATH = re.compile(r"\.sake/profiles/[^/]+/(?:workflow|style)\.md")
_HOME_PATH = re.compile(r"/(?:Users|home)/[^/\s\"']+")
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")


class CandidateError(ValueError):
    """A candidate violates tier path ownership (D1) or the artifact size budget."""


def sanitize_text(text: str) -> str:
    """Redact secrets and replace user home directory paths with ``~``."""
    return _HOME_PATH.sub("~", redact_text(text))


def sanitize_patches(patches: Sequence[FilePatch]) -> list[FilePatch]:
    """Return ``patches`` with secret and home-path sanitized content."""
    return [
        patch
        if patch.content is None
        else patch.model_copy(update={"content": sanitize_text(patch.content)})
        for patch in patches
    ]


def validate_candidate(
    tier: EvolutionTier,
    patches: Sequence[FilePatch],
    *,
    lesson_fact: str | None = None,
    max_artifact_chars: int = DEFAULT_MAX_ARTIFACT_CHARS,
) -> None:
    """Reject path escapes, Tier 2 paths, cross-tier paths, and oversized artifacts."""
    for patch in patches:
        _check_rel_path(patch.rel_path)
        if patch.rel_path.startswith(TIER2_EXTENSION_PREFIX):
            raise CandidateError(
                f"Tier 2 extension generation is deferred: {patch.rel_path}"
            )
        if not _owned_by(tier, patch.rel_path):
            raise CandidateError(f"{tier.value} may not patch {patch.rel_path}")
    sizes = [len(patch.content or "") for patch in patches]
    if lesson_fact is not None:
        sizes.append(len(lesson_fact))
    if any(size > max_artifact_chars for size in sizes):
        raise CandidateError(f"artifact exceeds {max_artifact_chars} characters")


def build_regression_case(
    cluster: FailureCluster, *, prompt: str | None = None
) -> EvalCase:
    """Build the minimal reproducible ``regression`` ``EvalCase`` for ``cluster``."""
    tool = f"tool `{cluster.tool_name}`" if cluster.tool_name else "any tool"
    fallback = (
        f"Complete a task using {tool} without triggering "
        f"{cluster.failure_kind.value} ({cluster.signature})."
    )
    tags = ["evolve", cluster.failure_kind.value]
    if cluster.tool_name:
        tags.append(cluster.tool_name)
    return EvalCase(
        id=f"reg-{cluster.cluster_id[:12]}",
        group="regression",
        prompt=sanitize_text(prompt or fallback),
        tags=tags,
    )


def draft_proposal(
    cluster: FailureCluster,
    *,
    now: datetime,
    prompt: str | None = None,
    max_artifact_chars: int = DEFAULT_MAX_ARTIFACT_CHARS,
) -> EvolutionProposal:
    """Draft a sanitized Tier 1 lesson proposal from ``cluster``."""
    kind = cluster.failure_kind.value
    tool = cluster.tool_name or "any tool"
    sessions = len(set(cluster.session_ids))
    lesson_slug = f"{kind.replace('_', '-')}-{cluster.cluster_id[:8]}"
    lesson_fact = sanitize_text(
        f"{kind} on {tool} recurred {cluster.hit_count} times across {sessions} "
        f"sessions (signature {cluster.signature}); "
        f"sample entries {cluster.sample_entry_ids[:5]}."
    )
    validate_candidate(
        EvolutionTier.TIER1_LESSON,
        (),
        lesson_fact=lesson_fact,
        max_artifact_chars=max_artifact_chars,
    )
    lesson_tags = ["evolve", kind]
    if cluster.tool_name:
        lesson_tags.append(cluster.tool_name)
    return EvolutionProposal(
        id=f"prop-{uuid4().hex}",
        created_at=now,
        tier=EvolutionTier.TIER1_LESSON,
        cluster=cluster,
        title=sanitize_text(f"Address recurring {kind} on {tool}"),
        rationale=sanitize_text(
            f"{cluster.hit_count} hits across {sessions} sessions share failure "
            f"signature {cluster.signature}."
        ),
        regression_case=build_regression_case(cluster, prompt=prompt),
        lesson_slug=lesson_slug,
        lesson_objective=sanitize_text(f"Avoid {kind} on {tool}"),
        lesson_fact=lesson_fact,
        lesson_tags=lesson_tags,
        source_session_ids=cluster.session_ids,
    )


def _check_rel_path(path: str) -> None:
    normalized = str(PurePosixPath(path))
    if (
        normalized != path
        or path.startswith(("/", "~"))
        or _WINDOWS_DRIVE.match(path)
        or "\\" in path
        or ".." in PurePosixPath(path).parts
    ):
        raise CandidateError(
            f"patch path must be normalized and workspace-relative: {path!r}"
        )


def _owned_by(tier: EvolutionTier, path: str) -> bool:
    if tier is EvolutionTier.TIER3_CODE_PR:
        return path.startswith(TIER3_SOURCE_PREFIX)
    if tier is EvolutionTier.TIER1_SKILL:
        return _SKILL_PATH.fullmatch(path) is not None
    if tier is EvolutionTier.TIER1_PROMPT_PACK:
        return _PROMPT_PACK_PATH.fullmatch(path) is not None
    return False
