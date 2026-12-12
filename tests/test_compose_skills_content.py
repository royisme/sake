"""C5 — vendored compose skill markdowns.

Locks the load-bearing behavioural clauses in each shipped skill so a
future edit can't silently drop them. Mirrors MiMo's
``packages/opencode/test/skill/compose-review.test.ts`` pattern.

The 9 skills shipped: plan, tdd, execute, subagent, review, verify,
debug, ask, merge.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sake.app.extensions import load_skills
from sake.capability.compose_extract import extract_compose_bundle


@pytest.fixture(scope="module")
def extracted_root(tmp_path_factory) -> Path:
    """Extract the bundle once and reuse for every assertion."""
    import os

    data = tmp_path_factory.mktemp("home")
    # Set SAKE_HOME for this module, then restore the prior value on teardown
    # so it does not leak into other test modules (which may set their own).
    prior = os.environ.get("SAKE_HOME")
    os.environ["SAKE_HOME"] = str(data)
    root = extract_compose_bundle(version="c5-content-test")
    yield root
    if prior is None:
        os.environ.pop("SAKE_HOME", None)
    else:
        os.environ["SAKE_HOME"] = prior


def _read(extracted_root: Path, skill: str) -> str:
    return (extracted_root / skill / "SKILL.md").read_text(encoding="utf-8")


class TestSkillsPresent:
    """Every shipped skill exists and parses through load_skills."""

    @pytest.mark.parametrize(
        "skill",
        [
            "plan",
            "tdd",
            "execute",
            "subagent",
            "review",
            "verify",
            "debug",
            "ask",
            "merge",
        ],
    )
    def test_skill_file_exists(self, extracted_root, skill: str) -> None:
        manifest = extracted_root / skill / "SKILL.md"
        assert manifest.is_file(), f"{skill}/SKILL.md missing"

    def test_load_skills_finds_all_nine(self, extracted_root) -> None:
        skills = load_skills(extracted_root)
        names = {s.name for s in skills}
        expected = {
            "compose:plan",
            "compose:tdd",
            "compose:execute",
            "compose:subagent",
            "compose:review",
            "compose:verify",
            "compose:debug",
            "compose:ask",
            "compose:merge",
        }
        assert expected <= names

    def test_all_marked_hidden(self, extracted_root) -> None:
        skills = load_skills(extracted_root)
        compose_skills = [s for s in skills if s.name.startswith("compose:")]
        assert len(compose_skills) >= 9
        for s in compose_skills:
            assert s.hidden is True, f"{s.name} must be hidden"


class TestLoadBearingClauses:
    """Each skill's anchor clause must survive future edits."""

    def test_tdd_no_production_code_without_failing_test(self, extracted_root) -> None:
        # TDD's value collapses if this clause goes soft.
        text = _read(extracted_root, "tdd")
        assert "NO PRODUCTION CODE WITHOUT A FAILING TEST FIRST" in text

    def test_verify_no_completion_without_evidence(self, extracted_root) -> None:
        text = _read(extracted_root, "verify")
        assert "NO COMPLETION CLAIMS WITHOUT FRESH VERIFICATION EVIDENCE" in text

    def test_review_phase_two_downgrade_only(self, extracted_root) -> None:
        # The downgrade-only rule prevents reviewers from re-litigating
        # the spec under cover of style.
        text = _read(extracted_root, "review")
        assert "downgrade-only" in text.lower()

    def test_review_two_phase_structure(self, extracted_root) -> None:
        text = _read(extracted_root, "review")
        assert "Phase 1" in text or "phase 1" in text
        assert "Phase 2" in text or "phase 2" in text

    def test_ask_routes_through_tool(self, extracted_root) -> None:
        # The whole point: never stop the loop with a natural-language
        # question — the harness will hang.
        text = _read(extracted_root, "ask")
        assert "ask" in text.lower()
        assert "hang" in text.lower() or "stop the loop" in text.lower()

    def test_plan_uses_claim_anchors(self, extracted_root) -> None:
        # Numbered claims `[Sn]` are how the reviewer traces coverage.
        text = _read(extracted_root, "plan")
        assert "[S1]" in text or "[Sn]" in text

    def test_subagent_briefs_must_pass_skill_names(self, extracted_root) -> None:
        # Subagents can't discover hidden skills; the brief must
        # explicitly name them.
        text = _read(extracted_root, "subagent")
        assert "fresh" in text.lower()  # fresh-context value prop
        # Brief mentions passing skill name explicitly.
        assert "skill" in text.lower()

    def test_debug_systematic_not_guess(self, extracted_root) -> None:
        text = _read(extracted_root, "debug")
        assert "Reproduce" in text or "reproduce" in text
        assert "hypothesis" in text.lower() or "Hypothesis" in text
        assert "root" in text.lower()

    def test_merge_cites_verify_evidence(self, extracted_root) -> None:
        text = _read(extracted_root, "merge")
        assert "verify" in text.lower()
        # Don't merge with red gate.
        assert "red" in text.lower() or "fail" in text.lower()

    def test_execute_minimal_diff_discipline(self, extracted_root) -> None:
        text = _read(extracted_root, "execute")
        assert "minimal" in text.lower()
        assert "scope creep" in text.lower() or "drive-by" in text.lower()
