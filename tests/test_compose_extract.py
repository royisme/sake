"""C4 — bundled compose skills extractor + discover_skills integration.

Exercises:
- ``extract_compose_bundle`` idempotence (marker short-circuit).
- Versioned extraction directory.
- ``SAKE_DISABLE_COMPOSE_SKILLS`` env switch.
- ``discover_skills(..., include_compose=True)`` prepends the compose
  root so user/workspace skills override on name conflict.
- Empty bundle (the C5-not-yet-landed case) extracts cleanly to an
  empty dir — discovery finds nothing there, no error.
"""

from __future__ import annotations

import pytest

from sake.app.extensions import discover_skills
from sake.capability.compose_extract import (
    compose_bundle_disabled,
    extract_compose_bundle,
)


@pytest.fixture
def isolated_data(monkeypatch, tmp_path):
    """Point SAKE_HOME at a tmp dir so tests don't touch the user's."""
    data = tmp_path / "home"
    data.mkdir()
    monkeypatch.setenv("SAKE_HOME", str(data))
    return data


class TestExtractIdempotence:
    def test_first_call_extracts_and_creates_marker(self, isolated_data) -> None:
        root = extract_compose_bundle(version="1.0.0")
        assert root.exists()
        assert (root / ".extracted").exists()
        # The version subdir is under ~/.sake/compose/<version>.
        assert "compose" in str(root)
        assert root.name == "1.0.0"

    def test_second_call_short_circuits_via_marker(self, isolated_data) -> None:
        first = extract_compose_bundle(version="2.0.0")
        marker_mtime = (first / ".extracted").stat().st_mtime
        # Second call must not re-extract.
        second = extract_compose_bundle(version="2.0.0")
        assert second == first
        assert (first / ".extracted").stat().st_mtime == marker_mtime


class TestVersioning:
    def test_version_bump_creates_fresh_dir(self, isolated_data) -> None:
        v1 = extract_compose_bundle(version="1.0.0")
        v2 = extract_compose_bundle(version="1.0.1")
        assert v1 != v2
        assert v1.exists()
        assert v2.exists()


class TestDisableSwitch:
    @pytest.mark.parametrize("val", ["1", "true", "TRUE", "yes"])
    def test_disabled_recognises_truthy_values(self, monkeypatch, val: str) -> None:
        monkeypatch.setenv("SAKE_DISABLE_COMPOSE_SKILLS", val)
        assert compose_bundle_disabled() is True

    @pytest.mark.parametrize("val", ["", "0", "false", "no"])
    def test_other_values_treated_as_enabled(self, monkeypatch, val: str) -> None:
        monkeypatch.setenv("SAKE_DISABLE_COMPOSE_SKILLS", val)
        assert compose_bundle_disabled() is False

    def test_unset_env_is_enabled(self, monkeypatch) -> None:
        monkeypatch.delenv("SAKE_DISABLE_COMPOSE_SKILLS", raising=False)
        assert compose_bundle_disabled() is False


class TestDiscoverSkillsIntegration:
    def test_include_compose_prepends_compose_root(
        self, isolated_data, tmp_path
    ) -> None:
        # Even with no bundled skills (C5 not landed), the call must
        # not raise. The compose root is created; discovery finds
        # nothing there but the rest of the roots still work.
        user_root = tmp_path / "user"
        (user_root / "plain").mkdir(parents=True)
        (user_root / "plain" / "SKILL.md").write_text(
            "---\nname: plain\ndescription: p\n---\nbody",
            encoding="utf-8",
        )
        skills = discover_skills([user_root], set(), include_compose=True)
        names = {s.name for s in skills}
        assert "plain" in names

    def test_user_skill_overrides_bundle_on_name_conflict(
        self, isolated_data, tmp_path
    ) -> None:
        # Synthesize a bundled skill by writing into the extracted
        # compose root directly, then a same-named user skill, and
        # verify the user one wins.
        compose_root = extract_compose_bundle(version="test-override")
        (compose_root / "shared").mkdir(exist_ok=True)
        (compose_root / "shared" / "SKILL.md").write_text(
            "---\nname: shared\ndescription: bundled\n---\nbundled body",
            encoding="utf-8",
        )

        user_root = tmp_path / "user"
        (user_root / "shared").mkdir(parents=True)
        (user_root / "shared" / "SKILL.md").write_text(
            "---\nname: shared\ndescription: user-overridden\n---\nuser body",
            encoding="utf-8",
        )

        # Drop the marker so extraction re-runs and picks up our
        # synthesized file. (extract_compose_bundle is idempotent; we
        # wrote into an already-extracted dir, so no re-extract needed
        # — but discovery calls extract_compose_bundle() internally.)
        skills = discover_skills([user_root], set(), include_compose=True)
        shared = next(s for s in skills if s.name == "shared")
        # User root wins (it's later in the scan order).
        assert shared.description == "user-overridden"

    def test_disable_env_skips_compose_layer(
        self, monkeypatch, isolated_data, tmp_path
    ) -> None:
        monkeypatch.setenv("SAKE_DISABLE_COMPOSE_SKILLS", "1")
        user_root = tmp_path / "user"
        (user_root / "plain").mkdir(parents=True)
        (user_root / "plain" / "SKILL.md").write_text(
            "---\nname: plain\ndescription: p\n---\nbody",
            encoding="utf-8",
        )
        skills = discover_skills([user_root], set(), include_compose=True)
        # Only the user skill; compose layer skipped.
        assert {s.name for s in skills} == {"plain"}


class TestEmptyBundleHandlesGracefully:
    def test_empty_bundle_extracts_marker_only(self, isolated_data) -> None:
        # C5 hasn't shipped any skills yet — extraction still succeeds
        # and returns a valid (empty) root.
        root = extract_compose_bundle(version="empty-test")
        assert root.exists()
        assert (root / ".extracted").exists()
