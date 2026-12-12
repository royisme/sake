"""C2 — Skill.hidden + visibility filter.

Pure-add ``hidden`` field on ``Skill`` plus two helpers
(``visible_skills`` / ``loadable_skills``) that drive the menu and the
``skill`` tool respectively. Mirrors MiMo's ``hidden: true`` frontmatter
semantics: a hidden skill is excluded from the public menu but still
loadable by name (the compose orchestrator relies on this to brief
subagents).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sake.app.extensions import (
    Skill,
    discover_skills,
    load_skills,
    loadable_skills,
    visible_skills,
)


def _make_skill(name: str, *, hidden: bool = False) -> Skill:
    return Skill(
        name=name,
        description=f"skill {name}",
        path=Path(f"/tmp/{name}/SKILL.md"),
        hidden=hidden,
    )


class TestSkillDataclass:
    def test_default_hidden_is_false(self) -> None:
        skill = Skill(name="x", description="x", path=Path("/x"))
        assert skill.hidden is False


class TestParseHiddenFrontmatter:
    def test_no_frontmatter_hidden_defaults_false(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "plain"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: plain\ndescription: y\n---\nbody",
            encoding="utf-8",
        )
        [skill] = load_skills(tmp_path)
        assert skill.hidden is False

    @pytest.mark.parametrize("value", ["true", "True", "TRUE", "yes", "1"])
    def test_hidden_true_variants(self, tmp_path: Path, value: str) -> None:
        skill_dir = tmp_path / "h"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: h\ndescription: y\nhidden: {value}\n---\nbody",
            encoding="utf-8",
        )
        [skill] = load_skills(tmp_path)
        assert skill.hidden is True

    @pytest.mark.parametrize("value", ["false", "no", "0", "yes-no"])
    def test_other_values_treated_as_not_hidden(
        self, tmp_path: Path, value: str
    ) -> None:
        skill_dir = tmp_path / "n"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: n\ndescription: y\nhidden: {value}\n---\nbody",
            encoding="utf-8",
        )
        [skill] = load_skills(tmp_path)
        assert skill.hidden is False


class TestVisibleSkills:
    def test_non_hidden_skills_always_visible(self) -> None:
        skills = [_make_skill("a"), _make_skill("b")]
        assert visible_skills(skills, active_agent="general") == skills

    def test_hidden_skills_invisible_to_unrelated_agent(self) -> None:
        skills = [
            _make_skill("compose:tdd", hidden=True),
            _make_skill("compose:plan", hidden=True),
            _make_skill("plain"),
        ]
        assert visible_skills(skills, active_agent="general") == [
            _make_skill("plain"),
        ]

    def test_hidden_skills_visible_to_namespaced_agent(self) -> None:
        skills = [
            _make_skill("compose:tdd", hidden=True),
            _make_skill("compose:plan", hidden=True),
            _make_skill("plain"),
        ]
        visible = visible_skills(skills, active_agent="compose")
        names = {s.name for s in visible}
        assert names == {"compose:tdd", "compose:plan", "plain"}

    def test_prefix_match_is_namespaced_not_substring(self) -> None:
        # ``composetool:foo`` must NOT be made visible by agent ``compose``
        # — the prefix rule is ``f"{agent}:"``, not startswith agent.
        skills = [
            _make_skill("composetool:foo", hidden=True),
            _make_skill("composer:bar", hidden=True),
        ]
        assert visible_skills(skills, active_agent="compose") == []

    def test_empty_active_agent_hides_everything_hidden(self) -> None:
        skills = [_make_skill("compose:tdd", hidden=True), _make_skill("plain")]
        assert visible_skills(skills, active_agent="") == [
            _make_skill("plain"),
        ]


class TestLoadableSkills:
    def test_loadable_returns_all_skills_including_hidden(self) -> None:
        skills = [_make_skill("a"), _make_skill("compose:tdd", hidden=True)]
        # Subagent briefed to load a hidden skill still can.
        assert loadable_skills(skills) == skills

    def test_loadable_does_not_mutate_input(self) -> None:
        skills = [_make_skill("a"), _make_skill("compose:tdd", hidden=True)]
        result = loadable_skills(skills)
        assert result is not skills
        assert len(result) == 2


class TestDiscoverSkillsPassesHiddenThrough:
    def test_hidden_field_survives_discover_merge(self, tmp_path: Path) -> None:
        # Build a tiny skills tree so we exercise the full discover path.
        root = tmp_path / "skills"
        (root / "plain").mkdir(parents=True)
        (root / "plain" / "SKILL.md").write_text(
            "---\nname: plain\ndescription: p\n---\nbody",
            encoding="utf-8",
        )
        (root / "compose-tdd").mkdir(parents=True)
        (root / "compose-tdd" / "SKILL.md").write_text(
            "---\nname: compose:tdd\ndescription: hidden\nhidden: true\n---\nbody",
            encoding="utf-8",
        )
        discovered = discover_skills([root], set())
        by_name = {s.name: s for s in discovered}
        assert by_name["plain"].hidden is False
        assert by_name["compose:tdd"].hidden is True
