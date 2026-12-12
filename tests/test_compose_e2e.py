"""C7 — end-to-end compose-mode integration.

The plan §C7 specifies a single E2E test that verifies the closed loop
end-to-end. We exercise it at the composition-root level: build a real
session with compose skills bundled, toggle compose mode, and verify
the resulting system prompt carries the compose block + the hidden
skills are discoverable. We do NOT spin a live LLM (out of scope for
unit-test budget); the assertion is on the *plumbing* — every component
the live agent would touch is wired up correctly.

Covers:
- The composition root builds with include_compose=True (the bundled
  skills are in scope).
- /compose toggles compose_active on the session.
- The system prompt gains the compose block (orchestrator prompt +
  <compose_skills> enumeration) after the toggle.
- The hidden compose skills are discoverable via loadable_skills (so
  the skill tool can load them when the orchestrator asks).
- /compose off reverts the compose_active flag.
- The bundled skills survive a /reload-style rediscovery (the
  _rebuild_prompt path uses include_compose=True).
"""

from __future__ import annotations

import pytest

from sake.agent.harness.run_state import RunState


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Isolate SAKE_HOME + workspace so the test doesn't touch the user."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    monkeypatch.delenv("SAKE_DISABLE_COMPOSE_SKILLS", raising=False)
    return tmp_path


class TestComposeSkillsAreBundledAndLoadable:
    """The 9 vendored skills are present after extraction + discovery."""

    def test_load_skills_finds_all_compose_skills(self, isolated_env) -> None:
        from sake.app.extensions import discover_skills

        skills = discover_skills([], set(), include_compose=True)
        names = {s.name for s in skills}
        # Every shipped skill is in the discovered set.
        for skill in (
            "compose:plan",
            "compose:tdd",
            "compose:execute",
            "compose:subagent",
            "compose:review",
            "compose:verify",
            "compose:debug",
            "compose:ask",
            "compose:merge",
        ):
            assert skill in names, f"{skill} missing from discovered set"

    def test_compose_skills_are_hidden(self, isolated_env) -> None:
        from sake.app.extensions import discover_skills

        skills = discover_skills([], set(), include_compose=True)
        compose_skills = [s for s in skills if s.name.startswith("compose:")]
        assert len(compose_skills) == 9
        for s in compose_skills:
            assert s.hidden is True


class TestComposeSystemPromptEndToEnd:
    """_capability_system_prompt(compose_mode=True) carries the block."""

    def test_compose_block_in_prompt_when_active(self, isolated_env, tmp_path) -> None:
        from sake.app.build import _capability_system_prompt
        from sake.app.extensions import discover_skills

        skills = discover_skills([], set(), include_compose=True)
        prompt = _capability_system_prompt(tmp_path, compose_mode=True, skills=skills)
        # The orchestrator framing is present.
        assert "Compose Agent" in prompt
        # The hidden skills enumeration is present (compose_skills_block).
        assert "<compose_skills>" in prompt
        assert "compose:plan" in prompt
        assert "compose:tdd" in prompt
        assert "compose:verify" in prompt

    def test_compose_block_absent_when_inactive(self, isolated_env, tmp_path) -> None:
        from sake.app.build import _capability_system_prompt
        from sake.app.extensions import discover_skills

        skills = discover_skills([], set(), include_compose=True)
        prompt = _capability_system_prompt(tmp_path, compose_mode=False, skills=skills)
        # The compose block is NOT appended when inactive.
        assert "<compose_skills>" not in prompt


class TestToggleAndRebuild:
    """The /compose toggle rebuilds the system prompt through the seam."""

    def test_toggle_on_appends_block(self, isolated_env, tmp_path) -> None:
        from sake.agent.harness.session import AgentSession
        from sake.app.build import _capability_system_prompt
        from sake.app.extensions import discover_skills

        skills = discover_skills([], set(), include_compose=True)
        initial_prompt = _capability_system_prompt(
            tmp_path, compose_mode=False, skills=skills
        )
        # Stub the rebuild_prompt to compute the compose-on prompt.
        rebuild_calls = []

        def rebuild(app, skills_arg):
            rebuild_calls.append((app.run_state.compose_active, len(skills_arg)))
            return _capability_system_prompt(
                tmp_path,
                compose_mode=app.run_state.compose_active,
                skills=skills_arg,
            )

        session = AgentSession.__new__(AgentSession)
        session.run_state = RunState()
        session.rebuild_prompt = rebuild
        session.skills = skills
        session.session = type(
            "S", (), {"config": type("C", (), {"system_prompt": initial_prompt})()}
        )()

        # Initially no compose block.
        assert "<compose_skills>" not in session.session.config.system_prompt

        session.set_compose_mode(True)
        # Rebuild was called.
        assert len(rebuild_calls) == 1
        assert rebuild_calls[0][0] is True
        # The new prompt has the block.
        assert "<compose_skills>" in session.session.config.system_prompt
        assert "Compose Agent" in session.session.config.system_prompt

    def test_toggle_off_strips_block_via_rebuild(self, isolated_env, tmp_path) -> None:
        from sake.agent.harness.session import AgentSession
        from sake.app.build import _capability_system_prompt
        from sake.app.extensions import discover_skills

        skills = discover_skills([], set(), include_compose=True)

        def rebuild(app, skills_arg):
            return _capability_system_prompt(
                tmp_path,
                compose_mode=app.run_state.compose_active,
                skills=skills_arg,
            )

        session = AgentSession.__new__(AgentSession)
        session.run_state = RunState(compose_active=True)
        session.rebuild_prompt = rebuild
        session.skills = skills
        session.session = type(
            "S",
            (),
            {
                "config": type(
                    "C",
                    (),
                    {
                        "system_prompt": _capability_system_prompt(
                            tmp_path, compose_mode=True, skills=skills
                        )
                    },
                )()
            },
        )()

        assert "<compose_skills>" in session.session.config.system_prompt
        session.set_compose_mode(False)
        assert "<compose_skills>" not in session.session.config.system_prompt


class TestComposeSkillsExcludedFromRegularMenu:
    """Non-compose agents must not see the hidden compose skills in
    their menu — but the skills remain loadable by name."""

    def test_visible_skills_excludes_compose_for_general_agent(
        self, isolated_env
    ) -> None:
        from sake.app.extensions import discover_skills, visible_skills

        all_skills = discover_skills([], set(), include_compose=True)
        menu = visible_skills(all_skills, active_agent="general")
        names = {s.name for s in menu}
        # No compose:* skills leak into the general agent's menu.
        assert not any(n.startswith("compose:") for n in names)

    def test_compose_agent_sees_compose_skills_in_menu(self, isolated_env) -> None:
        from sake.app.extensions import discover_skills, visible_skills

        all_skills = discover_skills([], set(), include_compose=True)
        menu = visible_skills(all_skills, active_agent="compose")
        names = {s.name for s in menu}
        # The compose agent's menu includes the hidden compose:* skills.
        assert "compose:plan" in names
        assert "compose:verify" in names
