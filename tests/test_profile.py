"""Tests for sake.profile — AgentProfile, ProfileRegistry, build_app_runtime seam."""

from pathlib import Path

import pytest

from sake.profile import AgentProfile, ProfileRegistry

# ---------------------------------------------------------------------------
# AgentProfile.from_dir — unchanged server semantics
# ---------------------------------------------------------------------------


def test_agent_profile_from_dir_name_is_dirname(tmp_path: Path) -> None:
    """from_dir sets name = resolved dir name, no overrides."""
    ws = tmp_path / "myworkspace"
    ws.mkdir()
    p = AgentProfile.from_dir(ws)
    assert p.name == "myworkspace"
    assert p.workspace == ws.resolve()
    assert p.dir is None
    assert p.tools is None
    assert p.model is None
    assert p.role_models is None


def test_agent_profile_from_dir_accepts_string(tmp_path: Path) -> None:
    """from_dir accepts a str path."""
    ws = tmp_path / "ws"
    ws.mkdir()
    p = AgentProfile.from_dir(str(ws))
    assert p.name == "ws"


def test_agent_profile_from_dir_resolves_symlink(tmp_path: Path) -> None:
    """from_dir resolves the path so name reflects the real dir name."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    p = AgentProfile.from_dir(link)
    # resolved name is "real" (symlink target)
    assert p.name == "real"


# ---------------------------------------------------------------------------
# ProfileRegistry.discover — built-in + workspace discovery
# ---------------------------------------------------------------------------


def test_profile_registry_discovers_builtin_coding(tmp_path: Path) -> None:
    """discover always includes synthetic coding profile."""
    registry = ProfileRegistry.discover(tmp_path)
    assert "coding" in registry.names()
    coding = registry.get("coding")
    assert coding.dir is None
    assert coding.tools is None
    assert coding.model is None


def test_profile_registry_discovers_builtin_reviewer(tmp_path: Path) -> None:
    """discover includes the packaged reviewer profile."""
    registry = ProfileRegistry.discover(tmp_path)
    assert "reviewer" in registry.names()
    reviewer = registry.get("reviewer")
    assert reviewer.tools == frozenset({"read"})
    assert reviewer.dir is not None
    assert (reviewer.dir / "soul.md").exists()


def test_profile_registry_names_sorted(tmp_path: Path) -> None:
    """names() returns a sorted list."""
    registry = ProfileRegistry.discover(tmp_path)
    names = registry.names()
    assert names == sorted(names)


def test_profile_registry_get_unknown_raises_key_error(tmp_path: Path) -> None:
    registry = ProfileRegistry.discover(tmp_path)
    with pytest.raises(KeyError, match="unknown profile"):
        registry.get("does_not_exist")


# ---------------------------------------------------------------------------
# ProfileRegistry — workspace profile with profile.toml
# ---------------------------------------------------------------------------


def test_profile_registry_discovers_workspace_profile(tmp_path: Path) -> None:
    """A .sake/profiles/<name>/ directory is discovered as a profile."""
    profile_dir = tmp_path / ".sake" / "profiles" / "foo"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.toml").write_text(
        'tools = ["read", "bash"]\nmodel = "test-model"\n'
        '[role_models]\nthinking = "test-think"\n',
        encoding="utf-8",
    )

    registry = ProfileRegistry.discover(tmp_path)
    assert "foo" in registry.names()
    foo = registry.get("foo")
    assert foo.tools == frozenset({"read", "bash"})
    assert foo.model == "test-model"
    assert foo.role_models == {"thinking": "test-think"}
    assert foo.dir == profile_dir


def test_profile_registry_workspace_wins_over_builtin(tmp_path: Path) -> None:
    """A workspace profile named 'reviewer' wins over the packaged built-in."""
    profile_dir = tmp_path / ".sake" / "profiles" / "reviewer"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.toml").write_text(
        'tools = ["read", "write"]\n', encoding="utf-8"
    )
    (profile_dir / "soul.md").write_text("workspace reviewer", encoding="utf-8")

    registry = ProfileRegistry.discover(tmp_path)
    ws_reviewer = registry.get("reviewer")
    assert ws_reviewer.tools == frozenset({"read", "write"})
    assert ws_reviewer.dir == profile_dir


def test_profile_registry_missing_toml_no_overrides(tmp_path: Path) -> None:
    """A profile dir with no profile.toml produces no overrides."""
    profile_dir = tmp_path / ".sake" / "profiles" / "bare"
    profile_dir.mkdir(parents=True)

    registry = ProfileRegistry.discover(tmp_path)
    bare = registry.get("bare")
    assert bare.tools is None
    assert bare.model is None
    assert bare.role_models is None
    assert bare.dir == profile_dir


def test_profile_registry_empty_toml_no_overrides(tmp_path: Path) -> None:
    """An empty profile.toml produces no overrides."""
    profile_dir = tmp_path / ".sake" / "profiles" / "empty"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.toml").write_text("", encoding="utf-8")

    registry = ProfileRegistry.discover(tmp_path)
    p = registry.get("empty")
    assert p.tools is None
    assert p.model is None
    assert p.role_models is None


# ---------------------------------------------------------------------------
# build_app_runtime seam — profile=None is behavior-unchanged
# ---------------------------------------------------------------------------


def test_build_default_profile_none_tool_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """profile=None produces the same tool names as calling without profile."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")

    baseline = build_app_runtime(tmp_path, store=store)
    profile_none = build_app_runtime(tmp_path, store=store, profile=None)

    assert set(baseline.session.tools.names()) == set(
        profile_none.session.tools.names()
    )


# ---------------------------------------------------------------------------
# build_app_runtime seam — reviewer profile filters tools + injects prompt
# ---------------------------------------------------------------------------


def test_build_reviewer_profile_tool_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reviewer profile: only 'read' allowed; write/edit/bash/subagent/task excluded."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    registry = ProfileRegistry.discover(tmp_path)
    reviewer = registry.get("reviewer")

    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=reviewer,
    )
    tool_names = set(session.session.tools.names())

    assert "read" in tool_names
    assert "write" not in tool_names
    assert "edit" not in tool_names
    assert "bash" not in tool_names
    assert "subagent" not in tool_names
    assert "task" not in tool_names


def test_build_reviewer_profile_reload_keeps_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A /reload rebuild reproduces the filtered set — no excluded tool returns.

    Regression: the reload path filtered only the core registry, re-granting
    skill/extension tools after the filter.
    """
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    registry = ProfileRegistry.discover(tmp_path)
    reviewer = registry.get("reviewer")

    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=reviewer,
    )
    rebuilt = set(session.build_registry(session).names())

    assert "read" in rebuilt
    for excluded in ("write", "edit", "bash", "skill", "subagent", "task"):
        assert excluded not in rebuilt


def test_build_reviewer_profile_system_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reviewer profile: system prompt contains text from reviewer soul.md."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    registry = ProfileRegistry.discover(tmp_path)
    reviewer = registry.get("reviewer")

    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=reviewer,
    )
    prompt = session.session.config.system_prompt
    # The reviewer soul.md contains "code reviewer" and "NEVER edits"
    assert "reviewer" in prompt.lower() or "review" in prompt.lower()
    assert "NEVER" in prompt


def test_build_reviewer_profile_no_skill_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reviewer profile with tools=['read']: skill tool is also excluded."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    registry = ProfileRegistry.discover(tmp_path)
    reviewer = registry.get("reviewer")

    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=reviewer,
    )
    # skill is not in the reviewer allow-list
    assert "skill" not in session.session.tools.names()


# ---------------------------------------------------------------------------
# build_app_runtime seam — model/role_models override
# ---------------------------------------------------------------------------


def test_build_profile_model_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """profile.model overrides the prefs-derived model on the session."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    custom_profile = AgentProfile(
        name="custom",
        workspace=tmp_path,
        model="custom-model-override",
    )
    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=custom_profile,
    )
    assert session.model == "custom-model-override"


def test_build_profile_role_models_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """profile.role_models overrides the prefs-derived role_models on the session."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    custom_profile = AgentProfile(
        name="custom",
        workspace=tmp_path,
        role_models={"thinking": "custom-think"},
    )
    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=custom_profile,
    )
    assert session.role_models == {"thinking": "custom-think"}


# ---------------------------------------------------------------------------
# disabled_skills — profile.toml parsing
# ---------------------------------------------------------------------------


def test_disabled_skills_parsed_from_profile_toml(tmp_path: Path) -> None:
    """disabled_skills list in profile.toml is parsed into a frozenset."""
    profile_dir = tmp_path / ".sake" / "profiles" / "restricted"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.toml").write_text(
        'disabled_skills = ["someskill", "otherskill"]\n',
        encoding="utf-8",
    )

    registry = ProfileRegistry.discover(tmp_path)
    p = registry.get("restricted")
    assert p.disabled_skills == frozenset({"someskill", "otherskill"})


def test_disabled_skills_missing_from_profile_toml_is_none(tmp_path: Path) -> None:
    """A profile.toml without disabled_skills leaves the field as None."""
    profile_dir = tmp_path / ".sake" / "profiles" / "nodisable"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.toml").write_text(
        'tools = ["read"]\n',
        encoding="utf-8",
    )

    registry = ProfileRegistry.discover(tmp_path)
    p = registry.get("nodisable")
    assert p.disabled_skills is None


def test_disabled_skills_no_toml_is_none(tmp_path: Path) -> None:
    """A profile dir with no profile.toml has disabled_skills=None."""
    profile_dir = tmp_path / ".sake" / "profiles" / "notoml"
    profile_dir.mkdir(parents=True)

    registry = ProfileRegistry.discover(tmp_path)
    p = registry.get("notoml")
    assert p.disabled_skills is None


def test_agent_profile_from_dir_disabled_skills_is_none(tmp_path: Path) -> None:
    """AgentProfile.from_dir always has disabled_skills=None."""
    ws = tmp_path / "ws"
    ws.mkdir()
    p = AgentProfile.from_dir(ws)
    assert p.disabled_skills is None


# ---------------------------------------------------------------------------
# disabled_skills — build seam: profile disables union with prefs
# ---------------------------------------------------------------------------


def test_build_profile_disabled_skills_excludes_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile with disabled_skills excludes the named skill from the session."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    # Create a discoverable skill in the workspace skills dir.
    skill_dir = tmp_path / ".sake" / "skills" / "myskill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "# myskill\nA test skill.\n## Prompt\nDo something.\n",
        encoding="utf-8",
    )

    # Without profile: skill is present.
    baseline = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions-base")
    )
    skill_names_baseline = [s.name for s in baseline.skills]
    assert "myskill" in skill_names_baseline

    # With profile that disables the skill: skill is absent.
    disabling_profile = AgentProfile(
        name="disabling",
        workspace=tmp_path,
        disabled_skills=frozenset({"myskill"}),
    )
    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions-dis"),
        profile=disabling_profile,
    )
    assert "myskill" not in [s.name for s in session.skills]


def test_build_profile_disabled_skills_rebuild_excludes_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The /reload rebuild path also excludes profile-disabled skills."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    skill_dir = tmp_path / ".sake" / "skills" / "reloadskill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "# reloadskill\nA test skill.\n## Prompt\nDo something.\n",
        encoding="utf-8",
    )

    disabling_profile = AgentProfile(
        name="disabling",
        workspace=tmp_path,
        disabled_skills=frozenset({"reloadskill"}),
    )
    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=disabling_profile,
    )
    # Simulate /reload by calling rebuild_prompt.
    session.rebuild_prompt(session, session.skills)
    assert "reloadskill" not in [s.name for s in session.skills]


def test_build_profile_disabled_skills_union_with_prefs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Profile disabled_skills is unioned with prefs-level disabled_skills."""
    from sake import config
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    # Create two discoverable skills.
    for name in ("skillA", "skillB"):
        d = tmp_path / ".sake" / "skills" / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"# {name}\nA test skill.\n## Prompt\nDo something.\n",
            encoding="utf-8",
        )

    # Prefs disable skillA; profile disables skillB.
    prefs = config.Prefs(disabled_skills=["skillA"])
    monkeypatch.setattr(config, "effective_prefs", lambda _ws: prefs)

    profile = AgentProfile(
        name="combo",
        workspace=tmp_path,
        disabled_skills=frozenset({"skillB"}),
    )
    session = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=profile,
    )
    skill_names = [s.name for s in session.skills]
    assert "skillA" not in skill_names
    assert "skillB" not in skill_names
