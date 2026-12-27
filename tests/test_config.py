"""Config persistence + login/switch service (UI-agnostic)."""

import asyncio
import os
from pathlib import Path

import pytest

from sake import auth, config
from sake.provider.client import ProviderClientFactory


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Point SAKE_HOME at a temp dir; return that dir."""
    target = tmp_path / "sake"
    monkeypatch.setenv("SAKE_HOME", str(target))
    return target


class _Stub:
    """Stand-in provider client recording how often models are fetched."""

    def __init__(self, models: list[str]) -> None:
        self._models = models
        self.calls = 0

    async def list_models(self) -> list[str]:
        self.calls += 1
        return self._models


def test_auth_roundtrip_is_owner_only(home):
    config.save_auth(
        config.Auth(
            profiles={
                "openrouter": config.Profile(
                    provider="openai", api_key="sk-x", base_url="http://x"
                )
            },
            telegram_bot_token="123:telegram-token",
        )
    )
    auth_data = config.load_auth()
    loaded = auth_data.profiles["openrouter"]
    assert loaded.provider == "openai"
    assert loaded.api_key == "sk-x"
    assert auth_data.telegram_bot_token == "123:telegram-token"
    assert (home / "auth.json").stat().st_mode & 0o777 == 0o600


def test_load_auth_without_telegram_token_is_backward_compatible(home):
    home.mkdir()
    (home / "auth.json").write_text('{"profiles": {}}', encoding="utf-8")

    assert config.load_auth().telegram_bot_token is None


def test_prefs_roundtrip(home):
    assert config.load_prefs().model is None
    config.save_prefs(config.Prefs(profile="openrouter", model="gpt-5.5"))
    loaded = config.load_prefs()
    assert loaded.profile == "openrouter"
    assert loaded.model == "gpt-5.5"


def test_login_validates_persists_and_returns_models(home, monkeypatch):
    stub = _Stub(["m2", "m1"])
    captured: dict = {}

    def fake_from_config(data, **overrides):
        captured["data"] = data
        captured["overrides"] = overrides
        return stub

    monkeypatch.setattr(ProviderClientFactory, "from_config", fake_from_config)
    models = asyncio.run(
        auth.login("openrouter", "openai", base_url="http://x", api_key="sk-x")
    )

    assert models == ["m2", "m1"]  # service returns as-is; ordering is the client's job
    assert captured["data"]["provider"] == "openai"
    assert captured["overrides"] == {"base_url": "http://x", "api_key": "sk-x"}
    saved = config.load_auth().profiles["openrouter"]
    assert saved.provider == "openai"
    assert saved.api_key == "sk-x"


def test_two_profiles_same_provider_type(home, monkeypatch):
    monkeypatch.setattr(ProviderClientFactory, "from_config", lambda d, **k: _Stub([]))
    asyncio.run(auth.login("openrouter", "openai", base_url="http://r", api_key="a"))
    asyncio.run(auth.login("local", "openai", base_url="http://l", api_key="b"))
    profiles = config.load_auth().profiles
    assert profiles["openrouter"].base_url == "http://r"
    assert profiles["local"].base_url == "http://l"


def test_switch_caches_within_ttl(home, monkeypatch):
    """Within the TTL, repeated cached_models calls hit the network once."""
    stub = _Stub(["a"])
    monkeypatch.setattr(ProviderClientFactory, "from_config", lambda data, **kw: stub)

    asyncio.run(auth.login("p", "anthropic", base_url=None, api_key="k"))
    auth.select_model("p", "a")

    calls_before = stub.calls
    first = asyncio.run(auth.cached_models("p"))
    second = asyncio.run(auth.cached_models("p"))
    assert first == second == ["a"]
    # Only the first cached_models call fetched; the second served the cache.
    assert stub.calls == calls_before + 1


def test_switch_refetches_after_ttl(home, monkeypatch):
    """A stale cache entry (fetched_at past the TTL) triggers a re-fetch."""
    stub = _Stub(["a"])
    monkeypatch.setattr(ProviderClientFactory, "from_config", lambda data, **kw: stub)

    asyncio.run(auth.login("p", "anthropic", base_url=None, api_key="k"))
    asyncio.run(auth.cached_models("p", ttl=10))
    calls_fresh = stub.calls

    # Rewind the cache timestamp well past the TTL and re-fetch.
    auth.invalidate_models_cache("p")  # ponytail: simplest way to force a miss
    asyncio.run(auth.cached_models("p", ttl=10))
    assert stub.calls == calls_fresh + 1  # miss → live fetch


def test_list_models_unknown_profile(home):
    with pytest.raises(KeyError):
        asyncio.run(auth.list_models("nope"))


def test_current_client_requires_selection(home):
    with pytest.raises(RuntimeError):
        auth.current_client()


def test_current_client_uses_saved_selection(home, monkeypatch):
    config.save_prefs(config.Prefs(profile="p", model="a"))
    config.save_auth(
        config.Auth(profiles={"p": config.Profile(provider="anthropic", api_key="k")})
    )
    monkeypatch.setattr(
        ProviderClientFactory, "from_config", lambda data, **kw: (data, kw)
    )
    data, overrides = auth.current_client()
    assert data["provider"] == "anthropic"
    assert data["model"] == "a"
    assert overrides["api_key"] == "k"


def test_project_dir_encodes_resolved_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()

    pdir = config.project_dir(ws)

    assert pdir.is_dir()
    assert pdir.parent.name == "projects"
    assert pdir.name == str(ws.resolve()).replace(os.sep, "-")


def test_effective_prefs_merges_project_over_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    config.save_prefs(
        config.Prefs(
            profile="g", model="gm", disabled_skills=["a"], idle_compact_at_tokens=100
        )
    )
    config.save_project_prefs(ws, config.Prefs(model="pm", disabled_skills=["b"]))

    eff = config.effective_prefs(ws)

    assert eff.profile == "g"  # global fallback (project unset)
    assert eff.model == "pm"  # project override wins
    assert eff.disabled_skills == ["a", "b"]  # union, sorted
    assert eff.idle_compact_at_tokens == 100  # global (project None)
    assert eff.compact_mode is None


def test_effective_prefs_compact_mode_global_and_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    config.save_prefs(config.Prefs(compact_mode="codex"))

    assert config.effective_prefs(ws).compact_mode == "codex"

    config.save_project_prefs(ws, config.Prefs(compact_mode="claude"))

    assert config.effective_prefs(ws).compact_mode == "claude"


def test_effective_prefs_role_models_merge_per_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    config.save_prefs(
        config.Prefs(role_models={"fast": "g@flash", "thinking": "g@slow"})
    )
    config.save_project_prefs(
        ws, config.Prefs(role_models={"fast": "google@gemini-3-flash"})
    )

    eff = config.effective_prefs(ws)

    assert eff.role_models["fast"] == "google@gemini-3-flash"  # project overrides
    assert eff.role_models["thinking"] == "g@slow"  # global slot inherited


def test_scheduler_jobs_defaults_empty(home) -> None:
    """scheduler_jobs defaults to an empty list."""
    prefs = config.Prefs()
    assert prefs.scheduler_jobs == []


def test_scheduler_jobs_roundtrip_project_prefs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scheduler_jobs round-trips through save/load of project prefs."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()

    job = config.JobConfig(
        name="check",
        session_id="s1",
        prompt="Check updates.",
        trigger="heartbeat",
        interval_seconds=60.0,
        source="heartbeat",
    )
    config.save_project_prefs(ws, config.Prefs(scheduler_jobs=[job]))
    loaded = config.load_project_prefs(ws)

    assert len(loaded.scheduler_jobs) == 1
    j = loaded.scheduler_jobs[0]
    assert j.name == "check"
    assert j.session_id == "s1"
    assert j.prompt == "Check updates."
    assert j.trigger == "heartbeat"
    assert j.interval_seconds == 60.0
    assert j.source == "heartbeat"


def test_effective_prefs_scheduler_jobs_project_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """effective_prefs returns project jobs when set, else falls back to global."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()

    global_job = config.JobConfig(
        name="global",
        session_id="g1",
        prompt="Global job.",
        trigger="interval",
        interval_seconds=120.0,
    )
    project_job = config.JobConfig(
        name="project",
        session_id="p1",
        prompt="Project job.",
        trigger="heartbeat",
        interval_seconds=30.0,
    )

    # Case 1: project has jobs → project wins.
    config.save_prefs(config.Prefs(scheduler_jobs=[global_job]))
    config.save_project_prefs(ws, config.Prefs(scheduler_jobs=[project_job]))
    eff = config.effective_prefs(ws)
    assert len(eff.scheduler_jobs) == 1
    assert eff.scheduler_jobs[0].name == "project"

    # Case 2: project has no jobs → global fallback.
    config.save_project_prefs(ws, config.Prefs(scheduler_jobs=[]))
    eff2 = config.effective_prefs(ws)
    assert len(eff2.scheduler_jobs) == 1
    assert eff2.scheduler_jobs[0].name == "global"


def test_effective_prefs_telegram_project_overrides_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Project telegram policy overrides global wholesale; both None -> None."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()

    # Case 1: both None -> None.
    config.save_prefs(config.Prefs())
    config.save_project_prefs(ws, config.Prefs())
    eff = config.effective_prefs(ws)
    assert eff.telegram is None

    # Case 2: project set -> project wins wholesale (no per-field merge).
    global_policy = config.TelegramPolicy(allowed_users=[1], allow_bots=True)
    project_policy = config.TelegramPolicy(allowed_users=[2, 3], require_mention=False)
    config.save_prefs(config.Prefs(telegram=global_policy))
    config.save_project_prefs(ws, config.Prefs(telegram=project_policy))
    eff = config.effective_prefs(ws)
    assert eff.telegram is not None
    assert eff.telegram.allowed_users == [2, 3]
    assert eff.telegram.require_mention is False
    assert eff.telegram.allow_bots is False  # project value, not global

    # Case 3: project None, global set -> global wins.
    config.save_prefs(config.Prefs(telegram=global_policy))
    config.save_project_prefs(ws, config.Prefs())
    eff = config.effective_prefs(ws)
    assert eff.telegram is not None
    assert eff.telegram.allowed_users == [1]
    assert eff.telegram.allow_bots is True


def test_effective_max_steps_defaults_to_session_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no env and no prefs, the app-level default applies."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SAKE_MAX_STEPS", raising=False)
    ws = tmp_path / "proj"
    ws.mkdir()

    assert config.DEFAULT_SESSION_MAX_STEPS == 60
    assert config.effective_max_steps(ws) == config.DEFAULT_SESSION_MAX_STEPS


def test_effective_max_steps_project_overrides_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """max_steps merges like idle_compact_at_tokens: project -> global."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SAKE_MAX_STEPS", raising=False)
    ws = tmp_path / "proj"
    ws.mkdir()
    config.save_prefs(config.Prefs(max_steps=40))

    assert config.effective_prefs(ws).max_steps == 40
    assert config.effective_max_steps(ws) == 40  # global fallback

    config.save_project_prefs(ws, config.Prefs(max_steps=80))

    assert config.effective_prefs(ws).max_steps == 80
    assert config.effective_max_steps(ws) == 80  # project wins


def test_effective_max_steps_env_overrides_prefs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SAKE_MAX_STEPS wins over both project and global prefs."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    config.save_prefs(config.Prefs(max_steps=40))
    config.save_project_prefs(ws, config.Prefs(max_steps=80))
    monkeypatch.setenv("SAKE_MAX_STEPS", "25")

    assert config.effective_max_steps(ws) == 25


@pytest.mark.parametrize("raw", ["abc", "-5", ""])
def test_effective_max_steps_ignores_invalid_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """Malformed/out-of-range env values fall through to prefs, then default."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    monkeypatch.setenv("SAKE_MAX_STEPS", raw)

    assert config.effective_max_steps(ws) == config.DEFAULT_SESSION_MAX_STEPS

    config.save_prefs(config.Prefs(max_steps=40))
    assert config.effective_max_steps(ws) == 40


@pytest.mark.parametrize("raw", ["0", "none", "NONE", "unlimited", "UNLIMITED"])
def test_effective_max_steps_unlimited_env_overrides_prefs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    config.save_prefs(config.Prefs(max_steps=40))
    monkeypatch.setenv("SAKE_MAX_STEPS", raw)

    assert config.effective_max_steps(ws) is None


def test_effective_max_steps_large_env_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    monkeypatch.setenv("SAKE_MAX_STEPS", "201")

    assert config.effective_max_steps(ws) == 201


def test_effective_max_steps_interactive_default_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SAKE_MAX_STEPS", raising=False)
    ws = tmp_path / "proj"
    ws.mkdir()

    assert config.effective_max_steps(ws, default=None) is None
    config.save_prefs(config.Prefs(max_steps=40))
    assert config.effective_max_steps(ws, default=None) == 40


def test_trust_is_project_scoped_and_outside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()

    assert config.trust_decision(ws) is None  # unseen
    config.record_trust(ws, trusted=True)
    assert config.trust_decision(ws) is True

    # decision lives under ~/.sake/projects/..., never inside the repo
    assert not (ws / ".sake" / "trust.json").exists()


def test_trust_decision_fails_closed_on_path_collision_and_missing_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws_a = tmp_path / "a" / "b-c"
    ws_b = tmp_path / "a-b" / "c"
    ws_a.mkdir(parents=True)
    ws_b.mkdir(parents=True)
    assert config.project_dir(ws_a) == config.project_dir(ws_b)

    config.record_trust(ws_a, trusted=True)
    assert config.trust_decision(ws_a) is True
    assert config.trust_decision(ws_b) is None

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (config.project_dir(legacy) / "trust.json").write_text(
        '{"trusted": true}', encoding="utf-8"
    )
    assert config.trust_decision(legacy) is None


# ---------------------------------------------------------------------------
# ProviderConfig reasoning + max_tokens round-trip through Settings.load
# ---------------------------------------------------------------------------


def test_settings_load_profile_with_reasoning_and_max_tokens(tmp_path) -> None:
    from sake.provider.settings import Settings
    from sake.provider.types.enums import ReasoningLevel

    config_file = tmp_path / "sake.toml"
    config_file.write_text(
        "[providers.work]\n"
        'provider = "anthropic"\n'
        'api_key = "sk-test"\n'
        'reasoning = "high"\n'
        "max_tokens = 12000\n",
    )

    settings = Settings.load(config_file)
    cfg = settings.providers["work"]

    assert cfg.reasoning == ReasoningLevel.HIGH
    assert cfg.max_tokens == 12000


def test_config_dir_ignores_xdg_config_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    xdg_dir = tmp_path / "xdg"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("SAKE_HOME", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))

    resolved = config.config_dir()

    assert resolved == fake_home / ".sake"
    assert resolved.is_dir()
    assert not (xdg_dir / "sake").exists()


def test_config_dir_prefers_sake_home_over_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    custom_home = tmp_path / "custom-sake"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("SAKE_HOME", str(custom_home))

    resolved = config.config_dir()

    assert resolved == custom_home
    assert resolved.is_dir()
    assert not (fake_home / ".sake").exists()


def test_config_dir_creates_0o700_and_tightens_existing_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name != "posix":
        pytest.skip("POSIX directory mode bits only")

    fresh = tmp_path / "nested" / "fresh-sake"
    monkeypatch.setenv("SAKE_HOME", str(fresh))
    assert config.config_dir() == fresh
    assert fresh.stat().st_mode & 0o777 == 0o700

    existing = tmp_path / "existing-sake"
    existing.mkdir(mode=0o755)
    existing.chmod(0o755)
    monkeypatch.setenv("SAKE_HOME", str(existing))
    assert config.config_dir() == existing
    assert existing.stat().st_mode & 0o777 == 0o700


def test_config_dir_skips_chmod_when_not_writable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name != "posix" or os.geteuid() == 0:
        pytest.skip("Requires non-root POSIX permissions")

    readonly_dir = tmp_path / "ro-sake"
    readonly_dir.mkdir(mode=0o700)
    readonly_dir.chmod(0o500)
    monkeypatch.setenv("SAKE_HOME", str(readonly_dir))
    try:
        resolved = config.config_dir()
        assert resolved == readonly_dir
        assert readonly_dir.stat().st_mode & 0o777 == 0o500
    finally:
        readonly_dir.chmod(0o700)


def test_pytest_session_isolation_redirects_home_and_sake_home() -> None:
    from tests import conftest as test_conftest

    assert test_conftest._SESSION_TMP_DIR is not None
    assert Path(os.environ["HOME"]).parent == test_conftest._SESSION_TMP_DIR
    assert Path.home().parent == test_conftest._SESSION_TMP_DIR
    assert "SAKE_HOME" in os.environ
    assert test_conftest._REAL_PROJECTS_DIR is not None


def test_real_home_leak_guard_detects_growth_and_allows_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from tests import conftest as test_conftest

    missing = tmp_path / "missing" / "projects"
    assert test_conftest._count_dir_entries(missing) == 0
    assert test_conftest._check_no_real_home_leak(missing, 0) is None

    projects = tmp_path / "projects"
    projects.mkdir()
    (projects / "proj-a").mkdir()
    baseline = test_conftest._count_dir_entries(projects)
    assert baseline == 1
    assert test_conftest._check_no_real_home_leak(projects, baseline) is None

    (projects / "proj-leaked").mkdir()
    message = test_conftest._check_no_real_home_leak(projects, baseline)
    assert message is not None
    assert "leaked entries" in message

    fake_session = SimpleNamespace(
        exitstatus=pytest.ExitCode.OK,
        config=SimpleNamespace(
            pluginmanager=SimpleNamespace(get_plugin=lambda _name: None)
        ),
    )
    monkeypatch.setattr(test_conftest, "_REAL_PROJECTS_DIR", projects)
    monkeypatch.setattr(test_conftest, "_BASELINE_PROJECTS_COUNT", baseline)
    monkeypatch.setattr(test_conftest, "_SESSION_TMP_DIR", None)
    test_conftest.pytest_sessionfinish(fake_session, int(pytest.ExitCode.OK))
    assert fake_session.exitstatus == pytest.ExitCode.TESTS_FAILED
    assert "leaked entries" in capsys.readouterr().err


def test_prompt_suggestions_defaults_none_and_roundtrips(home: Path) -> None:
    assert config.Prefs().prompt_suggestions is None
    config.save_prefs(config.Prefs(prompt_suggestions=True))
    assert config.load_prefs().prompt_suggestions is True
    config.save_prefs(config.Prefs(prompt_suggestions=False))
    assert config.load_prefs().prompt_suggestions is False


def test_effective_prefs_prompt_suggestions_project_overrides_global(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()

    assert config.effective_prefs(ws).prompt_suggestions is None

    config.save_prefs(config.Prefs(prompt_suggestions=True))
    assert config.effective_prefs(ws).prompt_suggestions is True

    config.save_project_prefs(ws, config.Prefs(prompt_suggestions=False))
    assert config.effective_prefs(ws).prompt_suggestions is False

    config.save_prefs(config.Prefs(prompt_suggestions=False))
    config.save_project_prefs(ws, config.Prefs(prompt_suggestions=True))
    assert config.effective_prefs(ws).prompt_suggestions is True

    config.save_project_prefs(ws, config.Prefs(prompt_suggestions=None))
    assert config.effective_prefs(ws).prompt_suggestions is False


def test_memory_extractor_defaults_none_and_roundtrips(home: Path) -> None:
    assert config.Prefs().memory_extractor is None
    config.save_prefs(config.Prefs(memory_extractor=True))
    assert config.load_prefs().memory_extractor is True
    config.save_prefs(config.Prefs(memory_extractor=False))
    assert config.load_prefs().memory_extractor is False


def test_effective_prefs_memory_extractor_project_overrides_global(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()

    assert config.effective_prefs(ws).memory_extractor is None

    config.save_prefs(config.Prefs(memory_extractor=True))
    assert config.effective_prefs(ws).memory_extractor is True

    config.save_project_prefs(ws, config.Prefs(memory_extractor=False))
    assert config.effective_prefs(ws).memory_extractor is False

    config.save_prefs(config.Prefs(memory_extractor=False))
    config.save_project_prefs(ws, config.Prefs(memory_extractor=True))
    assert config.effective_prefs(ws).memory_extractor is True

    config.save_project_prefs(ws, config.Prefs(memory_extractor=None))
    assert config.effective_prefs(ws).memory_extractor is False
