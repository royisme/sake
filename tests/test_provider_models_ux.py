"""Tests for Workstream A: provider & model command UX refactor."""

from __future__ import annotations

import json
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from sake import auth, config
from sake.agent.harness import Question
from sake.app.build import build_app_runtime
from sake.app.commands.dispatch import COMMANDS
from sake.app.commands.models_cmd import (
    CANCEL_CHOICE,
    REFRESH_CHOICE,
    cycle_next_model,
    format_model_choice,
)
from sake.app.commands.router import SlashCommandRouter
from sake.provider.exceptions import AuthError, LlmError
from sake.session import FileTapeStore


class _FakeProvider:
    def __init__(self, models: list[str] | None = None) -> None:
        self._models = models or []

    async def list_models(self) -> list[str]:
        return list(self._models)


def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "sake"
    monkeypatch.setenv("SAKE_HOME", str(target))
    return target


def _seed_auth(profiles: dict[str, config.Profile]) -> None:
    config.save_auth(config.Auth(profiles=profiles))


def _write_cache(entries: dict[str, dict[str, object]]) -> None:
    path = config.cache_dir() / "models_cache.json"
    path.write_text(json.dumps(entries), encoding="utf-8")


# ---------------------------------------------------------------------------
# config.py: Profile backwards compatibility + token parsing/formatting
# ---------------------------------------------------------------------------


def test_profile_backwards_compatible_with_legacy_auth_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _isolate(tmp_path, monkeypatch)
    home.mkdir(parents=True, exist_ok=True)
    legacy = {
        "profiles": {
            "local": {
                "provider": "openai",
                "base_url": "http://127.0.0.1:8080/v1",
                "api_key": "sk-legacy",
            }
        }
    }
    (home / "auth.json").write_text(json.dumps(legacy), encoding="utf-8")

    loaded = config.load_auth()
    prof = loaded.profiles["local"]
    assert prof.provider == "openai"
    assert prof.base_url == "http://127.0.0.1:8080/v1"
    assert prof.api_key == "sk-legacy"
    assert prof.models == []
    assert prof.context_window is None
    assert prof.model_windows == {}


def test_save_auth_is_atomic_and_owner_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _isolate(tmp_path, monkeypatch)
    _seed_auth(
        {
            "local": config.Profile(
                provider="openai",
                api_key="sk-secret",
                models=["qwen4"],
                context_window=300_000,
                model_windows={"qwen4": 131_072},
            )
        }
    )
    auth_file = home / "auth.json"
    mode = stat.S_IMODE(auth_file.stat().st_mode)
    assert mode == 0o600
    assert list(home.glob(".auth.*.tmp")) == []

    reloaded = config.load_auth().profiles["local"]
    assert reloaded.models == ["qwen4"]
    assert reloaded.context_window == 300_000
    assert reloaded.model_windows == {"qwen4": 131_072}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("128k", 128_000),
        ("300K", 300_000),
        ("1m", 1_000_000),
        ("1.5M", 1_500_000),
        ("200000", 200_000),
        ("200,000", 200_000),
        ("200_000", 200_000),
        (" 64k ", 64_000),
    ],
)
def test_parse_token_count_valid(raw: str, expected: int) -> None:
    assert config.parse_token_count(raw) == expected


@pytest.mark.parametrize(
    "bad", ["0", "-100", "-128k", "0k", "", "   ", "abc", "12.5", "0.0001k"]
)
def test_parse_token_count_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        config.parse_token_count(bad)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (300_000, "300k"),
        (1_000_000, "1m"),
        (1_500_000, "1.5m"),
        (1_250_000, "1250k"),
        (131_072, "131.1k"),
        (512, "512"),
    ],
)
def test_format_token_count(tokens: int, expected: str) -> None:
    assert config.format_token_count(tokens) == expected


# ---------------------------------------------------------------------------
# auth.py: non-blocking catalog, context window precedence, profile mutators
# ---------------------------------------------------------------------------


def test_peek_cached_models_handles_missing_corrupt_fresh_and_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(tmp_path, monkeypatch)
    assert auth.peek_cached_models("local") == ([], False)

    (config.cache_dir() / "models_cache.json").write_text("{bad", encoding="utf-8")
    assert auth.peek_cached_models("local") == ([], False)

    _write_cache({"local": {"models": "not-a-list", "fetched_at": time.time()}})
    assert auth.peek_cached_models("local") == ([], False)

    _write_cache({"local": {"models": ["m1", " ", "m2"], "fetched_at": time.time()}})
    assert auth.peek_cached_models("local") == (["m1", "m2"], True)

    _write_cache({"local": {"models": ["m1"], "fetched_at": 100.0}})
    assert auth.peek_cached_models("local", ttl=60) == (["m1"], False)

    _write_cache({"local": {"models": ["m1"], "fetched_at": True}})
    assert auth.peek_cached_models("local") == (["m1"], False)


@pytest.mark.asyncio
async def test_refresh_models_fetches_live_drops_responses_and_raises_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(tmp_path, monkeypatch)
    _seed_auth({"local": config.Profile(provider="openai", api_key="k")})
    auth.set_responses_support("local", True)
    assert auth.get_responses_support("local") is True

    async def _live(_name: str) -> list[str]:
        return ["qwen4", "llama3"]

    monkeypatch.setattr(auth, "list_models", _live)
    fetched = await auth.refresh_models("local")
    assert fetched == ["qwen4", "llama3"]
    assert auth.peek_cached_models("local")[0] == ["qwen4", "llama3"]
    assert auth.get_responses_support("local") is None

    async def _boom(_name: str) -> list[str]:
        raise RuntimeError("connection refused")

    monkeypatch.setattr(auth, "list_models", _boom)
    with pytest.raises(RuntimeError, match="connection refused"):
        await auth.refresh_models("local")


def test_resolve_profile_models_fast_priority_dedupe_and_zero_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(tmp_path, monkeypatch)

    async def _must_not_call(_name: str) -> list[str]:
        raise AssertionError("network must not be called")

    monkeypatch.setattr(auth, "list_models", _must_not_call)

    # Empty profile
    _seed_auth({"local": config.Profile(provider="openai")})
    empty = auth.resolve_profile_models_fast("local")
    assert empty == auth.ModelCatalogResult(models=[], source="empty", stale=False)

    # Active-only
    active_only = auth.resolve_profile_models_fast("local", active_model="qwen4")
    assert active_only == auth.ModelCatalogResult(
        models=["qwen4"], source="active_only", stale=False
    )

    # Stale cache only
    _write_cache({"local": {"models": ["cached-a", "cached-b"], "fetched_at": 10.0}})
    stale_cache = auth.resolve_profile_models_fast("local", ttl=60)
    assert stale_cache == auth.ModelCatalogResult(
        models=["cached-a", "cached-b"], source="cache", stale=True
    )

    # Configured + stale cache + active_model: priority & deduplication
    auth.set_profile_models("local", ["cfg-1", "cached-a"])
    combined = auth.resolve_profile_models_fast(
        "local", active_model="active-extra", ttl=60
    )
    assert combined.models == ["cfg-1", "cached-a", "cached-b", "active-extra"]
    assert combined.source == "configured"
    assert combined.stale is True

    # Configured covers entire stale cache -> stale is False
    auth.set_profile_models("local", ["cached-a", "cached-b"])
    covered = auth.resolve_profile_models_fast("local", ttl=60)
    assert covered.models == ["cached-a", "cached-b"]
    assert covered.source == "configured"
    assert covered.stale is False


def test_list_all_configured_models_active_profile_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(tmp_path, monkeypatch)
    assert auth.list_all_configured_models() == []

    _seed_auth(
        {
            "alpha": config.Profile(provider="openai", models=["a1"]),
            "beta": config.Profile(provider="anthropic", models=["b1"]),
        }
    )
    _write_cache(
        {
            "alpha": {"models": ["a1", "a2"], "fetched_at": time.time()},
            "beta": {"models": ["b2"], "fetched_at": time.time()},
        }
    )
    rows = auth.list_all_configured_models(active_profile="beta", active_model="b-live")
    assert rows == [
        ("beta", "b1", "configured"),
        ("beta", "b2", "cache"),
        ("beta", "b-live", "active_only"),
        ("alpha", "a1", "configured"),
        ("alpha", "a2", "cache"),
    ]


def test_effective_context_window_precedence_and_unknown_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(tmp_path, monkeypatch)
    _seed_auth(
        {
            "local": config.Profile(
                provider="openai",
                context_window=300_000,
                model_windows={"qwen4-custom": 131_072},
            ),
            "plain": config.Profile(provider="openai"),
        }
    )
    # 1. Per-model override beats profile default and registry
    assert auth.effective_context_window("local", "qwen4-custom") == 131_072
    # 2. Profile default beats registry (gpt-4o is 128k in registry)
    assert auth.effective_context_window("local", "gpt-4o") == 300_000
    assert auth.effective_context_window("local", "unlisted-model") == 300_000
    # 3. Registry fallback when profile has no override
    assert auth.effective_context_window("plain", "gpt-4o") == 128_000
    assert auth.effective_context_window(None, "gpt-4o") == 128_000
    # 4. Unknown local model returns None (never fabricates 200k!)
    assert auth.effective_context_window("plain", "qwen4-sc117-iq2xs") is None
    assert auth.effective_context_window(None, "qwen4-sc117-iq2xs") is None
    assert auth.effective_context_window(None, None) is None


def test_profile_mutators_and_error_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(tmp_path, monkeypatch)
    _seed_auth({"local": config.Profile(provider="openai")})
    _write_cache({"local": {"models": ["m1"], "fetched_at": time.time()}})

    assert auth.set_profile_models("local", [" m1 ", "", "m2", "m1"]) == ["m1", "m2"]
    assert config.load_auth().profiles["local"].models == ["m1", "m2"]
    with pytest.raises(KeyError):
        auth.set_profile_models("ghost", ["m1"])

    auth.set_profile_context_window("local", 300_000)
    assert config.load_auth().profiles["local"].context_window == 300_000
    auth.set_profile_context_window("local", 128_000, model="m1")
    assert config.load_auth().profiles["local"].model_windows == {"m1": 128_000}
    auth.set_profile_context_window("local", None, model="m1")
    assert config.load_auth().profiles["local"].model_windows == {}
    auth.set_profile_context_window("local", None)
    assert config.load_auth().profiles["local"].context_window is None

    with pytest.raises(ValueError):
        auth.set_profile_context_window("local", 0)
    with pytest.raises(ValueError):
        auth.set_profile_context_window("local", 1000, model="   ")
    with pytest.raises(KeyError):
        auth.set_profile_context_window("ghost", 1000)

    assert auth.remove_profile("ghost") is False
    assert auth.remove_profile("local") is True
    assert "local" not in config.load_auth().profiles
    assert auth.peek_cached_models("local") == ([], False)


# ---------------------------------------------------------------------------
# /model command UX
# ---------------------------------------------------------------------------


def _make_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    _isolate(tmp_path, monkeypatch)
    provider = _FakeProvider()
    monkeypatch.setattr(
        auth,
        "client_for_profile",
        lambda name, model=None: _verify_profile(name, provider),
    )
    monkeypatch.setattr(auth, "current_client", lambda: provider)
    return build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )


def _verify_profile(name: str, provider: Any) -> Any:
    if name not in config.load_auth().profiles:
        raise KeyError(f"Unknown profile: {name!r}")
    return provider


@pytest.mark.asyncio
async def test_model_picker_fast_labels_and_never_dumps_bundled_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth(
        {
            "local": config.Profile(
                provider="openai",
                models=["qwen4-sc117-iq2xs", "qwen-unknown"],
                model_windows={"qwen4-sc117-iq2xs": 300_000},
            ),
            "openrouter": config.Profile(
                provider="openai",
                models=["claude-opus-4-8"],
            ),
        }
    )
    runtime.profile, runtime.model = "local", "qwen4-sc117-iq2xs"

    async def _no_net(_name: str) -> list[str]:
        raise AssertionError("/model open must not hit network")

    monkeypatch.setattr(auth, "list_models", _no_net)

    seen_question: list[Question] = []

    async def _pick_openrouter(question: Question) -> str:
        seen_question.append(question)
        return "openrouter@claude-opus-4-8"

    router = SlashCommandRouter(runtime, ask_user=_pick_openrouter)
    result = await router.run("/model")
    assert result.message == "Switched to openrouter@claude-opus-4-8"
    assert runtime.profile == "openrouter"
    assert runtime.model == "claude-opus-4-8"

    q = seen_question[0]
    assert q.allow_custom is True
    assert q.searchable is True
    labels = [c.label for c in q.options]
    values = [c.value for c in q.options]
    assert labels[0] == "● local@qwen4-sc117-iq2xs  (ctx 300k)"
    assert "  local@qwen-unknown  (ctx ?)" in labels
    assert "  openrouter@claude-opus-4-8  (ctx 1m)" in labels
    assert values[-1] == REFRESH_CHOICE
    assert "↻ Refresh models from provider (local)" in labels[-1]
    assert all("deepseek-chat" not in v for v in values)


@pytest.mark.asyncio
async def test_model_picker_custom_entry_and_refresh_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth({"local": config.Profile(provider="openai")})
    runtime.profile, runtime.model = "local", None

    # 1. Empty local catalog + cancel -> honest actionable message
    router = SlashCommandRouter(runtime)
    cancel_res = await router.run("/model")
    assert "No models configured" in cancel_res.message

    # 2. Custom typed model ID switches immediately
    async def _type_custom(_q: Question) -> str:
        return "my-custom-gguf"

    router = SlashCommandRouter(runtime, ask_user=_type_custom)
    custom_res = await router.run("/model")
    assert custom_res.message == "Switched to local@my-custom-gguf"
    assert runtime.model == "my-custom-gguf"

    # 3. Refresh choice fetches live, re-opens picker, then switches
    async def _live(_name: str) -> list[str]:
        return ["fresh-a", "fresh-b"]

    monkeypatch.setattr(auth, "list_models", _live)
    picks = iter([REFRESH_CHOICE, "local@fresh-b"])

    async def _refresh_then_pick(_q: Question) -> str:
        return next(picks)

    router = SlashCommandRouter(runtime, ask_user=_refresh_then_pick)
    refreshed_res = await router.run("/model")
    assert refreshed_res.message == "Switched to local@fresh-b"
    assert runtime.model == "fresh-b"

    # 4. Refresh error surfaces exact reason + /provider models hint
    async def _fail(_name: str) -> list[str]:
        raise RuntimeError("HTTP 503 unavailable")

    monkeypatch.setattr(auth, "list_models", _fail)

    async def _always_refresh(_q: Question) -> str:
        return REFRESH_CHOICE

    router = SlashCommandRouter(runtime, ask_user=_always_refresh)
    err_res = await router.run("/model")
    assert "HTTP 503 unavailable" in err_res.message
    assert "/provider models local" in err_res.message


@pytest.mark.asyncio
async def test_model_direct_switch_and_refresh_subcommand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth(
        {
            "local": config.Profile(provider="openai", models=["m1"]),
            "cloud": config.Profile(provider="anthropic", models=["c1"]),
        }
    )
    router = SlashCommandRouter(runtime)

    # No active profile with bare model
    res_no_active = await router.run("/model m1")
    assert "No active profile" in res_no_active.message

    # Cross-profile spec
    res_cross = await router.run("/model cloud@c1")
    assert res_cross.message == "Switched to cloud@c1"
    assert (runtime.profile, runtime.model) == ("cloud", "c1")

    # Bare model switches on active profile
    res_bare = await router.run("/model c2")
    assert res_bare.message == "Switched to cloud@c2"
    assert (runtime.profile, runtime.model) == ("cloud", "c2")

    # Unknown profile
    res_unknown = await router.run("/model ghost@m1")
    assert "Unknown profile" in res_unknown.message

    # Explicit refresh
    async def _live(_name: str) -> list[str]:
        return ["c1", "c2", "c3"]

    monkeypatch.setattr(auth, "list_models", _live)
    res_ref = await router.run("/model refresh")
    assert res_ref.message == "Refreshed cloud: 3 models"

    res_ref_named = await router.run("/model refresh local")
    assert res_ref_named.message == "Refreshed local: 3 models"

    res_bad_usage = await router.run("/model a b")
    assert res_bad_usage.message.startswith("Usage:")


# ---------------------------------------------------------------------------
# /provider command suite
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provider_list_masks_api_key_and_shows_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    router = SlashCommandRouter(runtime)
    assert "No provider configured" in (await router.run("/provider")).message

    secret_key = "sk-super-secret-value-999"
    _seed_auth(
        {
            "local": config.Profile(
                provider="openai",
                base_url="http://127.0.0.1:8080/v1",
                api_key=secret_key,
                models=["qwen4", "llama3"],
                context_window=300_000,
                model_windows={"qwen4": 128_000},
            ),
            "cloud": config.Profile(provider="anthropic"),
        }
    )
    _write_cache({"cloud": {"models": ["claude-1"], "fetched_at": 10.0}})
    runtime.profile = "local"

    out = (await router.run("/provider list")).message
    assert secret_key not in out
    assert "* local" in out
    assert "http://127.0.0.1:8080/v1" in out
    assert "key:configured" in out
    assert "2 configured" in out
    assert "ctx:300k (qwen4=128k)" in out
    assert "  cloud" in out
    assert "default" in out
    assert "key:unset" in out
    assert "1 cached (stale)" in out


@pytest.mark.asyncio
async def test_provider_add_models_window_refresh_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    provider = _FakeProvider(["m1", "m2"])

    async def _fake_login(
        name: str, provider_type: str, *, base_url: str | None, api_key: str | None
    ) -> list[str]:
        store = config.load_auth()
        store.profiles[name] = config.Profile(
            provider=provider_type, base_url=base_url, api_key=api_key
        )
        config.save_auth(store)
        return ["m1", "m2"]

    monkeypatch.setattr(auth, "login", _fake_login)
    monkeypatch.setattr(auth, "current_client", lambda: provider)
    router = SlashCommandRouter(runtime)

    # /provider add
    assert (await router.run("/provider add bad")).message.startswith("Usage:")
    added = await router.run(
        "/provider add local openai sk-secret-1 qwen4 http://127.0.0.1:8080/v1"
    )
    assert added.message == "Logged in as local@qwen4"
    assert "sk-secret-1" not in added.message
    assert runtime.profile == "local"

    await router.run("/provider add cloud anthropic sk-secret-2 claude-sonnet-4")
    assert runtime.profile == "cloud"

    # /provider models (comma + space separated + clear)
    m_set = await router.run("/provider models local qwen4,llama3 deepseek-local")
    assert "Configured 3 model(s)" in m_set.message
    assert config.load_auth().profiles["local"].models == [
        "qwen4",
        "llama3",
        "deepseek-local",
    ]
    m_clear = await router.run("/provider models local clear")
    assert "Cleared" in m_clear.message
    assert config.load_auth().profiles["local"].models == []

    # /provider window (profile default, per-model, clear, invalid)
    w_def = await router.run("/provider window local 300k")
    assert "300k" in w_def.message
    assert config.load_auth().profiles["local"].context_window == 300_000
    w_mod = await router.run("/provider window local 1m qwen4")
    assert "1m" in w_mod.message
    assert config.load_auth().profiles["local"].model_windows["qwen4"] == 1_000_000
    w_bad = await router.run("/provider window local -5k")
    assert "Invalid token count" in w_bad.message
    await router.run("/provider window local clear qwen4")
    assert "qwen4" not in config.load_auth().profiles["local"].model_windows
    await router.run("/provider window local clear")
    assert config.load_auth().profiles["local"].context_window is None

    # /provider refresh (single & all with mixed success/failure)
    async def _mixed_list(name: str) -> list[str]:
        if name == "local":
            return ["qwen4"]
        raise RuntimeError("timeout")

    monkeypatch.setattr(auth, "list_models", _mixed_list)
    ref_one = await router.run("/provider refresh local")
    assert ref_one.message == "Refreshed local: 1 models"
    ref_all = await router.run("/provider refresh")
    assert "local: 1 models" in ref_all.message
    assert "cloud" in ref_all.message and "timeout" in ref_all.message

    # /provider remove (refuses active, removes inactive)
    refused = await router.run("/provider remove cloud")
    assert "Cannot remove active profile" in refused.message
    removed = await router.run("/provider remove local")
    assert "Removed profile 'local'" in removed.message
    assert "local" not in config.load_auth().profiles

    # Unknown subcommand
    assert (await router.run("/provider bogus")).message.startswith("Usage:")


@pytest.mark.asyncio
async def test_provider_add_auth_error_never_leaks_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)

    async def _fail_login(*_args: Any, **_kwargs: Any) -> list[str]:
        raise AuthError("401 invalid key")

    monkeypatch.setattr(auth, "login", _fail_login)
    router = SlashCommandRouter(runtime)
    res = await router.run("/provider add work openai sk-never-leak-me gpt-4o")
    assert "Login failed" in res.message
    assert "sk-never-leak-me" not in res.message


# ---------------------------------------------------------------------------
# /models role action + /switch + /roles empty profile + cycle_next_model
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_models_command_preserves_role_action_without_bundled_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth({"local": config.Profile(provider="openai", models=["m1", "m2"])})
    runtime.profile, runtime.model = "local", "m1"

    answers = iter(["m2", "role:fast"])

    async def _answer(_q: Question) -> str:
        return next(answers)

    router = SlashCommandRouter(runtime, ask_user=_answer)
    res = await router.run("/models")
    assert res.message == "Set fast → local@m2"
    assert config.load_prefs().role_models["fast"] == "local@m2"
    assert runtime.model == "m1"


@pytest.mark.asyncio
async def test_switch_empty_profile_offers_refresh_or_custom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth({"local": config.Profile(provider="openai")})

    # Cancel on empty profile
    router = SlashCommandRouter(runtime)
    res = await router.run("/switch local")
    assert "No models configured" in res.message

    # Refresh then pick
    async def _live(_name: str) -> list[str]:
        return ["fetched-1"]

    monkeypatch.setattr(auth, "list_models", _live)
    picks = iter([REFRESH_CHOICE, "fetched-1"])

    async def _pick(_q: Question) -> str:
        return next(picks)

    router = SlashCommandRouter(runtime, ask_user=_pick)
    res2 = await router.run("/switch local")
    assert res2.message == "Switched to local@fetched-1"


@pytest.mark.asyncio
async def test_roles_empty_profile_supports_refresh_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth({"local": config.Profile(provider="openai")})

    async def _live(_name: str) -> list[str]:
        return ["fast-local"]

    monkeypatch.setattr(auth, "list_models", _live)
    answers = iter(["fast", "local", REFRESH_CHOICE, "fast-local"])

    async def _answer(question: Question) -> str:
        assert len(question.options) >= 2
        return next(answers)

    router = SlashCommandRouter(runtime, ask_user=_answer)
    res = await router.run("/roles")
    assert res.message == "Set fast → local@fast-local"
    assert config.load_prefs().role_models["fast"] == "local@fast-local"


def test_cycle_next_model_round_robins_three_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth({"a": config.Profile(provider="openai", models=["m1"])})
    runtime.profile, runtime.model = "a", "m1"
    # Fewer than 2 configured models -> None
    assert cycle_next_model(runtime) is None

    _seed_auth(
        {
            "a": config.Profile(provider="openai", models=["m1"]),
            "b": config.Profile(provider="openai", models=["m2"]),
            "c": config.Profile(provider="openai", models=["m3"]),
        }
    )
    assert cycle_next_model(runtime) == "Switched to b@m2"
    assert (runtime.profile, runtime.model) == ("b", "m2")
    assert cycle_next_model(runtime) == "Switched to c@m3"
    assert (runtime.profile, runtime.model) == ("c", "m3")
    assert cycle_next_model(runtime) == "Switched to a@m1"
    assert (runtime.profile, runtime.model) == ("a", "m1")


def test_dispatch_registers_provider_and_updated_model_entry() -> None:
    assert "provider" in COMMANDS
    assert COMMANDS["provider"].method == "_cmd_provider"
    assert (
        COMMANDS["model"].signature == "/model [<provider>@<model> | <model> | refresh]"
    )
    assert COMMANDS["model"].description == "Switch model or refresh catalog"
    for name in ("provider", "model", "models", "switch", "login", "roles"):
        assert name in COMMANDS
        assert callable(getattr(SlashCommandRouter, COMMANDS[name].method))


def test_format_model_choice_renders_expected_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(tmp_path, monkeypatch)
    _seed_auth(
        {
            "local": config.Profile(provider="openai", context_window=300_000),
            "raw": config.Profile(provider="openai"),
        }
    )
    assert (
        format_model_choice("local", "qwen4", is_active=True)
        == "● local@qwen4  (ctx 300k)"
    )
    assert (
        format_model_choice("raw", "unlisted", is_active=False)
        == "  raw@unlisted  (ctx ?)"
    )
    assert CANCEL_CHOICE == "__cancel__"
    assert REFRESH_CHOICE == "__refresh__"
    assert LlmError is not None


@pytest.mark.asyncio
async def test_edge_cases_refresh_empty_switch_errors_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    router = SlashCommandRouter(runtime)

    # Empty auth refresh & usage checks
    assert "No provider configured" in (await router.run("/model refresh")).message
    assert "No provider configured" in (await router.run("/provider refresh")).message
    assert (await router.run("/model refresh a b")).message.startswith("Usage:")
    assert (await router.run("/provider refresh a b")).message.startswith("Usage:")
    assert (await router.run("/provider models local")).message.startswith("Usage:")
    assert (await router.run("/provider models local ,")).message.startswith("Usage:")
    assert (await router.run("/provider window local")).message.startswith("Usage:")
    assert (await router.run("/provider remove")).message.startswith("Usage:")
    assert "No provider configured" in (await router.run("/switch")).message
    assert "Unknown profile" in (await router.run("/provider models ghost m1")).message
    assert (
        "Unknown profile" in (await router.run("/provider window ghost 128k")).message
    )
    assert "Unknown profile" in (await router.run("/provider remove ghost")).message

    _seed_auth({"local": config.Profile(provider="openai", models=["m1", "m2"])})
    # No active profile for /model refresh without arg
    assert "No active profile" in (await router.run("/model refresh")).message

    # Refresh returning 0 models
    async def _empty(_name: str) -> list[str]:
        return []

    monkeypatch.setattr(auth, "list_models", _empty)
    empty_ref = await router.run("/model refresh local")
    assert "Refreshed local: 0 models" in empty_ref.message
    assert "/provider models local" in empty_ref.message

    # Double refresh in picker terminates cleanly
    async def _live(_name: str) -> list[str]:
        return ["m1", "m2"]

    monkeypatch.setattr(auth, "list_models", _live)

    async def _always_refresh(_q: Question) -> str:
        return REFRESH_CHOICE

    router_ref = SlashCommandRouter(runtime, ask_user=_always_refresh)
    double_res = await router_ref.run("/model")
    assert double_res.message == "Refreshed local: 2 models"

    # /switch with multiple models invokes picker; LlmError during switch surfaces
    async def _pick_second(q: Question) -> str:
        return q.options[1].value

    router_sw = SlashCommandRouter(runtime, ask_user=_pick_second)
    assert (await router_sw.run("/switch local")).message == "Switched to local@m2"

    def _boom_client(_name: str, _model: str | None = None) -> Any:
        raise LlmError("bad endpoint")

    monkeypatch.setattr(auth, "client_for_profile", _boom_client)
    err = await router.run("/model local@m1")
    assert "Switch failed" in err.message and "bad endpoint" in err.message


def test_cycle_next_model_from_unselected_starts_at_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth({"local": config.Profile(provider="openai", models=["m1", "m2"])})
    runtime.profile, runtime.model = None, None
    assert cycle_next_model(runtime) == "Switched to local@m1"
    assert (runtime.profile, runtime.model) == ("local", "m1")
