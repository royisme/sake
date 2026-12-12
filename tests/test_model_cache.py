"""On-disk TTL cache for profile model lists.

Exercises ``auth.cached_models`` / ``invalidate_models_cache``:
- cache hit serves without a network call,
- miss / stale entry fetches and writes back,
- profiles are isolated keys,
- a corrupt cache file is non-fatal (re-fetched),
- the cache persists to ``~/.sake/cache/models_cache.json``.
"""

import asyncio
import json

import pytest

from sake import auth, config
from sake.provider.client import ProviderClientFactory


class _Stub:
    """Stand-in client counting live fetches."""

    def __init__(self, models: list[str]) -> None:
        self._models = models
        self.calls = 0

    async def list_models(self) -> list[str]:
        self.calls += 1
        return self._models


@pytest.fixture
def home(tmp_path, monkeypatch):
    target = tmp_path / "sake"
    monkeypatch.setenv("SAKE_HOME", str(target))
    config.cache_dir()  # materialise ~/.sake/cache under the tmp root
    return target


@pytest.fixture
def stub(monkeypatch):
    s = _Stub(["m1", "m2"])
    monkeypatch.setattr(ProviderClientFactory, "from_config", lambda d, **k: s)
    return s


def _seed_profile(name: str = "p") -> None:
    # Use a non-openai provider: these tests exercise the cache mechanism, which
    # is provider-agnostic, and `openai` now routes through OpenAIAutoClient
    # (bypassing the from_config stub). anthropic keeps the simple stub path.
    asyncio.run(auth.login(name, "anthropic", base_url="http://x", api_key="k"))


def test_cache_hit_skips_network(home, stub):
    _seed_profile()
    asyncio.run(auth.cached_models("p"))
    after_first = stub.calls
    second = asyncio.run(auth.cached_models("p"))
    assert second == ["m1", "m2"]
    assert stub.calls == after_first  # no second fetch


def test_miss_fetches_and_writes_back(home, stub):
    _seed_profile()
    after_login = stub.calls
    models = asyncio.run(auth.cached_models("p"))
    assert models == ["m1", "m2"]
    # one live fetch for the cache miss (the login fetch is separate)
    assert stub.calls == after_login + 1
    raw = json.loads((home / "cache" / "models_cache.json").read_text())
    assert raw["p"]["models"] == ["m1", "m2"]
    assert isinstance(raw["p"]["fetched_at"], (int, float))


def test_stale_entry_triggers_refetch(home, stub):
    _seed_profile()
    asyncio.run(auth.cached_models("p", ttl=10))
    auth.invalidate_models_cache("p")
    asyncio.run(auth.cached_models("p", ttl=10))
    # one fetch on seed login + one cache fetch + one refetch after invalidate
    assert stub.calls == 3


def test_profiles_are_isolated_keys(home, stub):
    _seed_profile("a")
    _seed_profile("b")
    asyncio.run(auth.cached_models("a"))
    asyncio.run(auth.cached_models("b"))
    raw = json.loads((home / "cache" / "models_cache.json").read_text())
    assert set(raw) == {"a", "b"}


def test_corrupt_cache_is_non_fatal(home, stub, monkeypatch):
    _seed_profile()
    cache_file = home / "cache" / "models_cache.json"
    cache_file.write_text("{ not json", encoding="utf-8")
    models = asyncio.run(auth.cached_models("p"))
    assert models == ["m1", "m2"]  # re-fetched cleanly
    # and the file was rewritten as valid JSON
    json.loads(cache_file.read_text())


def test_non_numeric_fetched_at_falls_through_to_refetch(home, stub):
    """A cache entry whose ``fetched_at`` is a non-numeric (e.g. string) is
    treated as stale: cached_models falls through to a live list_models fetch
    and rewrites the cache with a fresh, numeric fetched_at.
    """
    _seed_profile()
    cache_file = home / "cache" / "models_cache.json"
    # Seed a corrupt entry: valid JSON, but fetched_at is a string (the kind of
    # value float(entry.get("fetched_at", 0)) would have silently coerced).
    cache_file.write_text(
        json.dumps({"p": {"models": ["stale"], "fetched_at": "not-a-number"}}),
        encoding="utf-8",
    )
    after_seed = stub.calls
    models = asyncio.run(auth.cached_models("p"))
    # live fetch happened (fell through the freshness check) ...
    assert models == ["m1", "m2"]
    assert stub.calls == after_seed + 1
    # ... and the cache was rewritten with a numeric fetched_at.
    raw = json.loads(cache_file.read_text())
    assert raw["p"]["models"] == ["m1", "m2"]
    assert isinstance(raw["p"]["fetched_at"], (int, float))


def test_invalidate_all(home, stub):
    _seed_profile("a")
    _seed_profile("b")
    asyncio.run(auth.cached_models("a"))
    asyncio.run(auth.cached_models("b"))
    auth.invalidate_models_cache()
    assert json.loads((home / "cache" / "models_cache.json").read_text()) == {}


# ---------------------------------------------------------------------------
# supports_responses: cached per-profile Responses-API probe decision
# ---------------------------------------------------------------------------


def test_get_responses_support_unknown_returns_none(home, stub):
    _seed_profile("p")
    assert auth.get_responses_support("p") is None  # no entry / no field


def test_set_then_get_responses_support(home, stub):
    _seed_profile("p")
    auth.set_responses_support("p", True)
    assert auth.get_responses_support("p") is True
    auth.set_responses_support("p", False)
    assert auth.get_responses_support("p") is False


def test_set_responses_support_preserves_models_and_fetched_at(home, stub):
    _seed_profile("p")
    asyncio.run(auth.cached_models("p"))  # populates models + fetched_at
    raw_before = json.loads((home / "cache" / "models_cache.json").read_text())
    auth.set_responses_support("p", True)
    raw_after = json.loads((home / "cache" / "models_cache.json").read_text())
    assert raw_after["p"]["supports_responses"] is True
    assert raw_after["p"]["models"] == raw_before["p"]["models"]
    assert raw_after["p"]["fetched_at"] == raw_before["p"]["fetched_at"]


def test_models_ttl_refresh_wipes_responses_support(home, stub):
    """A models refresh rewrites the whole entry, dropping the probe flag.

    This is intended: models changed ⇒ re-probe. The coupling is documented on
    get_responses_support and asserted here so it can't drift silently.
    """
    _seed_profile("p")
    auth.set_responses_support("p", True)
    assert auth.get_responses_support("p") is True
    # A models-cache miss (e.g. TTL expiry → invalidate → re-fetch) drops it.
    auth.invalidate_models_cache("p")
    assert auth.get_responses_support("p") is None
