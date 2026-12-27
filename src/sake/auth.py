"""Login + model-discovery service backing the ``/login`` and ``/switch`` flows.

A *profile* is one user-named provider configuration: a name (e.g. ``openrouter``)
mapped to a provider type plus its credentials. The same provider type can back
many profiles. UI-agnostic: the TUI slash commands are thin wrappers over these.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sake import config
from sake.provider.client import ProviderClient, ProviderClientFactory
from sake.provider.model_registry import lookup
from sake.provider.types.provider_config import ProviderConfig


@dataclass(frozen=True)
class ModelCatalogResult:
    """Local model catalog resolved for one profile without network I/O."""

    models: list[str]
    source: Literal["configured", "cache", "live", "active_only", "empty"]
    stale: bool = False
    error: str | None = None


def client_for_profile(name: str, model: str | None = None) -> ProviderClient:
    """Build a client from a saved profile's type + credentials.

    Non-mutating: reads the named profile from ``auth.json`` and builds a client
    for it without touching the current selection (``settings.json``). This is
    the seam a sub-agent uses to run on a different ``profile@model`` than the
    parent. Raises ``KeyError`` if ``name`` is not a saved profile.

    For ``provider: "openai"`` the client auto-selects Responses vs Chat
    Completions per endpoint: a cached probe result routes straight to the
    concrete client; an unknown result builds :class:`OpenAIAutoClient`, which
    probes on the first call and persists the decision to the per-profile cache.
    """
    profile = config.load_auth().profiles.get(name)
    if profile is None:
        msg = f"Unknown profile: {name!r}"
        raise KeyError(msg)
    data: dict[str, Any] = {"provider": profile.provider}
    if model:
        data["model"] = model
    overrides = {"base_url": profile.base_url, "api_key": profile.api_key}

    if profile.provider == "openai":
        cached = get_responses_support(name)
        if cached is True:
            # Endpoint probed to serve /responses — go straight to Responses.
            return ProviderClientFactory.from_config(
                {**data, "provider": "openai-responses"}, **overrides
            )
        if cached is False:
            # Endpoint probed to lack /responses — go straight to Chat.
            return ProviderClientFactory.from_config(data, **overrides)
        # Unknown: probe on first use, persist the decision to the cache.
        import asyncio

        from sake.provider.clients.openai_auto import OpenAIAutoClient

        # Resolve the config the same way from_config would (overrides + env
        # defaults), then hand the resolved config to the auto client.
        updates = {k: v for k, v in overrides.items() if v is not None}
        factory = ProviderClientFactory(data)
        resolved = ProviderConfig.model_validate(
            {**factory.config.model_dump(), **updates}
        )
        ProviderClientFactory._apply_metadata_defaults(resolved)

        async def _persist(supports: bool) -> None:
            await asyncio.to_thread(set_responses_support, name, supports)

        return OpenAIAutoClient(resolved, on_route_decided=_persist)

    return ProviderClientFactory.from_config(data, **overrides)


async def login(
    name: str,
    provider: str,
    *,
    base_url: str | None,
    api_key: str | None,
) -> list[str]:
    """Validate a new profile, persist it under ``name``, and return its models.

    ``provider`` is the type (openai / anthropic / google). Validation is the
    ``list_models`` call itself: a bad key raises here, before anything is saved.
    Providers without a models endpoint return ``[]`` (the caller then prompts
    for a custom model id).
    """
    client = ProviderClientFactory.from_config(
        {"provider": provider},
        base_url=base_url,
        api_key=api_key,
    )
    models = await client.list_models()
    auth = config.load_auth()
    auth.profiles[name] = config.Profile(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
    )
    config.save_auth(auth)
    return models


async def list_models(name: str) -> list[str]:
    """Re-fetch the model list for a saved profile (used by ``/switch``)."""
    return await client_for_profile(name).list_models()


# Cache TTL: a model catalogue rarely changes, so a week of on-disk cache keeps
# repeated ``/switch`` / ``/models`` from hitting the provider every time.
# ponytail: no LRU/eviction — profile count is small and a stale entry just
# costs one re-fetch. Tighten only if the cache file grows unbounded.
_MODELS_CACHE_TTL = 7 * 24 * 60 * 60


def _models_cache_path() -> Path:
    return config.cache_dir() / "models_cache.json"


def _load_models_cache() -> dict[str, dict[str, object]]:
    path = _models_cache_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        # Corrupt cache is non-fatal: drop it and re-fetch.
        return {}
    return raw if isinstance(raw, dict) else {}


def _save_models_cache(store: dict[str, dict[str, object]]) -> None:
    _models_cache_path().write_text(json.dumps(store, indent=2), encoding="utf-8")


def peek_cached_models(
    name: str, *, ttl: int = _MODELS_CACHE_TTL
) -> tuple[list[str], bool]:
    """Read cached models for ``name`` from disk without network I/O."""
    entry = _load_models_cache().get(name)
    if not isinstance(entry, dict):
        return [], False
    raw_models = entry.get("models")
    if not isinstance(raw_models, list):
        return [], False
    models = [cleaned for item in raw_models if (cleaned := str(item).strip())]
    fetched_at = entry.get("fetched_at")
    is_fresh = (
        isinstance(fetched_at, int | float)
        and not isinstance(fetched_at, bool)
        and (time.time() - fetched_at) < ttl
    )
    return models, is_fresh


async def refresh_models(name: str) -> list[str]:
    """Fetch live models for ``name`` and overwrite its cache entry."""
    models = await list_models(name)
    store = _load_models_cache()
    store[name] = {"models": models, "fetched_at": time.time()}
    _save_models_cache(store)
    return models


async def cached_models(name: str, *, ttl: int = _MODELS_CACHE_TTL) -> list[str]:
    """Return models for ``name``, served from an on-disk TTL cache when fresh."""
    models, is_fresh = peek_cached_models(name, ttl=ttl)
    if is_fresh:
        return models
    return await refresh_models(name)


def resolve_profile_models_fast(
    name: str,
    *,
    active_model: str | None = None,
    ttl: int = _MODELS_CACHE_TTL,
) -> ModelCatalogResult:
    """Resolve known models for ``name`` from local state only (0 network I/O)."""
    profile = config.load_auth().profiles.get(name)
    configured = (
        [cleaned for m in profile.models if (cleaned := m.strip())]
        if profile is not None
        else []
    )
    cached, is_fresh = peek_cached_models(name, ttl=ttl)
    active = active_model.strip() if active_model and active_model.strip() else None

    seen: set[str] = set()
    ordered: list[str] = []
    used_configured = False
    used_cache = False
    used_active = False

    for model in configured:
        if model not in seen:
            seen.add(model)
            ordered.append(model)
            used_configured = True

    for model in cached:
        if model not in seen:
            seen.add(model)
            ordered.append(model)
            used_cache = True

    if active and active not in seen:
        seen.add(active)
        ordered.append(active)
        used_active = True

    if used_configured:
        source: Literal["configured", "cache", "live", "active_only", "empty"] = (
            "configured"
        )
    elif used_cache:
        source = "cache"
    elif used_active:
        source = "active_only"
    else:
        source = "empty"

    return ModelCatalogResult(
        models=ordered,
        source=source,
        stale=used_cache and not is_fresh,
    )


def list_all_configured_models(
    *,
    active_profile: str | None = None,
    active_model: str | None = None,
) -> list[tuple[str, str, str]]:
    """List ``(profile, model, source)`` across saved profiles, active first."""
    profiles = config.load_auth().profiles
    if not profiles:
        return []
    ordered_names: list[str] = []
    if active_profile and active_profile in profiles:
        ordered_names.append(active_profile)
    for name in profiles:
        if name != active_profile:
            ordered_names.append(name)

    cache_store = _load_models_cache()
    active = active_model.strip() if active_model and active_model.strip() else None
    results: list[tuple[str, str, str]] = []

    for name in ordered_names:
        profile = profiles[name]
        seen: set[str] = set()
        for raw_model in profile.models:
            model = raw_model.strip()
            if model and model not in seen:
                seen.add(model)
                results.append((name, model, "configured"))

        entry = cache_store.get(name)
        raw_cached = entry.get("models") if isinstance(entry, dict) else None
        if isinstance(raw_cached, list):
            for item in raw_cached:
                model = str(item).strip()
                if model and model not in seen:
                    seen.add(model)
                    results.append((name, model, "cache"))

        if name == active_profile and active and active not in seen:
            seen.add(active)
            results.append((name, active, "active_only"))

    return results


def effective_context_window(profile_name: str | None, model: str | None) -> int | None:
    """Resolve context window: model override -> profile -> registry -> None."""
    if profile_name:
        profile = config.load_auth().profiles.get(profile_name)
        if profile is not None:
            if model and model in profile.model_windows:
                override = profile.model_windows[model]
                if override > 0:
                    return override
            if profile.context_window is not None and profile.context_window > 0:
                return profile.context_window
    if model:
        return lookup(model).context_window
    return None


def set_profile_models(name: str, models: list[str]) -> list[str]:
    """Set the explicit model allowlist on ``name``, preserving order."""
    store = config.load_auth()
    profile = store.profiles.get(name)
    if profile is None:
        msg = f"Unknown profile: {name!r}"
        raise KeyError(msg)
    cleaned = list(dict.fromkeys(m.strip() for m in models if m.strip()))
    profile.models = cleaned
    config.save_auth(store)
    return cleaned


def set_profile_context_window(
    name: str,
    window: int | None,
    *,
    model: str | None = None,
) -> None:
    """Set or clear the context window on ``name`` (or one model under it)."""
    if window is not None and window <= 0:
        msg = f"Context window must be positive: {window}"
        raise ValueError(msg)
    store = config.load_auth()
    profile = store.profiles.get(name)
    if profile is None:
        msg = f"Unknown profile: {name!r}"
        raise KeyError(msg)
    if model is not None:
        key = model.strip()
        if not key:
            msg = "Model name must not be empty"
            raise ValueError(msg)
        if window is None:
            profile.model_windows.pop(key, None)
        else:
            profile.model_windows[key] = window
    else:
        profile.context_window = window
    config.save_auth(store)


def remove_profile(name: str) -> bool:
    """Remove ``name`` from ``auth.json`` and drop its cached models."""
    store = config.load_auth()
    if name not in store.profiles:
        return False
    del store.profiles[name]
    config.save_auth(store)
    invalidate_models_cache(name)
    return True


def invalidate_models_cache(name: str | None = None) -> None:
    """Drop ``name``'s entry (or the whole cache when ``name`` is None)."""
    if name is None:
        _save_models_cache({})
        return
    store = _load_models_cache()
    if store.pop(name, None) is not None:
        _save_models_cache(store)


def get_responses_support(name: str) -> bool | None:
    """Return the cached "does this endpoint serve /responses" decision.

    ``None`` means "not probed yet" (no entry, or the entry predates the
    ``supports_responses`` field). ``True``/``False`` is the probed answer.
    Coupled to the models cache entry on purpose: a models-TTL refresh rewrites
    the whole entry (see ``cached_models``), which also drops this flag →
    re-probes. That is the desired behaviour (models changed ⇒ re-probe).
    """
    entry = _load_models_cache().get(name)
    if not isinstance(entry, dict):
        return None
    value = entry.get("supports_responses")
    return bool(value) if isinstance(value, bool) else None


def set_responses_support(name: str, supports: bool) -> None:
    """Record the probed ``/responses`` support for ``name``'s endpoint.

    Writes onto the existing entry without touching ``models``/``fetched_at``
    (creates a minimal entry if none exists yet).
    """
    store = _load_models_cache()
    entry = store.get(name)
    if not isinstance(entry, dict):
        entry = {"models": [], "fetched_at": 0.0}
    entry["supports_responses"] = supports
    store[name] = entry
    _save_models_cache(store)


def select_model(name: str, model: str) -> None:
    """Persist the current profile/model selection, keeping other prefs intact."""
    prefs = config.load_prefs()
    prefs.profile = name
    prefs.model = model
    config.save_prefs(prefs)


def select_role(slot: str, spec: str | None) -> None:
    """Persist a role->model assignment to GLOBAL prefs (clear when spec is None)."""
    prefs = config.load_prefs()
    if spec:
        prefs.role_models[slot] = spec
    else:
        prefs.role_models.pop(slot, None)
    config.save_prefs(prefs)


def current_client() -> ProviderClient:
    """Build a client from the saved selection, raising if nothing is selected."""
    prefs = config.load_prefs()
    if not prefs.profile or not prefs.model:
        msg = "No model selected; run /login then /switch first"
        raise RuntimeError(msg)
    return client_for_profile(prefs.profile, prefs.model)
