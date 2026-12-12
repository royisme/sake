"""Layered model registry: snapshot data + manual overrides + aliases.

Overview
--------

Three layers, consulted in order on every lookup:

1. **Snapshot** (data, generated): a frozen, filtered dump of LiteLLM's
   ``model_prices_and_context_window_backup.json`` — see
   :mod:`sake.provider.model_data` and ``scripts/sync_model_registry.py``.
   This layer carries context window, output cap, capability bits, and
   pricing for every model id LiteLLM ships under our provider allowlist.

2. **Overrides** (curated, code): a small dict of ``ModelInfo`` partials
   that *layer over* the snapshot. Used for facts the snapshot can't
   carry — sake-specific bare ids (e.g. ``claude-opus-4-8`` while
   LiteLLM ships ``anthropic/claude-opus-4-8``), brand labels (``zai``
   for ``glm-*``), and per-model opinions (``default_reasoning``).

3. **Aliases** (shortcuts): ``opus`` → ``claude-opus-4-8`` for terse agent
   specs. Resolved before lookup.

Field-level merge: the override's *explicitly provided* fields win; the rest
fall through to the snapshot. "Absent" is tracked separately from "set to
the field default", so an override saying ``supports_vision=False`` or
``max_tokens=None`` turns the snapshot value off, while an override that
only says ``provider_label="zai"`` preserves the snapshot's
``max_input_tokens`` instead of clobbering it.

Fail-soft load
--------------

The snapshot is loaded lazily on first lookup. If the bundled JSON is
missing, malformed, or partially garbage, the loader logs and falls back
to an empty mapping; ``UNKNOWN`` is returned for everything not in the
overrides. This keeps editable installs (where the snapshot may not yet
have been generated) and broken builds (where the JSON shipped wrong)
from breaking the runtime.

Provider labels
---------------

The footer's ``(<label>) model-id`` rendering goes:

1. Override's ``provider_label`` (manual rebrand: ``glm-* → zai``).
2. Snapshot's ``provider_kind`` mapped through :data:`_PROVIDER_LABELS`.
3. The provider client's enum-based label.
4. ``None`` (no parenthesized prefix).

See ``docs/tasks/model-registry-sync-plan.md`` §R3 for the full design.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, fields, replace
from datetime import date, timedelta
from functools import cache
from importlib import resources
from typing import Any

from sake.provider.types.enums import Provider, ReasoningLevel

log = logging.getLogger(__name__)

# Provider enum type → short display label for the footer's ``(<label>)`` prefix.
# Keys are the enum *values* (strings) so callers can pass either. Snapshot's
# ``provider_kind`` is also funneled through this map for the second-tier
# label fallback (see module docstring).
_PROVIDER_LABELS: dict[str, str] = {
    Provider.OPENAI: "openai",
    Provider.ANTHROPIC: "anthropic",
    Provider.GOOGLE: "google",
    # Snapshot provider_kind values — kept in sync with the allowlist in
    # ``scripts/sync_model_registry.py``.
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "google",
    "deepseek": "deepseek",
    "xai": "xai",
    "mistral": "mistral",
    "groq": "groq",
    "cohere_chat": "cohere",
    "cerebras": "cerebras",
    "moonshot": "moonshot",
    "zai": "zai",
    "perplexity": "perplexity",
    "openrouter": "openrouter",
}


_UNSET: Any = object()
"""Sentinel for a ``ModelInfo`` field the caller did not provide."""

_FIELD_DEFAULTS: dict[str, Any] = {
    "context_window": None,
    "provider_label": None,
    "max_tokens": None,
    "default_reasoning": None,
    "provider_kind": None,
    "supports_function_calling": False,
    "supports_response_schema": False,
    "supports_reasoning": False,
    "supports_vision": False,
    "supports_prompt_caching": False,
    "deprecated_at": None,
    "input_cost_per_token": None,
    "output_cost_per_token": None,
    "cache_read_input_token_cost": None,
}


@dataclass(frozen=True)
class ModelInfo:
    """Known metadata for one model id.

    Existing fields drive the statusbar / harness today (R0). Capability
    bits and pricing fields (R2) are populated when the data is sourced
    from the bundled LiteLLM snapshot — see :mod:`sake.provider.model_data`.
    A missing model returns :data:`UNKNOWN` whose new fields default to
    ``False`` / ``None``, so callers checking a positive capability must
    branch defensively (the conservative default never falsely advertises
    a capability).

    Fields declared with the ``_UNSET`` default are *absent* unless the caller
    passes them; ``__post_init__`` records which were passed in ``_explicit``
    (so the merge can tell "absent" from "explicitly set to the default") and
    then normalizes the untouched ones to the documented defaults.
    """

    context_window: int | None = field(default=_UNSET)
    """Max input+output tokens, if known. ``None`` → use the caller default."""

    provider_label: str | None = field(default=_UNSET)
    """Override the provider type label (e.g. a proxy brand). ``None`` → inherit."""

    max_tokens: int | None = field(default=_UNSET)
    """Default max output tokens for this model. ``None`` → the client's floor.
    Sized to leave headroom above the thinking budget so reasoning can be turned
    on without the provider rejecting the request."""

    default_reasoning: ReasoningLevel | None = field(default=_UNSET)
    """Per-model default thinking effort, used when no profile/runtime value is
    set. ``None`` → off. Left ``None`` for every model in v1: thinking is opt-in
    (it costs tokens + latency), enabled via TOML ``reasoning`` or ``/reasoning``.
    ponytail: this is the knob; populate per-model defaults only when one is
    clearly wanted."""

    # --- R2 additions (populated from the LiteLLM snapshot) ----------------

    provider_kind: str | None = field(default=_UNSET)
    """Raw upstream ``litellm_provider`` (e.g. ``"openai"``, ``"gemini"``).
    Distinct from ``provider_label`` (a sake display choice) — this is
    upstream's classification and survives any rebranding."""

    supports_function_calling: bool = field(default=_UNSET)
    """Whether the model accepts a ``tools=[…]`` request. R6 may pre-flight
    on this; the carve-out for ``UNKNOWN`` keeps unsynced models working."""

    supports_response_schema: bool = field(default=_UNSET)
    """Whether the model honours a JSON / structured-output schema. Used by
    the goal-judge (G1) to choose between ``response_format`` and a
    free-form JSON parse fallback."""

    supports_reasoning: bool = field(default=_UNSET)
    """Whether the model accepts a reasoning / thinking parameter. Gates
    the ``/reasoning`` exposure in the TUI."""

    supports_vision: bool = field(default=_UNSET)
    """Whether the model accepts image parts."""

    supports_prompt_caching: bool = field(default=_UNSET)
    """Whether the model supports prompt caching."""

    deprecated_at: str | None = field(default=_UNSET)
    """``YYYY-MM-DD`` when the upstream marks this model as deprecated.
    Used to surface a soft warning when a model is past its date."""

    input_cost_per_token: float | None = field(default=_UNSET)
    """USD per input token. Captured for a future session-cost panel; not
    rendered yet."""

    output_cost_per_token: float | None = field(default=_UNSET)
    """USD per output token. Captured for a future session-cost panel."""

    cache_read_input_token_cost: float | None = field(default=_UNSET)
    """USD per cache-read input token, when prompt caching is supported."""

    #: Names of the fields the caller passed explicitly. Not part of equality.
    _explicit: frozenset[str] = field(
        default=frozenset(), init=False, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        provided = frozenset(
            f.name
            for f in fields(self)
            if f.name != "_explicit" and getattr(self, f.name) is not _UNSET
        )
        for name, default in _FIELD_DEFAULTS.items():
            if getattr(self, name) is _UNSET:
                object.__setattr__(self, name, default)
        object.__setattr__(self, "_explicit", provided)


# Manual overrides, layered *over* the snapshot. Keep tiny: only what the
# snapshot can't or shouldn't carry — sake-specific bare ids, brand
# rebrands, and per-model opinions. Field-level merge means partial
# entries are fine (a ``provider_label="zai"`` doesn't clobber the
# snapshot's ``max_input_tokens``).
_OVERRIDES: dict[str, ModelInfo] = {
    # --- OpenAI: snapshot ships these. Override pins our preferred
    # max_tokens (16_000 leaves headroom above the HIGH thinking budget
    # of 4096; the snapshot's 16_384 is also fine but we want a frozen
    # value the harness can rely on regardless of upstream drift).
    "gpt-4o": ModelInfo(context_window=128_000, max_tokens=16_000),
    "gpt-4o-mini": ModelInfo(context_window=128_000, max_tokens=16_000),
    "gpt-5": ModelInfo(context_window=400_000, max_tokens=32_000),
    # --- Anthropic --- (sake uses bare underscore-style ids; LiteLLM
    # ships prefixed ids like ``anthropic/claude-opus-4-5``. These bare
    # ids are sake-private, so the override carries the full data.)
    "claude-opus-4-8": ModelInfo(
        context_window=200_000, max_tokens=16_000, supports_vision=True
    ),
    "claude-sonnet-4-8": ModelInfo(
        context_window=200_000, max_tokens=16_000, supports_vision=True
    ),
    # --- Google --- (snapshot uses ``gemini/gemini-2.5-flash``; the bare
    # ids are sake-private here too.)
    "gemini-2.5-flash": ModelInfo(
        context_window=1_000_000, max_tokens=16_000, supports_vision=True
    ),
    "gemini-2.5-pro": ModelInfo(
        context_window=2_000_000, max_tokens=16_000, supports_vision=True
    ),
    # --- zai / GLM (OpenAI-compatible proxy) ---
    "glm-4.6": ModelInfo(context_window=128_000, provider_label="zai"),
    "glm-5": ModelInfo(context_window=128_000, provider_label="zai"),
    "glm-5.1": ModelInfo(context_window=128_000, provider_label="zai"),
}

# Sentinel returned when a model id is not in the registry.
UNKNOWN = ModelInfo()


# --- Snapshot loader (lazy, fail-soft) ---------------------------------


_SNAPSHOT_PACKAGE = "sake.provider.model_data"
_SNAPSHOT_FILE = "litellm.json"
_SNAPSHOT_SOURCE_FILE = "SOURCE.md"

# LiteLLM-field → ``ModelInfo`` field. Every key here MUST be in
# ``KEEP_FIELDS`` of ``scripts/sync_model_registry.py`` so the snapshot
# actually carries the data.
_SNAPSHOT_FIELD_MAP: dict[str, str] = {
    "max_input_tokens": "context_window",
    "max_output_tokens": "max_tokens",
    "litellm_provider": "provider_kind",
    "supports_function_calling": "supports_function_calling",
    "supports_response_schema": "supports_response_schema",
    "supports_reasoning": "supports_reasoning",
    "supports_vision": "supports_vision",
    "supports_prompt_caching": "supports_prompt_caching",
    "deprecation_date": "deprecated_at",
    "input_cost_per_token": "input_cost_per_token",
    "output_cost_per_token": "output_cost_per_token",
    "cache_read_input_token_cost": "cache_read_input_token_cost",
}


def _entry_to_model_info(entry: dict[str, object]) -> ModelInfo | None:
    """Hydrate one snapshot entry into a ``ModelInfo``. Returns ``None``
    on bad input (the loader skips it with a debug log)."""
    kwargs: dict[str, object] = {}
    for src, dst in _SNAPSHOT_FIELD_MAP.items():
        if src not in entry:
            continue
        value = entry[src]
        # Type checks per dst field (defensive — the snapshot is generated
        # by the sync script but may be edited by hand in a pinch).
        if dst in (
            "context_window",
            "max_tokens",
        ) and not isinstance(value, int):
            continue
        if dst.startswith("supports_") and not isinstance(value, bool):
            continue
        if dst.startswith(
            ("input_cost_", "output_cost_", "cache_read_")
        ) and not isinstance(value, (int, float)):
            continue
        if dst in ("provider_kind", "deprecated_at") and not isinstance(value, str):
            continue
        kwargs[dst] = value
    if not kwargs:
        return None
    try:
        return ModelInfo(**kwargs)  # type: ignore[arg-type]
    except TypeError as exc:
        log.debug("snapshot entry rejected: %s", exc)
        return None


@cache
def _load_snapshot() -> dict[str, ModelInfo]:
    """Read the bundled snapshot once and hydrate to ``ModelInfo``.

    Fail-soft: missing file → ``{}``, malformed JSON → ``{}``, malformed
    entries → skipped (with a debug log). The runtime never raises out
    of import or first lookup because of a snapshot problem.
    """
    try:
        text = (
            resources.files(_SNAPSHOT_PACKAGE)
            .joinpath(_SNAPSHOT_FILE)
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
        log.warning("model snapshot not found (%s); falling back to empty", exc)
        return {}

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        log.warning("model snapshot is malformed (%s); falling back to empty", exc)
        return {}

    if not isinstance(data, dict):
        log.warning("model snapshot is not a dict; falling back to empty")
        return {}

    out: dict[str, ModelInfo] = {}
    for model_id, entry in data.items():
        if not isinstance(entry, dict):
            continue
        info = _entry_to_model_info(entry)
        if info is not None:
            out[model_id] = info
    return out


def clear_model_registry_cache() -> None:
    """Drop the in-process snapshot cache; the next lookup re-reads the bundle."""
    _load_snapshot.cache_clear()


def snapshot_date() -> date | None:
    """Capture date recorded in ``model_data/SOURCE.md``, ``None`` if unreadable."""
    try:
        text = (
            resources.files(_SNAPSHOT_PACKAGE)
            .joinpath(_SNAPSHOT_SOURCE_FILE)
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
        log.warning("model snapshot provenance not found (%s)", exc)
        return None
    match = re.search(r"^- Captured: `(\d{4}-\d{2}-\d{2})", text, re.MULTILINE)
    if match is None:
        return None
    try:
        return date.fromisoformat(match.group(1))
    except ValueError:
        return None


def is_snapshot_stale(*, max_age_days: int = 180, today: date | None = None) -> bool:
    """``True`` when the bundled snapshot is older than ``max_age_days``.

    Unknown provenance is not reported stale. ``today`` is injectable so a
    caller can evaluate against a fixed date instead of the wall clock.
    """
    captured = snapshot_date()
    if captured is None:
        return False
    return (today or date.today()) - captured > timedelta(days=max_age_days)


# --- Merging -----------------------------------------------------------


def _merge(base: ModelInfo, over: ModelInfo) -> ModelInfo:
    """Field-level override: every *explicitly provided* field on ``over`` wins.

    Absent fields fall through to ``base``. An explicit value wins even when it
    equals the field default (``supports_vision=False``, ``max_tokens=None``),
    so an override can deliberately turn a snapshot capability or limit off
    instead of only being able to raise it.
    """
    if not over._explicit:
        return base
    updates = {name: getattr(over, name) for name in over._explicit}
    merged = replace(base, **updates)
    # ``replace`` re-passes every field, which would mark the result fully
    # explicit; keep only the fields that genuinely came from a layer.
    object.__setattr__(merged, "_explicit", base._explicit | over._explicit)
    return merged


# Convenience shortcuts → concrete ids, for agent definitions / sub-agent specs
# (e.g. ``model: opus``). Keep tiny; a spec that isn't a key passes through
# unchanged, so concrete ids and ``profile@model`` still work.
_ALIASES: dict[str, str] = {
    "opus": "claude-opus-4-8",
    "sonnet": "claude-sonnet-4-8",
}


def resolve_alias(name: str) -> str:
    """Map a shortcut (``opus``) to its concrete model id, else return as-is."""
    return _ALIASES.get(name, name)


def lookup(model: str | None) -> ModelInfo:
    """Return :class:`ModelInfo` for ``model``, or :data:`UNKNOWN` if not listed.

    Layered: snapshot data first, then the override's explicitly provided
    fields layered on top. ``model=None`` (no model selected yet) always
    returns ``UNKNOWN`` so callers fall back cleanly rather than rendering a
    window for a phantom model.
    """
    if not model:
        return UNKNOWN
    base = _load_snapshot().get(model)
    over = _OVERRIDES.get(model)
    if over is None:
        return base if base is not None else UNKNOWN
    if base is None:
        return over
    return _merge(base, over)


def vision_support(model: str | None) -> bool | None:
    """Return True if known vision-capable, False if known non-vision, else None."""
    info = lookup(model)
    if info is UNKNOWN or "supports_vision" not in info._explicit:
        return None
    return info.supports_vision


def known_model_ids() -> list[str]:
    """Sorted union of snapshot ids and override keys.

    Used by ``/model`` as the fallback completion list when a profile's
    ``auth.list_models`` is empty. Returns the *full* set sake knows
    something about — including the ~430 LiteLLM-catalogued ids.
    """
    return sorted(set(_load_snapshot()) | set(_OVERRIDES))


def provider_label(provider_type: str | Provider | None) -> str | None:
    """Resolve a provider type to its display label, or ``None`` if unknown.

    ``provider_type`` is the ``Provider`` enum value (or the enum itself) read
    from ``ProviderClient.METADATA.name`` / ``config.provider``. Returns ``None``
    for unrecognised types so the renderer omits the ``(<label>)`` prefix.
    """
    if provider_type is None:
        return None
    key = (
        provider_type.value
        if isinstance(provider_type, Provider)
        else str(provider_type)
    )
    return _PROVIDER_LABELS.get(key)


__all__ = [
    "UNKNOWN",
    "ModelInfo",
    "clear_model_registry_cache",
    "is_snapshot_stale",
    "known_model_ids",
    "lookup",
    "provider_label",
    "resolve_alias",
    "snapshot_date",
    "vision_support",
]
