"""Layered model registry: models.dev data + manual overrides + aliases.

Layers, consulted in order on every lookup:

1. **models.dev** (data, generated): a frozen, filtered dump of models.dev's
   ``api.json`` — see :mod:`sake.provider.models_dev` and
   ``scripts/sync_model_registry.py``. Carries context window, output cap,
   reasoning efforts, capability bits, and per-token pricing. Only
   tool-calling chat models are kept, keyed by raw model id for
   first-party and gateway providers alike (first-party wins collisions
   at sync time, because callers pass the raw configured id).
2. **Overrides** (curated, code): ``ModelInfo`` partials layered over the
   data — brand labels (``zai`` for ``glm-*``) and per-model opinions
   (``default_reasoning``).
3. **Aliases** (shortcuts): ``opus`` → ``claude-opus-4-8``. Resolved before
   lookup.

Field-level merge: an override's *explicitly provided* fields win; the rest
fall through. "Absent" is tracked separately from "set to the field
default", so ``supports_vision=False`` turns a capability off while
``provider_label="zai"`` alone preserves the data layer's values.

The data layer loads lazily on first lookup and fails soft: missing or
malformed JSON logs and falls back to an empty mapping.

The footer's ``(<label>) model-id`` rendering goes: override's
``provider_label``, then data ``provider_kind`` through
:data:`_PROVIDER_LABELS`, then the provider client's enum-based label,
then ``None``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, fields, replace
from datetime import date, timedelta
from functools import cache
from importlib import resources
from typing import Any

from sake.provider.models_dev import clear_models_dev_cache, load_models_dev
from sake.provider.types.enums import Provider, ReasoningLevel

log = logging.getLogger(__name__)

# Provider enum values and models.dev provider keys → footer label.
_PROVIDER_LABELS: dict[str, str] = {
    Provider.OPENAI: "openai",
    Provider.ANTHROPIC: "anthropic",
    Provider.GOOGLE: "google",
    "deepseek": "deepseek",
    "xai": "xai",
    "mistral": "mistral",
    "groq": "groq",
    "cohere": "cohere",
    "cerebras": "cerebras",
    "moonshotai": "moonshotai",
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
    "input_cost_per_token": None,
    "output_cost_per_token": None,
    "cache_read_input_token_cost": None,
    "reasoning_efforts": None,
}


@dataclass(frozen=True)
class ModelInfo:
    """Known metadata for one model id.

    ``_UNSET`` fields are *absent*; ``__post_init__`` records passed fields in
    ``_explicit`` (merge can tell absent from set-to-default) and normalizes
    the rest to ``_FIELD_DEFAULTS``. ``UNKNOWN`` defaults never falsely
    advertise a capability.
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
    (it costs tokens + latency), enabled via TOML ``reasoning`` or ``/effort``.
    ponytail: this is the knob; populate per-model defaults only when one is
    clearly wanted."""

    provider_kind: str | None = field(default=_UNSET)
    """Raw models.dev provider key (e.g. ``"openai"``, ``"google"``).
    Distinct from ``provider_label`` (a sake display choice) — this is
    upstream's classification and survives any rebranding."""

    supports_function_calling: bool = field(default=_UNSET)
    """Whether the model accepts a ``tools=[…]`` request."""

    supports_response_schema: bool = field(default=_UNSET)
    """Whether the model honours a JSON / structured-output schema."""

    supports_reasoning: bool = field(default=_UNSET)
    """Whether the model accepts a reasoning / thinking parameter."""

    supports_vision: bool = field(default=_UNSET)
    """Whether the model accepts image parts."""

    supports_prompt_caching: bool = field(default=_UNSET)
    """Whether the model supports prompt caching."""

    input_cost_per_token: float | None = field(default=_UNSET)
    """USD per input token. Captured for a future session-cost panel; not
    rendered yet."""

    output_cost_per_token: float | None = field(default=_UNSET)
    """USD per output token. Captured for a future session-cost panel."""

    cache_read_input_token_cost: float | None = field(default=_UNSET)
    """USD per cache-read input token, when prompt caching is supported."""

    reasoning_efforts: tuple[str, ...] | None = field(default=_UNSET)
    """Reasoning effort levels the model accepts, when known."""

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


# Manual overrides, layered *over* the data layer; partial entries are fine.
_OVERRIDES: dict[str, ModelInfo] = {
    "glm-4.6": ModelInfo(provider_label="zai"),
    "glm-5": ModelInfo(provider_label="zai"),
    "glm-5.1": ModelInfo(provider_label="zai"),
}

# Sentinel returned when a model id is not in the registry.
UNKNOWN = ModelInfo()

_SOURCE_PACKAGE = "sake.provider.model_data"
_SOURCE_FILE = "SOURCE.md"

_INT_FIELDS = (("context", "context_window"), ("output", "max_tokens"))
_BOOL_FIELDS = (
    "supports_function_calling",
    "supports_response_schema",
    "supports_reasoning",
    "supports_prompt_caching",
)
_COST_FIELDS = (
    "input_cost_per_token",
    "output_cost_per_token",
    "cache_read_input_token_cost",
)


def _models_dev_to_model_info(entry: dict[str, object]) -> ModelInfo | None:
    kwargs: dict[str, object] = {}
    for src, dst in _INT_FIELDS:
        value = entry.get(src)
        if isinstance(value, int) and not isinstance(value, bool):
            kwargs[dst] = value
    for name in _BOOL_FIELDS:
        if isinstance(entry.get(name), bool):
            kwargs[name] = entry[name]
    for name in _COST_FIELDS:
        value = entry.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            kwargs[name] = value
    if isinstance(entry.get("provider_kind"), str):
        kwargs["provider_kind"] = entry["provider_kind"]
    efforts = entry.get("efforts")
    if isinstance(efforts, list) and all(isinstance(v, str) for v in efforts):
        kwargs["reasoning_efforts"] = tuple(efforts)
    if isinstance(entry.get("vision"), bool):
        kwargs["supports_vision"] = entry["vision"]
    if not kwargs:
        return None
    return ModelInfo(**kwargs)  # type: ignore[arg-type]


@cache
def _load_models_dev() -> dict[str, ModelInfo]:
    out: dict[str, ModelInfo] = {}
    for model_id, entry in load_models_dev().items():
        info = _models_dev_to_model_info(entry)
        if info is not None:
            out[model_id] = info
    return out


def clear_model_registry_cache() -> None:
    """Drop the in-process data caches; the next lookup re-reads the bundle."""
    _load_models_dev.cache_clear()
    clear_models_dev_cache()


def snapshot_date() -> date | None:
    """Capture date recorded in ``model_data/SOURCE.md``, ``None`` if unreadable."""
    try:
        text = (
            resources.files(_SOURCE_PACKAGE)
            .joinpath(_SOURCE_FILE)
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


def _merge(base: ModelInfo, over: ModelInfo) -> ModelInfo:
    """Field-level override: every *explicitly provided* field on ``over`` wins.

    Absent fields fall through to ``base``. An explicit value wins even when it
    equals the field default (``supports_vision=False``, ``max_tokens=None``),
    so an override can deliberately turn a capability or limit off.
    """
    if not over._explicit:
        return base
    updates = {name: getattr(over, name) for name in over._explicit}
    merged = replace(base, **updates)
    # ``replace`` re-passes every field, which would mark the result fully
    # explicit; keep only the fields that genuinely came from a layer.
    object.__setattr__(merged, "_explicit", base._explicit | over._explicit)
    return merged


# Shortcuts; a spec that isn't a key passes through unchanged.
_ALIASES: dict[str, str] = {
    "opus": "claude-opus-4-8",
    "sonnet": "claude-sonnet-4-6",
}


def resolve_alias(name: str) -> str:
    """Map a shortcut (``opus``) to its concrete model id, else return as-is."""
    return _ALIASES.get(name, name)


def lookup(model: str | None) -> ModelInfo:
    """Return :class:`ModelInfo` for ``model``, or :data:`UNKNOWN` if not listed.

    Layered: models.dev data first, then the override's explicitly provided
    fields layered on top. ``model=None`` (no model selected yet) always
    returns ``UNKNOWN`` so callers fall back cleanly rather than rendering a
    window for a phantom model.
    """
    if not model:
        return UNKNOWN
    base = _load_models_dev().get(model)
    over = _OVERRIDES.get(model)
    if over is None:
        return base if base is not None else UNKNOWN
    if base is None:
        return over
    return _merge(base, over)


_REASONING_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")


def clamp_reasoning(model: str, effort: str) -> str:
    """Clamp ``effort`` to the levels ``model`` is known to accept."""
    supported = lookup(model).reasoning_efforts
    if not supported or effort in supported or effort not in _REASONING_ORDER:
        return effort
    rank = _REASONING_ORDER.index(effort)
    ranked = [level for level in supported if level in _REASONING_ORDER]
    below = [level for level in ranked if _REASONING_ORDER.index(level) < rank]
    if below:
        return max(below, key=_REASONING_ORDER.index)
    return min(ranked, key=_REASONING_ORDER.index) if ranked else effort


def effort_levels(model: str | None) -> tuple[ReasoningLevel, ...]:
    """Return the levels a person can choose for ``model``, lowest first.

    Empty when the model is known not to think. ``NONE`` is listed only for
    models that accept it as a level.
    """
    info = lookup(model)
    if info.reasoning_efforts:
        return tuple(lv for lv in ReasoningLevel if lv in info.reasoning_efforts)
    if "supports_reasoning" in info._explicit and not info.supports_reasoning:
        return ()
    return tuple(lv for lv in ReasoningLevel if lv is not ReasoningLevel.NONE)


def fit_effort(model: str | None, level: ReasoningLevel) -> ReasoningLevel:
    """Return ``level``, or the closest one below it that ``model`` offers."""
    levels = [lv for lv in effort_levels(model) if lv is not ReasoningLevel.NONE]
    if level is ReasoningLevel.NONE or level in levels or not levels:
        return level
    order = list(ReasoningLevel)
    below = [lv for lv in levels if order.index(lv) < order.index(level)]
    return below[-1] if below else levels[0]


def default_reasoning(model: str | None) -> ReasoningLevel:
    """Override's level, else low for a reasoning model, else none."""
    info = lookup(model)
    if info.default_reasoning is not None:
        return info.default_reasoning
    return ReasoningLevel.LOW if info.supports_reasoning else ReasoningLevel.NONE


def vision_support(model: str | None) -> bool | None:
    """Return True if known vision-capable, False if known non-vision, else None."""
    info = lookup(model)
    if info is UNKNOWN or "supports_vision" not in info._explicit:
        return None
    return info.supports_vision


def known_model_ids() -> list[str]:
    """Sorted union of data-layer ids and override keys.

    Used by ``/model`` as the fallback completion list when a profile's
    ``auth.list_models`` is empty.
    """
    return sorted(set(_load_models_dev()) | set(_OVERRIDES))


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
    "clamp_reasoning",
    "clear_model_registry_cache",
    "default_reasoning",
    "effort_levels",
    "fit_effort",
    "is_snapshot_stale",
    "known_model_ids",
    "lookup",
    "provider_label",
    "resolve_alias",
    "snapshot_date",
    "vision_support",
]
