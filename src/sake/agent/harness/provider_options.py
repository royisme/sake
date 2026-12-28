"""Provider request option resolution for an agent session."""

from __future__ import annotations

from typing import Any, Protocol

from sake import config
from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.types import ReasoningLevel


class ProviderOptionsHost(Protocol):
    """Session slice for resolving provider request options.

    ``effective_reasoning`` / ``effective_max_tokens`` are facade methods this
    module calls back into, so they appear here as bound methods. Structural.
    """

    provider: ProviderClient | None
    model: str | None
    _reasoning_override: ReasoningLevel | None

    def effective_reasoning(self) -> ReasoningLevel: ...
    def effective_max_tokens(self) -> int | None: ...


def effective_reasoning(owner: ProviderOptionsHost) -> ReasoningLevel:
    """Resolve the effort: this session > saved for the model > profile > default."""
    level = owner._reasoning_override or saved_effort(owner.model)
    if level is None and owner.provider is not None:
        level = owner.provider.config.reasoning
    if level is None:
        return model_registry.default_reasoning(owner.model)
    return model_registry.fit_effort(owner.model, level)


def saved_effort(model: str | None) -> ReasoningLevel | None:
    """Return the level ``/effort`` saved for ``model``."""
    saved = config.load_prefs().model_effort.get(model) if model else None
    return ReasoningLevel(saved) if saved else None


def effective_max_tokens(owner: ProviderOptionsHost) -> int | None:
    """Resolve max output tokens: profile config > registry > client floor."""
    if owner.provider is not None and owner.provider.config.max_tokens is not None:
        return owner.provider.config.max_tokens
    return model_registry.lookup(owner.model).max_tokens


def provider_request_kwargs(owner: ProviderOptionsHost) -> dict[str, Any]:
    """Translate effective session options to provider-specific kwargs."""
    if owner.provider is None:
        return {}
    return owner.provider.request_options(
        reasoning=owner.effective_reasoning(),
        max_tokens=owner.effective_max_tokens(),
    )


def set_reasoning(owner: ProviderOptionsHost, level: ReasoningLevel | None) -> None:
    """Set the runtime reasoning override."""
    owner._reasoning_override = level
