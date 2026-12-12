"""Model resolution for swarm members; credentials are never persisted."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from sake.provider.client import ProviderClient


@dataclass(frozen=True)
class ResolvedModel:
    """A validated provider/model binding for one member."""

    client: ProviderClient
    auth_profile: str
    model_id: str
    request_kwargs: dict[str, Any] = field(default_factory=dict)


class ModelResolver(Protocol):
    """Resolves a model spec into a client binding; raises on invalid specs.

    The resolver is constructor-injected by the composition root; the swarm
    persists only ``(auth_profile, model_id)``, never client credentials.
    """

    def __call__(self, model_spec: str) -> ResolvedModel: ...
