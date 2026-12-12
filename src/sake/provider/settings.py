"""Config-file support: load named provider profiles from TOML.

Example ``sake.toml``::

    default = "openai"

    [providers.openai]
    model = "gpt-5.5"
    # api_key resolved from $OPENAI_API_KEY via provider metadata

    [providers.anthropic]
    model = "claude-opus-4-8"
    base_url = "https://my-proxy.example.com"
    reasoning = "medium"   # off|low|medium|high; omit → registry default (off)
    max_tokens = 16000     # omit → registry/client default

The profile name defaults to the provider name, so ``[providers.openai]`` needs no
explicit ``provider`` field. Use a distinct name plus an explicit ``provider`` for
multiple profiles of the same backend (e.g. ``[providers.openai-prod]`` with
``provider = "openai"``).
"""

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sake.provider.client import ProviderClient, ProviderClientFactory
from sake.provider.exceptions import ProviderError
from sake.provider.types.provider_config import ProviderConfig


class Settings(BaseModel):
    """A loaded config file: named provider profiles plus an optional default."""

    default: str | None = None
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Settings":
        """Load and validate a TOML config file."""
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        settings = cls.model_validate(raw)
        # Default each profile's provider to its profile name when unset.
        for name, config in settings.providers.items():
            if not config.provider:
                config.provider = name
        return settings

    def client(self, name: str | None = None, **overrides: Any) -> ProviderClient:
        """Build a client for a profile name or a ``provider@model`` spec.

        ``name`` falls back to ``default``. If it matches a configured profile,
        that profile is used; otherwise it is treated as a ``provider@model`` spec.
        """
        target = name or self.default
        if not target:
            msg = "No profile specified and no default configured"
            raise ProviderError(msg)

        if target in self.providers:
            return ProviderClientFactory.from_config(
                self.providers[target], **overrides
            )
        return ProviderClientFactory.from_spec(target, **overrides)
