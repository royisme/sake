from pydantic import BaseModel

from sake.provider.types.enums import Provider


class ProviderMetadata(BaseModel):
    """Static metadata describing an LLM provider.

    This is code-defined, capability-level information about a provider (as opposed
    to ``ProviderConfig``, which holds the runtime settings for one client
    instance). The factory reads ``env_key`` / ``env_api_base`` to auto-resolve
    credentials from the environment in ``from_spec``.
    """

    name: Provider | str

    # Credential / endpoint resolution
    env_key: str | None = None
    """Environment variable that holds the API key (e.g. ``ANTHROPIC_API_KEY``)."""
    env_api_base: str | None = None
    """Environment variable that holds a custom base URL, if supported."""
    default_base_url: str | None = None
