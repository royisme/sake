"""Built-in provider registrations.

Importing this package registers providers by import path only. The concrete SDK
wrappers are imported when a caller actually asks the factory for that provider.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from sake.provider.client import ProviderClientFactory
from sake.provider.types.enums import Provider

_CLIENT_IMPORTS = {
    "AnthropicProvider": "sake.provider.clients.anthropic:AnthropicProvider",
    "GoogleProvider": "sake.provider.clients.google:GoogleProvider",
    "OpenAIProvider": "sake.provider.clients.openai:OpenAIProvider",
    "OpenAIResponsesProvider": (
        "sake.provider.clients.openai_responses:OpenAIResponsesProvider"
    ),
}

ProviderClientFactory.register_lazy(
    Provider.ANTHROPIC,
    _CLIENT_IMPORTS["AnthropicProvider"],
)
ProviderClientFactory.register_lazy(Provider.GOOGLE, _CLIENT_IMPORTS["GoogleProvider"])
ProviderClientFactory.register_lazy(Provider.OPENAI, _CLIENT_IMPORTS["OpenAIProvider"])
ProviderClientFactory.register_lazy(
    Provider.OPENAI_RESPONSES,
    _CLIENT_IMPORTS["OpenAIResponsesProvider"],
)

if TYPE_CHECKING:
    from sake.provider.clients.anthropic import AnthropicProvider
    from sake.provider.clients.google import GoogleProvider
    from sake.provider.clients.openai import OpenAIProvider
    from sake.provider.clients.openai_responses import OpenAIResponsesProvider


def __getattr__(name: str) -> Any:
    """Load provider classes on demand for direct imports."""
    import_path = _CLIENT_IMPORTS.get(name)
    if import_path is None:
        raise AttributeError(name)
    module_name, _, attr = import_path.partition(":")
    return getattr(import_module(module_name), attr)


__all__ = [
    "AnthropicProvider",
    "GoogleProvider",
    "OpenAIProvider",
    "OpenAIResponsesProvider",
]
