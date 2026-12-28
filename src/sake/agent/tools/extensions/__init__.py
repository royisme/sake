"""Optional tool extensions registered outside the four core tools."""

from sake.agent.tools.extensions.code_search import (
    CodeSearchInput,
    code_search_available,
    code_search_definition,
)
from sake.agent.tools.extensions.web import (
    ReadUrlInput,
    WebSearchInput,
    read_url_available,
    read_url_definition,
    web_search_definition,
)
from sake.agent.tools.registry import ToolRegistry

__all__ = [
    "CodeSearchInput",
    "ReadUrlInput",
    "WebSearchInput",
    "code_search_available",
    "code_search_definition",
    "read_url_available",
    "read_url_definition",
    "register_available_extensions",
    "web_search_definition",
]


def register_available_extensions(registry: ToolRegistry) -> list[str]:
    """Register each extension whose availability predicate returns True.

    Returns the list of tool names that were registered.
    A missing dependency (e.g. no ``rg`` on PATH) causes that tool to be
    silently skipped rather than exposing a broken stub to the model.
    """
    registered: list[str] = []
    candidates = [
        (read_url_available, read_url_definition),
        (code_search_available, code_search_definition),
    ]
    for available, definition_fn in candidates:
        if available():
            defn = definition_fn()
            registry.register(defn)
            registered.append(defn.name)
    return registered
