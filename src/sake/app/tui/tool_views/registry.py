"""ToolViewRegistry — maps tool names to renderers, with a default fallback."""

from __future__ import annotations

from sake.app.tui.tool_views.bash import BashRenderer
from sake.app.tui.tool_views.default import DefaultRenderer
from sake.app.tui.tool_views.run_code import RunCodeRenderer
from sake.app.tui.tool_views.view import ToolViewRenderer


class ToolViewRegistry:
    """Registry mapping tool names to ToolViewRenderer instances."""

    def __init__(self) -> None:
        self._renderers: dict[str, ToolViewRenderer] = {}
        self._default: ToolViewRenderer | None = None

    def set_default(self, renderer: ToolViewRenderer) -> None:
        """Set the renderer used when no specific registration exists."""
        self._default = renderer

    def register(self, tool_name: str, renderer: ToolViewRenderer) -> None:
        """Register a renderer for a specific tool name."""
        self._renderers[tool_name] = renderer

    def get(self, tool_name: str) -> ToolViewRenderer:
        """Return the renderer for tool_name, falling back to the default."""
        renderer = self._renderers.get(tool_name)
        if renderer is not None:
            return renderer
        if self._default is not None:
            return self._default
        msg = f"No renderer registered for tool {tool_name!r} and no default set"
        raise KeyError(msg)


# Module-level singleton
default_registry = ToolViewRegistry()
default_registry.set_default(DefaultRenderer())
default_registry.register("bash", BashRenderer())
default_registry.register("run_code", RunCodeRenderer())

__all__ = ["ToolViewRegistry", "default_registry"]
