"""TUI tool-call view package.

Provides ToolCallView (Textual widget), ToolCallViewData (frozen state carrier),
ToolViewRegistry (renderer dispatch), and the module-level default_registry.
"""

from sake.app.tui.tool_views.registry import ToolViewRegistry, default_registry
from sake.app.tui.tool_views.view import ToolCallView, ToolCallViewData

__all__ = [
    "ToolCallView",
    "ToolCallViewData",
    "ToolViewRegistry",
    "default_registry",
]
