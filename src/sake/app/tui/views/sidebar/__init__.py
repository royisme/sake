"""Sidebar region widgets for the interactive TUI."""

from sake.app.tui.views.sidebar.layout import (
    SidebarLayout,
    SidebarMode,
    compute_sidebar_layout,
)
from sake.app.tui.views.sidebar.rows import SidebarRow, TaskRow, flatten_tasks
from sake.app.tui.views.sidebar.state import SidebarState, SidebarTab
from sake.app.tui.views.sidebar.workspace import WorkspaceSidebar

SidebarView = WorkspaceSidebar

__all__ = [
    "SidebarLayout",
    "SidebarMode",
    "SidebarRow",
    "SidebarState",
    "SidebarTab",
    "SidebarView",
    "TaskRow",
    "WorkspaceSidebar",
    "compute_sidebar_layout",
    "flatten_tasks",
]
