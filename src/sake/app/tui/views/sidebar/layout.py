"""Pure sidebar width rules for the current viewport."""

from dataclasses import dataclass
from typing import Literal

SidebarMode = Literal["hidden", "overview", "expanded"]


@dataclass(frozen=True)
class SidebarLayout:
    """Resolved sidebar geometry for one viewport width."""

    visible: bool
    overlay: bool
    width: int | None
    full_body: bool


def compute_sidebar_layout(mode: SidebarMode, viewport_width: int) -> SidebarLayout:
    """Return the sidebar geometry for ``mode`` at ``viewport_width`` columns."""
    if mode == "hidden":
        return SidebarLayout(visible=False, overlay=False, width=0, full_body=False)
    if mode == "overview":
        if viewport_width >= 112:
            return SidebarLayout(
                visible=True,
                overlay=False,
                width=min(40, max(32, viewport_width - 80)),
                full_body=False,
            )
        if viewport_width >= 80:
            return SidebarLayout(
                visible=True,
                overlay=True,
                width=min(40, max(32, viewport_width - 8)),
                full_body=False,
            )
        return SidebarLayout(visible=True, overlay=True, width=None, full_body=True)
    if viewport_width >= 160:
        return SidebarLayout(
            visible=True,
            overlay=False,
            width=viewport_width // 2,
            full_body=False,
        )
    if viewport_width >= 134:
        return SidebarLayout(
            visible=True,
            overlay=False,
            width=min(viewport_width - 80, max(int(viewport_width * 0.4), 54)),
            full_body=False,
        )
    if viewport_width >= 80:
        return SidebarLayout(
            visible=True,
            overlay=True,
            width=max(int(viewport_width * 0.6), min(viewport_width - 4, 60)),
            full_body=False,
        )
    return SidebarLayout(visible=True, overlay=True, width=None, full_body=True)


__all__ = ["SidebarLayout", "SidebarMode", "compute_sidebar_layout"]
