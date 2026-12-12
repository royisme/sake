"""Typed route union — the single source of truth for 'what is on screen.'

Phase 1 plumbing: the route value exists but no Screen dispatch yet.
Screens are added in Phase 2 (SessionScreen) and Phase 4 (modals).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SessionRoute:
    """The main chat screen (default on launch)."""

    session_id: str | None = None


@dataclass(frozen=True)
class HomeRoute:
    """Home / session picker (future — currently unused)."""


Route = SessionRoute | HomeRoute
# Modal routes (LoginRoute, TrustRoute, SessionsRoute) are added in Phase 4
# when the modal screens that consume them are built.


def navigate(app: object, route: Route) -> None:
    """Record the current route on the app.

    Phase 1 stub: records the value only.  Phase 2 adds push_screen dispatch.
    The ``app`` parameter is typed as ``object`` until SessionScreen exists;
    Phase 2 narrows it to ``SakeApp``.
    """
    app._current_route = route  # type: ignore[attr-defined]
