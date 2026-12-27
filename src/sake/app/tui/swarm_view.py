"""TUI-side SwarmNotification adapter: owner-view rendering + kill cancels.

The adapter holds the ``SakeApp`` reference only — widgets are queried lazily,
never cached — so notifications survive session switches and host rebuilds.
Raw worker tokens stay on the worker's own tape; only neutral summaries are
rendered, and only when the owner view is the active session (otherwise a
lightweight toast). Killing a worker fails closed its queued approvals.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from sake.swarm.notifications import NotificationKind, SwarmNotification
from sake.swarm.service import SwarmService

if TYPE_CHECKING:
    from sake.app.tui.app import SakeApp


class SwarmViewAdapter:
    """Render swarm notifications in the owner view; cancel killed workers."""

    def __init__(self, app: SakeApp) -> None:
        self._app = app
        self._attached: set[int] = set()
        self._services: list[SwarmService] = []
        self._unsubscribe: list[Callable[[], None]] = []

    def sync(self) -> None:
        """Subscribe to every swarm service on the host not yet attached."""
        host = self._app.host
        if host is None:
            return
        for service in getattr(host, "services", ()):
            if isinstance(service, SwarmService) and id(service) not in self._attached:
                self._attached.add(id(service))
                self._services.append(service)
                self._unsubscribe.append(
                    service.notifier.subscribe(self._on_notification)
                )
                service.state_change_sink = self._on_state_change

    def _on_state_change(self, _member: Any) -> None:
        app = self._app

        def refresh() -> None:
            from sake.app.tui import ui_sync

            controller = getattr(app, "controller", None)
            if controller is not None:
                controller._refresh_task_tree()
                ui_sync.sync_chrome(controller)

        with contextlib.suppress(Exception):
            app.call_after_refresh(refresh)

    def close(self) -> None:
        """Unsubscribe from every service and drop all adapter state."""
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe.clear()
        for service in self._services:
            if service.state_change_sink == self._on_state_change:
                service.state_change_sink = None
        self._services.clear()
        self._attached.clear()

    async def _on_notification(self, notification: SwarmNotification) -> None:
        app = self._app
        if notification.kind == NotificationKind.MEMBER_KILLED:
            app._ask_queue.cancel_session(notification.member_sid)
        if app.active_session_id != notification.owner_sid:
            app.notify(notification.summary)
            return
        await app._append_message("system", notification.summary)


__all__ = ["SwarmViewAdapter"]
