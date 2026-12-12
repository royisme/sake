"""Host lifecycle state machine: NEW → STARTING → STARTED → STOPPING → STOPPED.

``AgentHost.start()``/``stop()`` delegate here. Transitions run under the
host's lifecycle lock so concurrent callers (e.g. ``ServerHost`` plus an ACP
``_ensure_started``) start each service at most once, and a partial-start
failure rolls the already-started services back in reverse order.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from enum import StrEnum
from typing import TYPE_CHECKING

from sake.host.control_ops import drain_all

if TYPE_CHECKING:
    from sake.host.runtime import AgentHost

logger = logging.getLogger(__name__)


class HostLifecycle(StrEnum):
    NEW = "new"
    STARTING = "starting"
    STARTED = "started"
    STOPPING = "stopping"
    STOPPED = "stopped"


async def run_start(host: AgentHost) -> None:
    """Start every service at most once; roll back in reverse on failure.

    Concurrent callers wait on the lifecycle lock and then no-op. The state is
    one-way: a STOPPED host does not restart.
    """
    async with host._lifecycle_lock:
        if host._lifecycle is not HostLifecycle.NEW:
            return
        host._lifecycle = HostLifecycle.STARTING
        started: list = []
        try:
            for svc in host.services:
                await svc.start(host)
                started.append(svc)
        except BaseException:
            host._started_services.extend(started)
            for svc in reversed(started):
                with suppress(Exception):
                    await svc.stop()
            host._lifecycle = HostLifecycle.STOPPED
            raise
        host._started_services.extend(started)
        host._lifecycle = HostLifecycle.STARTED


async def run_stop(host: AgentHost) -> None:
    """Stop the started services once, drain all live turns, close session
    resources (MCP fleets), mark STOPPED.

    Only services whose ``start`` returned are stopped — a never-started
    service has nothing to tear down. Concurrent callers wait for the
    in-flight drain, then no-op. Ingress closes (``_stopping``) before
    services stop so submissions are rejected for the whole shutdown.
    """
    async with host._lifecycle_lock:
        if host._lifecycle is HostLifecycle.STOPPED:
            return
        host._lifecycle = HostLifecycle.STOPPING
        host._stopping = True
        for svc in host._started_services:
            with suppress(Exception):
                await svc.stop()
        await drain_all(host)
        await close_session_resources(host)
        host._lifecycle = HostLifecycle.STOPPED


async def close_session_resources(host: AgentHost) -> None:
    """Close every loaded session's MCP fleet and background jobs (duck-typed:
    the host never imports ``sake.capability``)."""
    for session in list(host._sessions.values()):
        close_all = getattr(getattr(session, "mcp_manager", None), "close_all", None)
        if close_all is not None:
            try:
                await close_all()
            except Exception:
                logger.warning(
                    "mcp close failed for %s", session.record.meta.id, exc_info=True
                )
        aclose_jobs = getattr(getattr(session, "job_manager", None), "aclose", None)
        if aclose_jobs is not None:
            try:
                await aclose_jobs()
            except Exception:
                logger.warning(
                    "job close failed for %s", session.record.meta.id, exc_info=True
                )
