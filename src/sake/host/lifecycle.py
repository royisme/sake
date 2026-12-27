"""Host lifecycle state machine: NEW → STARTING → STARTED → STOPPING → STOPPED.

``AgentHost.start()``/``stop()`` delegate here. Transitions run under the
host's lifecycle lock so concurrent callers (e.g. ``ServerHost`` plus an ACP
``_ensure_started``) start each service at most once, and a partial-start
failure rolls the already-started services back in reverse order.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from contextlib import suppress
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from sake.host.control_ops import drain_all

if TYPE_CHECKING:
    from sake.host.runtime import AgentHost

logger = logging.getLogger(__name__)

_closed_resources: dict[int, tuple[weakref.ReferenceType, set[str]]] = {}
_stop_tasks: dict[int, tuple[weakref.ReferenceType, asyncio.Task[None]]] = {}
_close_tasks: dict[
    tuple[int, str], tuple[weakref.ReferenceType, asyncio.Task[None]]
] = {}


def _closed_attrs(obj: object) -> set[str]:
    key = id(obj)
    entry = _closed_resources.get(key)
    if entry is None or entry[0]() is not obj:
        try:
            ref = weakref.ref(obj, lambda _ref, k=key: _closed_resources.pop(k, None))
        except TypeError:
            return set()
        entry = (ref, set())
        _closed_resources[key] = entry
    return entry[1]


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


def _stop_task(host: AgentHost) -> asyncio.Task[None]:
    key = id(host)
    entry = _stop_tasks.get(key)
    if entry is not None and entry[0]() is host and not entry[1].done():
        return entry[1]
    try:
        ref = weakref.ref(host, lambda _ref, k=key: _stop_tasks.pop(k, None))
    except TypeError:
        return asyncio.create_task(_run_stop(host))
    task = asyncio.create_task(_run_stop(host))
    _stop_tasks[key] = (ref, task)
    return task


async def run_stop(host: AgentHost) -> None:
    # Shielded: cancelling this caller must not abort the shared teardown;
    # a retry awaits the same in-flight task and observes its result.
    await asyncio.shield(_stop_task(host))


async def _run_stop(host: AgentHost) -> None:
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
        while host._started_services:
            svc = host._started_services.pop(0)
            try:
                await svc.stop()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("service stop failed", exc_info=True)
        await drain_all(host)
        await close_session_resources(host)
        host._lifecycle = HostLifecycle.STOPPED


async def _close_once(session: object, attr: str, closer: Any) -> None:
    key = (id(session), attr)
    entry = _close_tasks.get(key)
    if entry is not None and entry[0]() is session and not entry[1].done():
        await asyncio.shield(entry[1])
        return
    try:
        ref = weakref.ref(session, lambda _ref, k=key: _close_tasks.pop(k, None))
    except TypeError:
        await closer()
        return
    task = asyncio.ensure_future(closer())
    _close_tasks[key] = (ref, task)
    await asyncio.shield(task)


async def close_one_session_resources(session: object) -> None:
    """Close one session's MCP fleet, jobs, codemode, and context-mode resources."""
    sid = getattr(getattr(getattr(session, "record", None), "meta", None), "id", "?")
    closed = _closed_attrs(session)
    for attr, method in (
        ("mcp_manager", "close_all"),
        ("job_manager", "aclose"),
        ("codemode", "aclose"),
        ("context_mode", "aclose"),
    ):
        if attr in closed:
            continue
        target = getattr(session, attr, None)
        closer = getattr(target, method, None) if target is not None else None
        if closer is None:
            continue
        # Mark closed only after the shielded close completes: a caller
        # cancelled mid-close re-awaits the same task on retry.
        try:
            await _close_once(session, attr, closer)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("%s close failed for %s", attr, sid, exc_info=True)
            closed.add(attr)
        else:
            closed.add(attr)


async def close_session_resources(host: AgentHost) -> None:
    """Close every loaded and recently-evicted session's resources."""
    from sake.host.control_ops import drain_evicted_cleanups

    for session in list(host._sessions.values()):
        await close_one_session_resources(session)
    await drain_evicted_cleanups(host)
