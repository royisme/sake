"""TUI host adoption — build/adopt the in-process AgentHost for mount.

Extracted from ``SessionController.mount`` to keep the controller under the
500-line module budget: the controller owns *which* runtime gets built (trust
gate, sinks, welcome); this helper ensures an ``AgentHost`` exists and the
active session is registered in it. Lifecycle ownership lives on the app
(``SakeApp.host_tui_owned``); composition stays app-side.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from sake import config
from sake.host import AgentHost, HostConfig
from sake.host.scheduler import (
    build_scheduler_service,
    job_from_config,
    make_heartbeat_gate,
)

if TYPE_CHECKING:
    from sake.app.tui.app import SakeApp


def default_session_factory(_runtime: Any = None) -> Any:
    """Return the interactive session factory for the in-process host."""
    from sake.app.build import build_app_runtime

    return partial(build_app_runtime, interactive=True)


def _session_factory(_runtime: Any) -> Any:
    return default_session_factory(_runtime)


def ensure_host(app: SakeApp) -> AgentHost:
    """Build an AgentHost over the active runtime if none was injected.

    Mutates ``app.host`` when no host was injected at construction. Call
    after ``app.runtime`` is populated; returns the (now guaranteed non-None)
    host so the caller has a typed handle.
    """
    assert app.runtime is not None
    if app.host is None:
        app.host = AgentHost(
            workspace=app.workspace,
            store=app.runtime.store,
            provider=app.provider or app.runtime.provider,
            ask_user=app.ask_user,
            session_factory=_session_factory(app.runtime),
            config=HostConfig(),
        )
        prefs = config.effective_prefs(app.workspace)
        jobs = [job_from_config(jc) for jc in prefs.scheduler_jobs]
        svc = build_scheduler_service(
            jobs, should_fire=make_heartbeat_gate(app.host.get_session)
        )
        if svc is not None:
            app.host.services.append(svc)
    host: AgentHost = app.host
    return host
