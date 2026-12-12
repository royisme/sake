"""Local Web Control Plane (``sake ui``): composition root and process lifecycle."""

from __future__ import annotations

import asyncio
import signal
import webbrowser
from contextlib import suppress
from pathlib import Path

from sake.config import project_dir
from sake.server.web_ui.gateway import WebUiChannel
from sake.server.web_ui.routes import ControlPlaneDeps, EvolveActionHandler, Router
from sake.server.web_ui.sse import SseBroker
from sake.session.query import SessionQuery


async def serve_control_plane(
    workspace: Path,
    *,
    port: int,
    swarm_dir: Path | None = None,
    evolve_handler: EvolveActionHandler | None = None,
    open_browser: bool = True,
) -> None:
    """Serve until SIGINT/SIGTERM, printing the tokenized URL."""
    router = Router(
        ControlPlaneDeps(
            session_query=SessionQuery((root := project_dir(workspace)) / "sessions"),
            eval_runs_dir=root / "eval" / "runs",
            evolution_root=root / "evolution",
            swarm_dir=swarm_dir,
            evolve_handler=evolve_handler,
            workspace=workspace,
            event_broker=SseBroker(),
        )
    )
    browser_tasks: list[asyncio.Task[bool]] = []

    def _on_bound(bound: str) -> None:
        router.bound = bound
        print(f"sake ui listening on {channel.url}", flush=True)
        if open_browser:
            browser_tasks.append(
                asyncio.create_task(asyncio.to_thread(webbrowser.open, channel.url))
            )

    channel = WebUiChannel(router, port=port, on_bound=_on_bound)
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError, RuntimeError):
            asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    try:
        await router.start()
        await channel.start(stop)
    finally:
        if browser_tasks:
            await asyncio.gather(*browser_tasks, return_exceptions=True)
        await router.stop()
