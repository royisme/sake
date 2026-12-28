"""Command-line entry points for sake."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from sake import __version__, auth
from sake import log as sake_log
from sake.cli_harness import LiveEvolveHandler, register_harness_cli
from sake.cli_harness_run import app as harness_app
from sake.cli_telegram import telegram_app
from sake.config import TelegramPolicy, load_auth, project_dir

if TYPE_CHECKING:
    from sake.host import AgentHost
    from sake.session import FileTapeStore

app = typer.Typer(
    name="sake",
    help="Interactive coding agent with CLI and Textual TUI entry points.",
    no_args_is_help=False,
)
app.add_typer(harness_app, name="harness")
app.add_typer(telegram_app, name="telegram")
register_harness_cli(app)


def __getattr__(name: str) -> Any:
    """Resolve ``SakeApp`` on first use so the CLI never imports Textual early."""
    if name == "SakeApp":
        from sake.app.tui import SakeApp

        return SakeApp
    raise AttributeError(name)


def version_callback(value: bool) -> None:
    """Print the package version and exit."""
    if value:
        typer.echo(__version__)
        raise typer.Exit


@app.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            callback=version_callback,
            help="Show version and exit.",
        ),
    ] = None,
    continue_latest: Annotated[
        bool,
        typer.Option("--continue", help="Resume the newest saved session."),
    ] = False,
    resume: Annotated[
        str | None,
        typer.Option("--resume", help="Resume a specific session id."),
    ] = None,
    tui: Annotated[
        bool,
        typer.Option(
            "--tui",
            help="Launch the full-screen Textual TUI (default; overrides "
            "SAKE_UI=inline).",
        ),
    ] = False,
    inline: Annotated[
        bool,
        typer.Option(
            "--inline",
            help="Launch the primary-buffer inline CLI instead of the full-screen TUI.",
        ),
    ] = False,
    add_dir: Annotated[
        list[Path] | None,
        typer.Option("--add-dir", help="Read-only external file or directory."),
    ] = None,
) -> None:
    """Launch the full-screen Textual TUI unless a subcommand is selected."""
    if ctx.invoked_subcommand is not None:
        return
    workspace = Path.cwd()
    add_dirs = tuple(add_dir or ())
    env_ui = os.environ.get("SAKE_UI", "").strip().lower()
    if inline or (not tui and env_ui == "inline"):
        from sake.app.inline import run_inline_app

        run_inline_app(
            workspace=workspace,
            session_id=resume,
            continue_latest=continue_latest,
            add_dirs=add_dirs,
        )
        return
    # ponytail: keep Textual's default mouse=True so click-to-focus and
    # scroll wheel work normally. Copy is still available via the
    # `ctrl+shift+c` binding in app.py (uses Textual's get_selected_text +
    # OSC52 clipboard — works in any modern terminal without drag-select).
    from sake.app.tui import SakeApp
    from sake.app.welcome import exit_banner

    tui_app = SakeApp(
        workspace=workspace,
        session_id=resume,
        continue_latest=continue_latest,
        add_dirs=add_dirs,
    )
    tui_app.run()
    # The transcript vanishes with the alternate screen, so repeat it here.
    if banner := exit_banner(tui_app.runtime):
        typer.echo(banner)


@app.command()
def login(
    profile: Annotated[
        str,
        typer.Argument(help="Profile name, e.g. openrouter or work-claude."),
    ],
    provider: Annotated[
        str,
        typer.Option("--provider", "-p", help="Provider type."),
    ] = "openai",
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model id to select after login."),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Optional provider base URL."),
    ] = None,
) -> None:
    """Validate and save a provider profile, then select a model."""
    api_key = typer.prompt("API key", hide_input=True, default="", show_default=False)
    models = asyncio.run(
        auth.login(
            profile,
            provider,
            base_url=base_url,
            api_key=api_key or None,
        ),
    )
    selected = model or _prompt_model(models)
    auth.select_model(profile, selected)
    typer.echo(f"Saved {profile}@{selected}")


@app.command()
def serve(
    channel: Annotated[
        str,
        typer.Option("--channel", "-c", help="Channel to serve. 'acp' or 'telegram'."),
    ] = "acp",
    workspace: Annotated[
        Path | None,
        typer.Option(
            "--workspace", "-w", help="Default profile dir (defaults to cwd)."
        ),
    ] = None,
) -> None:
    """Run sake as a resident server speaking a channel protocol.

    C-H6: serve composes one shared ``AgentHost`` + a ``ServerHost`` coordinator
    that owns ordered start/stop and signal handling. ACP runs as a channel
    inside the coordinator. Telegram (C-C) registers here too.
    """
    if channel not in ("acp", "telegram"):
        raise typer.BadParameter(
            f"unknown channel: {channel} (expected 'acp' or 'telegram')"
        )
    # The server layer (server/) must not import sake.app.* — so the app-side
    # composition root and command dispatcher are injected here, at the layer
    # boundary. cli.py is the composition root, so this adds no new edge.
    from sake.app.build import build_app_runtime
    from sake.app.commands import SlashCommandRouter

    # Telegram-specific env validation happens BEFORE asyncio.run so the user
    # gets a clean BadParameter error, not a traceback inside the event loop.
    tg_token: str | None = None
    tg_policy: TelegramPolicy | None = None
    if channel == "telegram":
        tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        if not tg_token:
            tg_token = (load_auth().telegram_bot_token or "").strip()
        if not tg_token:
            raise typer.BadParameter(
                "TELEGRAM_BOT_TOKEN not set and no token saved"
                " - run: sake telegram setup"
            )
        tg_policy = _build_telegram_policy(workspace)

    async def _run() -> None:
        from sake.host import AgentHost, HostConfig
        from sake.server.session import attach_scheduler_service
        from sake.session import FileTapeStore

        ws = (workspace or Path.cwd()).resolve()
        # Project-scoped store: the TUI and ``sake serve`` for one workspace
        # must read/write the same session tapes.
        store = FileTapeStore(project_dir(ws) / "sessions")
        host = AgentHost(
            workspace=ws,
            store=store,
            session_factory=build_app_runtime,
            config=HostConfig(),
        )
        # The scheduler must hang off the host the coordinator actually starts;
        # it used to be wired only inside SessionManager._build_host, which the
        # injected-host path never reaches.
        attach_scheduler_service(host, ws)

        async def dispatch_command(runtime, text, host):  # type: ignore[no-untyped-def]
            from sake.app.commands.effects import apply_headless_effect

            result = await SlashCommandRouter(
                runtime,
                host=host,
                active_session_id=runtime.record.meta.id,
                frontend="headless",
            ).run(text)
            return apply_headless_effect(runtime, host, result)

        if channel == "telegram":
            assert tg_token is not None
            assert tg_policy is not None
            await _serve_telegram(
                ws, store, host, tg_token, tg_policy, dispatch_command
            )
        else:
            await _serve_acp(ws, store, host, build_app_runtime, dispatch_command)

    asyncio.run(_run())


async def _serve_acp(
    ws: Path,
    store: FileTapeStore,
    host: AgentHost,
    session_factory: Any,
    dispatch_command: Any,
) -> None:
    """Compose the ACP stdio channel into a ServerHost and serve."""
    from sake.server import AcpChannel
    from sake.server.host import ServerHost

    acp = AcpChannel(
        default_workspace=ws,
        store=store,
        session_factory=session_factory,
        command_dispatcher=dispatch_command,
        host=host,
    )

    class _AcpAdapter:
        name = "acp"

        def __init__(self, channel: AcpChannel) -> None:
            self._channel = channel

        async def start(self, stop_event: asyncio.Event) -> None:
            serve_task = asyncio.create_task(self._channel.run_stdio())
            wait_task = asyncio.create_task(stop_event.wait())
            try:
                done, _ = await asyncio.wait(
                    {serve_task, wait_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if serve_task in done:
                    # stdio closed (client gone) or the ACP loop failed: end the
                    # server instead of idling on the stop event forever.
                    stop_event.set()
                    await serve_task  # surface a stdio failure to ServerHost
                else:
                    serve_task.cancel()
            finally:
                wait_task.cancel()

        async def stop(self) -> None:
            await self._channel.stop()

    coordinator = ServerHost(host, [_AcpAdapter(acp)])
    await coordinator.serve()


@app.command()
def ui(
    port: Annotated[int, typer.Option("--port", help="Loopback port to bind.")] = 8765,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", help="Workspace (defaults to cwd).")
    ] = None,
    no_open: Annotated[
        bool, typer.Option("--no-open", help="Do not open the browser.")
    ] = False,
) -> None:
    """Serve the local Web Control Plane on 127.0.0.1."""
    from sake.app.swarm_builder import swarm_dir
    from sake.server.web_ui import serve_control_plane

    ws = (workspace or Path.cwd()).resolve()
    latest = max(
        swarm_dir(ws, "_").parent.glob("*/"),
        key=lambda p: p.stat().st_mtime,
        default=None,
    )
    asyncio.run(
        serve_control_plane(
            ws,
            port=port,
            swarm_dir=latest,
            evolve_handler=LiveEvolveHandler(ws),
            open_browser=not no_open,
        )
    )


async def _serve_telegram(
    ws: Path,
    store: FileTapeStore,
    host: AgentHost,
    token: str,
    policy: TelegramPolicy,
    dispatch_command: Any,
) -> None:
    """Compose the Telegram long-polling channel into a ServerHost and serve."""
    from sake.agent.harness import auto_deny
    from sake.agent.runtime.types import RuntimeConfig
    from sake.app.build import build_app_runtime
    from sake.host.context import current_session_id
    from sake.host.types import Source
    from sake.server.dispatch import OutboundDispatcher
    from sake.server.host import ServerHost
    from sake.server.session import SessionManager
    from sake.server.telegram import (
        TelegramApi,
        TelegramAsker,
        TelegramChannel,
        chat_id_for_session,
        resolve_owner_chat,
    )
    from sake.server.types import Envelope
    from sake.swarm.notifications import SwarmNotification
    from sake.swarm.service import SwarmService

    dispatcher = OutboundDispatcher()
    manager = SessionManager(
        ws,
        store=store,
        session_factory=build_app_runtime,
        command_dispatcher=dispatch_command,
        host=host,
    )

    async def handle(env):  # type: ignore[no-untyped-def]
        result = await manager.handle(env)
        attach_swarm_notifications()
        return result.envelopes

    api = TelegramApi(token)
    # The approval keyboard must expire exactly when the executor stops waiting,
    # so take the timeout from the same RuntimeConfig the session is built with
    # instead of a duplicated module constant.
    asker = TelegramAsker(
        api,
        policy=policy,
        timeout_seconds=RuntimeConfig(workspace=ws).approval_timeout_seconds,
    )
    channel = TelegramChannel(
        api, handle, policy=policy, dispatcher=dispatcher, asker=asker
    )

    attached: set[int] = set()

    async def push_notification(notification: SwarmNotification) -> None:
        chat_id = chat_id_for_session(notification.owner_sid)
        if chat_id is None:
            return
        await dispatcher.dispatch(
            Envelope(
                channel="telegram",
                chat_id=chat_id,
                content=notification.summary,
                source=Source.SWARM,
            )
        )

    def attach_swarm_notifications() -> None:
        for service in host.services:
            if isinstance(service, SwarmService) and id(service) not in attached:
                attached.add(id(service))
                service.notifier.subscribe(push_notification)

    log = logging.getLogger(__name__)

    async def ask_owner(question):  # type: ignore[no-untyped-def]
        chat_id = resolve_owner_chat(host, current_session_id())
        if chat_id is None:
            log.warning("TelegramAsker: no owner chat in context - auto-denying")
            return await auto_deny(question)
        return await asker.ask(question, chat_id)

    host.ask_user = ask_owner

    coordinator = ServerHost(host, [channel])
    await coordinator.serve()


def _parse_allowed_users(
    raw: str, *, env_var: str = "TELEGRAM_ALLOWED_USERS"
) -> frozenset[int]:
    """Parse a CSV string of numeric Telegram user ids into a frozenset.

    Tolerates whitespace and empty segments. Invalid integers raise
    ``typer.BadParameter`` so the user gets a clear CLI error.
    """
    ids: set[int] = set()
    for segment in raw.split(","):
        segment = segment.strip()
        if not segment:
            continue
        try:
            ids.add(int(segment))
        except ValueError:
            raise typer.BadParameter(
                f"{env_var} contains invalid id: {segment!r}"
            ) from None
    return frozenset(ids)


def _build_telegram_policy(workspace: Path | None) -> TelegramPolicy:
    """Build the effective TelegramPolicy from prefs + env overrides.

    Starts from ``effective_prefs(workspace or cwd).telegram`` (or a default
    ``TelegramPolicy()`` when unset), then applies env overrides:
    ``TELEGRAM_ALLOWED_USERS`` and ``TELEGRAM_GROUP_ALLOWED_CHATS`` (CSV of
    numeric ids). Booleans stay config-only.
    """
    from sake.config import effective_prefs

    ws = (workspace or Path.cwd()).resolve()
    base = effective_prefs(ws).telegram or TelegramPolicy()

    env_users = os.environ.get("TELEGRAM_ALLOWED_USERS", "").strip()
    env_chats = os.environ.get("TELEGRAM_GROUP_ALLOWED_CHATS", "").strip()

    overrides: dict[str, list[int]] = {}
    if env_users:
        overrides["allowed_users"] = sorted(_parse_allowed_users(env_users))
    if env_chats:
        overrides["group_allowed_chats"] = sorted(
            _parse_allowed_users(env_chats, env_var="TELEGRAM_GROUP_ALLOWED_CHATS")
        )

    policy = base.model_copy(update=overrides) if overrides else base

    if not policy.allowed_users:
        typer.echo(
            "WARNING: Telegram allowed_users is empty - all inbound will be "
            "denied. Run: sake telegram setup",
            err=True,
        )

    return policy


def _prompt_model(models: list[str]) -> str:
    if not models:
        return typer.prompt("Model")
    typer.echo("Available models:")
    for index, model in enumerate(models[:20], start=1):
        typer.echo(f"{index}. {model}")
    raw = typer.prompt("Model", default=models[0])
    if raw.isdigit():
        index = int(raw)
        if 1 <= index <= len(models[:20]):
            return models[index - 1]
    return raw


def main() -> None:
    """Run the Typer app."""
    # ponytail: configure stdlib logging once at process start. Default
    # WARNING to stderr; SAKE_LOG=DEBUG turns the tap on, SAKE_LOG_FILE=path
    # captures the full traceback to disk (the file is always at DEBUG).
    # Default path lives under config_dir() (i.e. ``~/.sake/sake.log``) —
    # the same place the user already looks for auth.json / settings.json,
    # so the TUI's "Log: ..." error label points somewhere discoverable.
    # ``SAKE_HOME`` is honored via config_dir().
    if "SAKE_LOG_FILE" not in os.environ:
        os.environ["SAKE_LOG_FILE"] = str(sake_log.default_log_path())
    sake_log.configure()
    app()
