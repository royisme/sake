"""ACP stdio channel for the resident sake server.

Built on the official ACP Python SDK (``agent-client-protocol``). A thin
``_SakeAgent`` implements the SDK ``Agent`` protocol and delegates to our
``SessionManager`` glue; ``AcpChannel`` keeps satisfying the host ``Channel``
protocol. The SDK owns JSON-RPC framing, request-id correlation, and the stdio
loop — we own session routing, prompt streaming, and permission mapping.
"""

import asyncio
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import acp
from acp import schema
from pydantic import BaseModel

from sake import __version__, config
from sake.agent.harness.ask import Question, auto_deny
from sake.agent.loop import LoopStatus
from sake.agent.runtime.events import RuntimeEvent
from sake.host import AgentHost
from sake.host.context import current_session_id
from sake.host.types import Source
from sake.provider.client import ProviderClient
from sake.provider.types import StreamEvent
from sake.server.dispatch import OutboundDispatcher
from sake.server.session import CommandDispatcher, SessionFactory, SessionManager
from sake.server.types import Envelope
from sake.session import FileTapeStore
from sake.swarm.service import SwarmService

# How long to wait for the owner to answer a permission prompt before denying.
DEFAULT_PERMISSION_TIMEOUT = 300.0

# Question choice value -> ACP PermissionOptionKind. Tool-approval questions use
# once/always/deny; general questions (e.g. the /model picker) carry arbitrary
# option values and fall back to ``allow_once`` (the kind is cosmetic — the
# client matches our reply by optionId, which is the choice value).
_PERMISSION_KINDS: dict[str, schema.PermissionOptionKind] = {
    "once": "allow_once",
    "always": "allow_always",
    "deny": "reject_once",
}


class _SakeAgent:
    """Implements the SDK ``Agent`` protocol; holds all sake-specific glue."""

    def __init__(
        self,
        *,
        default_workspace: Path,
        store: FileTapeStore,
        provider: ProviderClient | None,
        session_factory: SessionFactory | None,
        command_dispatcher: CommandDispatcher | None,
        permission_timeout: float,
        dispatcher: OutboundDispatcher | None = None,
        host: AgentHost | None = None,
    ) -> None:
        self.default_workspace = default_workspace
        self.store = store
        self.provider = provider
        self._session_factory = session_factory
        self._command_dispatcher = command_dispatcher
        self._permission_timeout = permission_timeout
        self._client: acp.Client | None = None
        self._managers: dict[Path, SessionManager] = {}
        self._session_profiles: dict[str, Path] = {}
        self._cancelled: set[str] = set()
        # The process-wide host injected by ``sake serve``. Reusing it is what
        # keeps the server on ONE AgentHost: a manager that builds its own host
        # would never be started by ServerHost (no scheduler, no drain).
        self._host = host
        # Managers whose host had to be built locally (a workspace the injected
        # host does not cover). They are started on first use and stopped with
        # the channel so their services and in-flight turns are not orphaned.
        self._own_hosts: list[AgentHost] = []
        self._started_hosts: set[int] = set()
        # C-R Slice 3: route outbound through a central dispatcher so replies go
        # back to the originating transport. Default None → self.dispatch
        # (identity) so existing constructors are unchanged; ``serve`` injects a
        # shared dispatcher that also routes IM and the scheduler. Registration
        # is done by the owning AcpChannel (which carries the ``name``); the
        # agent only needs the dispatcher reference for outbound routing.
        self._dispatcher = dispatcher
        # ACP sessions created through ``new_session``; permission prompts
        # route to the resolved owner session and fail closed when it is not
        # present here (disconnected clients never borrow another session).
        self._sessions: set[str] = set()

    def on_connect(self, client: acp.Client) -> None:
        """SDK hook: capture the client handle for outbound updates/requests."""
        self._client = client

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any = None,
        client_info: Any = None,
        **_: Any,
    ) -> schema.InitializeResponse:
        return schema.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_capabilities=schema.AgentCapabilities(
                prompt_capabilities=schema.PromptCapabilities(embedded_context=True),
            ),
            agent_info=schema.Implementation(
                name="sake",
                title="sake",
                version=__version__,
            ),
            auth_methods=[],
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: Any = None,
        mcp_servers: Any = None,
        **_: Any,
    ) -> schema.NewSessionResponse:
        workspace = _absolute_path(cwd, field="cwd")
        manager = self._manager_for(workspace)
        await self._ensure_started(manager)
        session_id = manager.create_session()
        self._session_profiles[session_id] = workspace
        self._sessions.add(session_id)
        return schema.NewSessionResponse(session_id=session_id)

    async def prompt(
        self,
        prompt: list[Any],
        session_id: str,
        message_id: str | None = None,
        **_: Any,
    ) -> schema.PromptResponse:
        text = _prompt_text(prompt)
        workspace = self._session_profiles.get(session_id, self.default_workspace)
        manager = self._manager_for(workspace)
        await self._ensure_started(manager)
        msg_id = message_id or _message_id("msg_agent")
        streamed = False

        async def stream_sink(event: StreamEvent) -> None:
            nonlocal streamed
            if event.type not in {"text", "reasoning"} or not event.delta:
                return
            streamed = True
            update = (
                schema.AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=schema.TextContentBlock(type="text", text=event.delta),
                    message_id=msg_id,
                )
                if event.type == "text"
                else schema.AgentThoughtChunk(
                    session_update="agent_thought_chunk",
                    content=schema.TextContentBlock(type="text", text=event.delta),
                    message_id=msg_id,
                )
            )
            await self._send_update(session_id, update)

        async def on_runtime_event(event: RuntimeEvent) -> None:
            nonlocal msg_id, streamed
            if event.type == "loop.provider_retry":
                msg_id = _message_id("msg_agent")
                streamed = False
                await self.dispatch(
                    Envelope(
                        channel=AcpChannel.name,
                        chat_id=session_id,
                        session_id=session_id,
                        content="Provider request failed. Retrying…",
                    )
                )

        result = await manager.handle(
            Envelope(
                channel=AcpChannel.name,
                chat_id=session_id,
                session_id=session_id,
                content=text,
                source=Source.USER,
            ),
            stream_sink=stream_sink,
            on_runtime_event=on_runtime_event,
        )

        for envelope in result.envelopes:
            if streamed and envelope.metadata.get("kind") != "error":
                continue
            if self._dispatcher is not None:
                await self._dispatcher.dispatch(envelope)
            else:
                await self.dispatch(envelope)
        # Consume the cancel flag on EVERY path: a cancel that landed during a
        # command-only turn used to stay in ``_cancelled`` and made the next
        # real prompt report itself as cancelled.
        cancelled = session_id in self._cancelled
        self._cancelled.discard(session_id)
        if result.loop_result is None:
            return schema.PromptResponse(stop_reason="end_turn")
        if cancelled:
            return schema.PromptResponse(stop_reason="cancelled")
        reason = _stop_reason(result.loop_result.status)
        return schema.PromptResponse(stop_reason=reason)

    async def cancel(self, session_id: str, **_: Any) -> None:
        """Cancel the running turn for a session (ACP ``session/cancel``).

        Marking the id is not enough: without ``host.cancel`` the turn keeps
        running (and billing provider calls) until it finishes on its own.
        """
        self._cancelled.add(session_id)
        workspace = self._session_profiles.get(session_id, self.default_workspace)
        manager = self._manager_for(workspace)
        await manager.host.cancel(session_id)

    async def dispatch(self, envelope: Envelope) -> None:
        """Send one final outbound envelope as an ACP agent message chunk."""
        if not envelope.session_id or not envelope.content:
            return
        await self._send_update(
            envelope.session_id,
            schema.AgentMessageChunk(
                session_update="agent_message_chunk",
                content=schema.TextContentBlock(type="text", text=envelope.content),
                message_id=_message_id("msg_agent"),
            ),
        )

    async def _send_update(self, session_id: str, update: Any) -> None:
        if self._client is None:
            return
        await self._client.session_update(session_id=session_id, update=update)

    def _manager_for(self, workspace: Path) -> SessionManager:
        resolved = workspace.resolve()
        manager = self._managers.get(resolved)
        if manager is None:
            # Reuse the injected process-wide host when it covers this
            # workspace (it pins ``session_factory(workspace=...)``), so serve
            # runs exactly one AgentHost that ServerHost starts and drains.
            shared = (
                self._host
                if self._host is not None and self._host.workspace.resolve() == resolved
                else None
            )
            if shared is not None:
                # An injected host carries its own ask_user; ACP must own it so
                # permission prompts reach the client instead of auto-denying.
                shared.ask_user = self._ask_owner
            manager = SessionManager(
                resolved,
                store=self.store,
                provider=self.provider,
                ask_user=self._ask_owner,
                session_factory=self._session_factory,
                command_dispatcher=self._command_dispatcher,
                host=shared,
            )
            if shared is None:
                self._own_hosts.append(manager.host)
            self._managers[resolved] = manager
        return manager

    async def _ensure_started(self, manager: SessionManager) -> None:
        """Start a locally built host once (services + drain on stop)."""
        host = manager.host
        if id(host) in self._started_hosts:
            return
        self._started_hosts.add(id(host))
        await host.start()

    async def stop_hosts(self) -> None:
        """Stop every host this agent had to build itself."""
        for host in self._own_hosts:
            await host.stop()

    async def _ask_owner(self, question: Question) -> str:
        """Route a Question to the owner ACP session; deny when disconnected.

        The owner is resolved from the task-local host session: a worker
        session resolves through its swarm roster to the coordinator's ACP
        session, and any other session owns itself. An unknown or disconnected
        owner fails closed — a worker's prompt never lands on another session.
        """
        owner_sid = self._resolve_owner_session(current_session_id())
        if self._client is None or owner_sid is None:
            return await auto_deny(question)
        options = [
            schema.PermissionOption(
                option_id=choice.value,
                name=choice.label,
                kind=_PERMISSION_KINDS.get(choice.value, "allow_once"),
            )
            for choice in question.options
        ]
        try:
            response = await asyncio.wait_for(
                self._client.request_permission(
                    options=options,
                    session_id=owner_sid,
                    tool_call=schema.ToolCallUpdate(
                        tool_call_id=_message_id("perm"),
                        title=question.prompt,
                    ),
                ),
                self._permission_timeout,
            )
        except (TimeoutError, acp.RequestError):
            return await auto_deny(question)
        # AllowedOutcome carries option_id; DeniedOutcome does not.
        option_id = getattr(response.outcome, "option_id", None)
        if option_id is not None:
            for choice in question.options:
                if choice.value == option_id:
                    return choice.value
        return await auto_deny(question)

    def _resolve_owner_session(self, session_id: str | None) -> str | None:
        """The owner ACP session for one task-local session, or None."""
        if session_id is None:
            return None
        if session_id in self._sessions:
            return session_id
        for service in self._swarm_services():
            for member in service.roster.members():
                if member.session_id == session_id:
                    owner = member.owner_session_id
                    return owner if owner in self._sessions else None
        return None

    def _swarm_services(self) -> list[SwarmService]:
        """Every SwarmService across the injected and locally built hosts."""
        candidates: list[AgentHost] = []
        if self._host is not None:
            candidates.append(self._host)
        candidates.extend(manager.host for manager in self._managers.values())
        seen: set[int] = set()
        services: list[SwarmService] = []
        for host in candidates:
            if id(host) in seen:
                continue
            seen.add(id(host))
            services.extend(
                service
                for service in getattr(host, "services", ())
                if isinstance(service, SwarmService)
            )
        return services


class AcpChannel:
    """ACP channel over the SDK's stdio JSON-RPC connection."""

    name = "acp"
    needs_debounce = False

    def __init__(
        self,
        *,
        default_workspace: Path | str,
        store: FileTapeStore | None = None,
        provider: ProviderClient | None = None,
        session_factory: SessionFactory | None = None,
        command_dispatcher: CommandDispatcher | None = None,
        permission_timeout: float = DEFAULT_PERMISSION_TIMEOUT,
        dispatcher: OutboundDispatcher | None = None,
        host: AgentHost | None = None,
    ) -> None:
        workspace = Path(default_workspace).resolve()
        self.agent = _SakeAgent(
            default_workspace=workspace,
            # Project-scoped, matching the TUI and SessionManager: a server and
            # the TUI for one workspace must share tapes.
            store=store or FileTapeStore(config.project_dir(workspace) / "sessions"),
            provider=provider,
            session_factory=session_factory,
            command_dispatcher=command_dispatcher,
            permission_timeout=permission_timeout,
            dispatcher=dispatcher,
            host=host,
        )
        # C-R Slice 3: the channel is the registered InboundSource (it carries
        # ``name`` and dispatches to its agent). Outbound envelopes routed by
        # the dispatcher land here.
        if dispatcher is not None:
            dispatcher.register(self)

    async def start(self, stop_event: asyncio.Event) -> None:
        """Channels started by a host can wait on the host stop event."""
        await stop_event.wait()

    async def stop(self) -> None:
        """Stop hosts this channel had to build itself (stdio has no teardown)."""
        await self.agent.stop_hosts()

    async def dispatch(self, envelope: Envelope) -> None:
        """Send one final outbound envelope as an ACP session update."""
        await self.agent.dispatch(envelope)

    async def run_stdio(self) -> None:
        """Serve ACP JSON-RPC over stdin/stdout via the SDK (auto stdio).

        ``_SakeAgent`` implements the subset of the ``Agent`` protocol we
        support; the SDK router resolves the rest to ``method_not_found`` at
        call time, so the cast mirrors the SDK's own ``build_agent_router``.
        """
        await acp.run_agent(cast("acp.Agent", self.agent))


async def run_acp_stdio(
    workspace: Path | str,
    *,
    store: FileTapeStore | None = None,
    provider: ProviderClient | None = None,
    session_factory: SessionFactory | None = None,
    command_dispatcher: CommandDispatcher | None = None,
    permission_timeout: float = DEFAULT_PERMISSION_TIMEOUT,
) -> None:
    """Construct an :class:`AcpChannel` and serve it over stdio."""
    channel = AcpChannel(
        default_workspace=workspace,
        store=store,
        provider=provider,
        session_factory=session_factory,
        command_dispatcher=command_dispatcher,
        permission_timeout=permission_timeout,
    )
    await channel.run_stdio()


def _prompt_text(prompt: list[Any]) -> str:
    """Flatten ACP prompt content blocks into a single text string.

    Blocks arrive as SDK pydantic models at runtime and as raw dicts in tests;
    both are normalized to a dict view before flattening.
    """
    parts: list[str] = []
    for raw in prompt:
        block = raw.model_dump() if isinstance(raw, BaseModel) else raw
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif block_type == "resource":
            resource = block.get("resource")
            if isinstance(resource, dict):
                uri = resource.get("uri")
                text = resource.get("text")
                if isinstance(text, str):
                    label = f"\n\nResource {uri}:\n" if isinstance(uri, str) else "\n\n"
                    parts.append(f"{label}{text}")
        elif block_type == "resource_link":
            uri = block.get("uri")
            name = block.get("name") or uri
            if isinstance(uri, str):
                parts.append(f"\n\nResource link {name}: {uri}")
    return "\n".join(part for part in parts if part).strip()


def _absolute_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise acp.RequestError.invalid_params({"field": field, "reason": "required"})
    path = Path(value)
    if not path.is_absolute():
        raise acp.RequestError.invalid_params(
            {"field": field, "reason": "must be an absolute path"}
        )
    return path


def _stop_reason(status: LoopStatus) -> schema.StopReason:
    if status == LoopStatus.MAX_STEPS:
        return "max_turn_requests"
    if status == LoopStatus.CANCELLED:
        return "cancelled"
    # COMPLETED, PROVIDER_ERROR and TOOL_ERROR all end the turn normally from
    # the client's point of view: the error envelope was already streamed as
    # message content. ``refusal`` is deliberately absent — it tells the client
    # the agent *declined* the request, which an outage or tool crash is not.
    return "end_turn"


def _message_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"
