"""Profile-scoped session management.

Admission/steering/single-writer serialization is a generic engine-harness
concern and lives in ``sake.agent.harness.TurnManager``; this module keeps the
*application* concerns: profile selection, channel registry, Envelope routing,
and command/agent-turn rendering. See ``docs/design/harness-layer.md`` Part B.

Phase C-H1: session and TurnManager ownership is delegated to a shared
``sake.host.AgentHost`` — the server is the host's first consumer. This class
keeps Envelope session-key resolution, profile/channel metadata, and
command/agent-result rendering to Envelope objects; the host owns the loaded
sessions and one TurnManager per session. See ``docs/design/agent-host.md``.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

from sake import config
from sake.agent.harness import (
    AdmissionDecision,
    AgentSession,
    AskUser,
    TurnAdmission,
    auto_deny,
)
from sake.agent.loop import LoopResult
from sake.agent.runtime.events import RuntimeEvent
from sake.agent.runtime.stream import StreamSink
from sake.host import AgentHost, HostConfig, HostTurnContext, HostTurnResult
from sake.host.scheduler import (
    build_scheduler_service,
    job_from_config,
    make_heartbeat_gate,
)
from sake.profile import AgentProfile
from sake.provider.client import ProviderClient
from sake.server.render import render_loop_result, render_text
from sake.server.types import Envelope
from sake.session import FileTapeStore
from sake.swarm.tools import SLASH_READONLY_SUBCOMMANDS

# The session factory and command dispatcher are app-side concerns. The server
# must not import sake.app.* — not even lazily — as that would reverse the
# layer dependency (front-ends sit ABOVE the engine). So SessionManager takes
# them as required constructor args; ``sake serve`` (the app layer, the
# composition root) supplies them. If omitted, construction fails fast.
SessionFactory = Callable[..., AgentSession]
# (runtime, text) -> command result; CommandResult lives in sake.app.commands and
# is duck-typed (.message/.prompt/.should_quit), so the server never imports it.
CommandDispatcher = Callable[[AgentSession, str, AgentHost], Awaitable[Any]]

__all__ = [
    "AgentProfile",
    "SessionManager",
    "SessionTurnResult",
]


@dataclass
class SessionTurnResult:
    """Result of processing one inbound envelope."""

    admission: TurnAdmission
    envelopes: list[Envelope]
    loop_result: LoopResult | None = None
    # Opaque command result (duck-typed); the concrete CommandResult lives in
    # sake.app.commands, which this module does not import.
    command_result: Any = None


def _readonly_swarm_query(text: str) -> bool:
    """True for ``/swarm status|board`` — served without a host submission."""
    parts = text.strip().split()
    return (
        len(parts) >= 2
        and parts[0] == "/swarm"
        and parts[1] in SLASH_READONLY_SUBCOMMANDS
    )


def attach_scheduler_service(host: AgentHost, workspace: Path | str) -> None:
    """Register the prefs-driven scheduler service on ``host``.

    The single wiring site for ``prefs.scheduler_jobs``: a host built here AND a
    host injected by the composition root (``sake serve``) must both get it,
    otherwise scheduled synthetic turns never fire. No jobs configured → no
    service, so this is a no-op for the default prefs.
    """
    prefs = config.effective_prefs(workspace)
    jobs = [job_from_config(jc) for jc in prefs.scheduler_jobs]
    service = build_scheduler_service(
        jobs, should_fire=make_heartbeat_gate(host.get_session)
    )
    if service is not None:
        host.services.append(service)


class SessionManager:
    """Profile-scoped Envelope adapter over a shared ``AgentHost``.

    Owns only Envelope session-key resolution, profile/channel metadata, and
    command/agent-result rendering. Session and TurnManager ownership — the
    process-level registry — is delegated to the injected (or lazily built)
    ``AgentHost``. No duplicate registry lives here.

    ``session_factory`` and ``command_dispatcher`` are required app-side
    injections (unless ``host`` is passed directly) — they are wired at the
    composition root (``sake serve``, see ``src/sake/server/acp.py``). This
    class never imports ``sake.app.*`` to resolve them itself.
    """

    def __init__(
        self,
        profile_dir: Path | str,
        *,
        store: FileTapeStore | None = None,
        provider: ProviderClient | None = None,
        ask_user: AskUser | None = None,
        session_factory: SessionFactory | None = None,
        command_dispatcher: CommandDispatcher | None = None,
        host: AgentHost | None = None,
        profile: AgentProfile | None = None,
    ) -> None:
        self.profile = (
            profile if profile is not None else AgentProfile.from_dir(profile_dir)
        )
        # Sessions are project-scoped, exactly like the TUI's store
        # (``app/build.py``): a server and the TUI for the same workspace must
        # see the same tapes instead of splitting them across two directories.
        self.store = store or FileTapeStore(
            config.project_dir(self.profile.workspace) / "sessions"
        )
        self.provider = provider
        self.ask_user = ask_user
        self._session_factory = session_factory
        self._command_dispatcher = command_dispatcher
        # The host owns the session/TurnManager registry. When not injected,
        # build one from the required injected session_factory.
        self.host = host or self._build_host()

    def _build_host(self) -> AgentHost:
        """Build a host using the injected session_factory."""
        ask_user = self.ask_user if self.ask_user is not None else auto_deny
        factory = self._session_factory
        if factory is None:
            raise ValueError(
                "session_factory is required; inject sake.app.build."
                "build_app_runtime (or a profile-bound partial) from the "
                "composition root"
            )

        host = AgentHost(
            workspace=self.profile.workspace,
            store=self.store,
            provider=self.provider,
            ask_user=ask_user,
            session_factory=factory,
            config=HostConfig(),
        )
        attach_scheduler_service(host, self.profile.workspace)
        return host

    def resolve_session(self, envelope: Envelope) -> str:
        """Resolve inbound routing to a profile-scoped session id."""
        if envelope.session_id:
            return envelope.session_id
        # Percent-encode the chat id so distinct chats can never alias: a raw
        # ``replace("/", "_")`` mapped both ``a/b`` and ``a_b`` to ``a_b``,
        # merging two chats' tape, goal and run state into one session.
        # ``safe=""`` escapes "/" and ":" too, keeping the
        # ``{profile}:{channel}:{chat}`` key splittable (``chat_id_for_session``
        # unquotes the tail).
        chat = quote(envelope.chat_id, safe="")
        return f"{self.profile.name}:{envelope.channel}:{chat}"

    def create_session(self) -> str:
        """Create and cache a new runtime session for this profile."""
        runtime = self.host.open_session(None)
        runtime.record.meta.profile = self.profile.name
        runtime.record.tape.rewrite()
        return runtime.record.meta.id

    async def handle(
        self,
        envelope: Envelope,
        *,
        stream_sink: StreamSink | None = None,
        on_runtime_event: Callable[[RuntimeEvent], Awaitable[None]] | None = None,
    ) -> SessionTurnResult:
        """Run one inbound envelope through command or agent-turn handling."""
        session_id = self.resolve_session(envelope)
        routed = Envelope(
            channel=envelope.channel,
            chat_id=envelope.chat_id,
            content=envelope.content,
            session_id=session_id,
            media=envelope.media,
            metadata=envelope.metadata,
            source=envelope.source,
        )
        runtime = self.host.open_session(session_id)

        # Read-only swarm queries answer immediately, never queued as model
        # text, even while the session is busy.
        if _readonly_swarm_query(routed.content) and self._command_dispatcher:
            command = await self._dispatch(runtime, routed.content)
            return SessionTurnResult(
                TurnAdmission(session_id, AdmissionDecision.PROCESS),
                render_text(routed, command.message, kind="command"),
                command_result=command,
            )

        async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
            admission = TurnAdmission(
                ctx.session_id, ctx.decision, queue_depth=ctx.queue_depth
            )
            runtime.session.tape.append_event(
                "turn.admission",
                {
                    "decision": admission.decision.value,
                    "channel": routed.channel,
                    "chat_id": routed.chat_id,
                    "source": routed.source.value,
                    "queue_depth": admission.queue_depth,
                },
            )
            # A non-PROCESS turn was routed onto the running run's queue by the
            # host's TurnManager; its output flows through the in-flight turn, so
            # there is nothing to render or submit here.
            if admission.decision != AdmissionDecision.PROCESS:
                return HostTurnResult(
                    command_result=SessionTurnResult(admission, []),
                )
            unsubscribe = (
                runtime.session.bus.subscribe(on_runtime_event, event_type=RuntimeEvent)
                if on_runtime_event is not None
                else None
            )
            try:
                turn_result = await self._process(runtime, routed, admission)
            finally:
                if unsubscribe is not None:
                    unsubscribe()
            return HostTurnResult(
                loop_result=turn_result.loop_result,
                command_result=turn_result,
            )

        submission = await self.host.submit(
            session_id,
            routed.content,
            on_turn=on_turn,
            stream_sink=stream_sink,
            source=routed.source,
        )
        try:
            hosted = await submission.wait()
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            if cur is not None and cur.cancelling() > 0:
                raise
            return SessionTurnResult(
                TurnAdmission(session_id, AdmissionDecision.PROCESS),
                render_text(routed, "Turn cancelled.", kind="info"),
            )
        # The PROCESS turn's SessionTurnResult was carried in command_result; a
        # busy turn returns None (acknowledged, no processing turn to await).
        if hosted is None:
            return SessionTurnResult(
                TurnAdmission(session_id, AdmissionDecision.FOLLOW_UP), []
            )
        # A turn that hit the host's wall-clock budget is paused, not lost: the
        # adapter returns a bare HostTurnResult, so there is no command_result to
        # read. Surface that outcome instead of handing None to the channels,
        # which would dereference ``.envelopes`` and drop the reply entirely.
        if hosted.command_result is None:
            return SessionTurnResult(
                TurnAdmission(session_id, AdmissionDecision.PROCESS),
                render_text(
                    routed,
                    "error: turn timed out and was paused — send another message "
                    "to resume.",
                    kind="error",
                ),
            )
        # The PROCESS turn's SessionTurnResult was carried in command_result.
        return cast(SessionTurnResult, hosted.command_result)

    async def _dispatch(self, runtime: AgentSession, text: str) -> Any:
        """Run a slash command via the injected dispatcher.

        ``command_dispatcher`` is a required injection (see ``__init__``); the
        result is duck-typed (``.message``/``.prompt``/``.should_quit``).
        """
        if self._command_dispatcher is None:
            raise ValueError(
                "command_dispatcher is required; inject one from the composition root"
            )
        return await self._command_dispatcher(runtime, text, self.host)

    async def _process(
        self,
        runtime: AgentSession,
        envelope: Envelope,
        admission: TurnAdmission,
    ) -> SessionTurnResult:
        text = envelope.content.strip()
        if not text:
            return SessionTurnResult(admission, [])
        if text.startswith("/"):
            command = await self._dispatch(runtime, text)
            envelopes = render_text(envelope, command.message, kind="command")
            loop_result = None
            if command.prompt is not None:
                prompt_result = await self._submit_user(
                    runtime, envelope, command.prompt
                )
                envelopes.extend(prompt_result.envelopes)
                loop_result = prompt_result.loop_result
            return SessionTurnResult(
                admission,
                envelopes,
                loop_result=loop_result,
                command_result=command,
            )
        return await self._submit_user(runtime, envelope, text)

    async def _submit_user(
        self,
        runtime: AgentSession,
        envelope: Envelope,
        text: str,
    ) -> SessionTurnResult:
        # The per-turn stream sink is attached by the host's TurnManager for the
        # duration of the PROCESS turn, so this just runs the loop and renders.
        result = await runtime.submit_user(text)
        return SessionTurnResult(
            TurnAdmission(envelope.session_id or "", AdmissionDecision.PROCESS),
            render_loop_result(envelope, result),
            loop_result=result,
        )
