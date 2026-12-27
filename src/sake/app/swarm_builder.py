"""Composition-root swarm wiring: member sessions, bindings, and model specs.

``MemberSessionBuilder`` finalizes worker sessions (internal ``SessionMeta``
tagging plus the fail-closed worker tool surface) on both spawn and
rehydration. The per-session binding map lets the unified ``build`` +
``/reload`` hooks re-inject swarm tools and prompt sections deterministically.
"""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from weakref import finalize

from sake import auth, config
from sake.agent.harness import AgentSession, Question, auto_deny
from sake.agent.runtime import RuntimeSession
from sake.agent.runtime.roots import AccessRoots
from sake.agent.tools import ToolDefinition
from sake.app.permission_mode import PermissionMode, shared_permission_mode
from sake.app.swarm_approvals import SwarmApprovalRouter, WorkerRoute
from sake.capability.tools import create_core_registry
from sake.swarm.models import ResolvedModel
from sake.swarm.service import SwarmService
from sake.swarm.tools import SwarmToolContext, make_swarm_tools
from sake.swarm.types import SwarmMemberError

if TYPE_CHECKING:
    from sake.host.runtime import AgentHost

_BINDINGS: dict[int, SwarmBinding] = {}
_ALLOWLISTS: dict[int, frozenset[str] | None] = {}
_BUILDERS: dict[int, MemberSessionBuilder] = {}
SHARE_CORE_TOOLS = ("read", "write", "edit", "bash")


@dataclass
class SwarmBinding:
    """One session's live attachment to a swarm."""

    service: SwarmService
    member_name: str
    role: Literal["coordinator", "worker"]
    tools: list[ToolDefinition]
    prompt_section: str
    exec_root: Path | None = None
    core_tools: tuple[str, ...] = ("read",)


@dataclass
class SwarmMemberSpec:
    """What the composition root knows about one worker session."""

    session_id: str
    member_name: str
    swarm_id: str
    owner_session_id: str
    service: SwarmService


def binding_for(app: AgentSession) -> SwarmBinding | None:
    """The session's swarm attachment, or None when no swarm is mounted."""
    return _BINDINGS.get(id(app))


def set_binding(app: AgentSession, binding: SwarmBinding) -> None:
    _BINDINGS[id(app)] = binding
    finalize(app, _BINDINGS.pop, id(app), None)


def clear_binding(app: AgentSession) -> None:
    _BINDINGS.pop(id(app), None)


def remember_allowlist(app: AgentSession, allowlist: frozenset[str] | None) -> None:
    """Record the profile tool allow-list gating swarm tool injection."""
    _ALLOWLISTS[id(app)] = allowlist
    finalize(app, _ALLOWLISTS.pop, id(app), None)


def allowlist_allows(app: AgentSession, name: str) -> bool:
    """Whether the session's profile allow-list admits a tool name."""
    allowed = _ALLOWLISTS.get(id(app))
    return allowed is None or name in allowed


def builder_for(host: AgentHost) -> MemberSessionBuilder:
    """Return the host's member builder, installing it on first use."""
    builder = _BUILDERS.get(id(host))
    if builder is None:
        builder = MemberSessionBuilder(host)
        _BUILDERS[id(host)] = builder
        finalize(host, _BUILDERS.pop, id(host), None)
    return builder


def swarm_dir(workspace: Path, swarm_id: str) -> Path:
    """The persisted swarm directory under the project config root."""
    return config.project_dir(workspace) / "swarms" / swarm_id


def coordinator_prompt(swarm_id: str) -> str:
    """The coordinator swarm prompt section."""
    return (
        "## Swarm mode\n"
        f"You coordinate swarm {swarm_id} through its shared message board.\n"
        "- post_message / read_board / swarm_wait carry board traffic; your "
        "sender identity is bound to this session.\n"
        "- The swarm tool operates the roster: add (name + brief), model, "
        "kill, title, status, models.\n"
        "- Workers added with workspace='share' work in their own git "
        "worktree with read, write, edit and bash; other workers can only "
        "read. Of the swarm tool, workers may use only status and models.\n"
        "- Call swarm_wait whenever you are waiting on members; a matching "
        "board post wakes you."
    )


def worker_prompt(member_name: str, swarm_id: str, *, share: bool = False) -> str:
    """The worker swarm prompt section."""
    access = (
        "- Your workspace is an isolated git worktree; read, write, edit, "
        "and bash operate there; report results with post_message.\n"
        if share
        else "- Your workspace access is read-only; report results with post_message.\n"
    )
    return (
        "## Swarm mode\n"
        f"You are worker {member_name!r} in swarm {swarm_id}.\n"
        "- Your board identity is bound to this session; your posts are "
        "attributed to you automatically.\n"
        "- Coordinate through post_message / read_board / swarm_wait.\n"
        f"{access}"
        "- Call swarm_wait when waiting; a matching post wakes you."
    )


def models_report() -> str:
    """Allowlisted model metadata for the swarm ``models`` action (no secrets)."""
    prefs = config.load_prefs()
    lines = [f"current: {prefs.profile or '-'}@{prefs.model or '-'}"]
    for name, profile in sorted(config.load_auth().profiles.items()):
        lines.append(f"profile {name}: provider={profile.provider}")
    lines.append(
        "Model specs: 'profile@model', a saved profile name, or a model id "
        "on the current profile."
    )
    return "\n".join(lines)


def resolve_model_spec(model_spec: str) -> ResolvedModel:
    """Resolve a swarm model spec; raises ``SwarmMemberError`` on invalid specs."""
    profiles = config.load_auth().profiles
    prefs = config.load_prefs()
    if "@" in model_spec:
        profile, _, model = model_spec.partition("@")
        if profile not in profiles or not model:
            raise SwarmMemberError(f"unknown model spec: {model_spec!r}")
        return ResolvedModel(
            client=auth.client_for_profile(profile, model),
            auth_profile=profile,
            model_id=model,
        )
    if model_spec in profiles:
        if model_spec != prefs.profile or not prefs.model:
            raise SwarmMemberError(f"use an explicit model: {model_spec}@<model>")
        model = prefs.model
    elif prefs.profile and prefs.model:
        model = model_spec
    else:
        raise SwarmMemberError(f"cannot resolve model spec: {model_spec!r}")
    return ResolvedModel(
        client=auth.client_for_profile(prefs.profile or "", model),
        auth_profile=prefs.profile or "",
        model_id=model,
    )


class MemberSessionBuilder:
    """Finalizes swarm member sessions on spawn and rehydration.

    Installing on a host wraps its session factory: member builds receive the
    canonical ``project_root`` (store, prefs, trust, commands) while ``share``
    members execute inside their managed worktree. Every member session is
    tagged ``internal``, runs without extensions or memory, and is restricted
    to its workspace tool surface plus the worker swarm tools. Sessions are
    customized exactly once (the per-session binding is the applied marker).
    """

    def __init__(self, host: AgentHost) -> None:
        self.specs: dict[str, SwarmMemberSpec] = {}
        self._project_root = host.workspace
        self._host = host
        self.approvals = SwarmApprovalRouter()
        self._pending: tuple[Path | None, ...] | None = None
        factory = host.session_factory

        def swarm_aware(workspace: Path, **kwargs: object) -> AgentSession:
            sid = kwargs.get("session_id")
            worktree, member = self._route(sid if isinstance(sid, str) else None)
            if member:
                kwargs = {**kwargs, "project_root": self._project_root}
                if worktree is not None:
                    workspace = worktree
            session = factory(workspace, **kwargs)
            self.customize(session)
            return session

        host.session_factory = swarm_aware

    def prepare_member(self, worktree: Path | None) -> None:
        """Queue the next new-session build as a swarm member build."""
        self._pending = (worktree,)

    def _route(self, session_id: str | None) -> tuple[Path | None, bool]:
        """The (worktree, is-member) routing for one factory call."""
        if session_id is not None:
            spec = self.specs.get(session_id)
            if spec is not None:
                member = spec.service.roster.get(spec.member_name)
                worktree = member.worktree_path if member is not None else None
                return (Path(worktree) if worktree else None), True
        pending = self._pending
        if pending is not None:
            self._pending = None
            return pending[0], True
        return None, False

    def customize(self, session: AgentSession) -> None:
        """Tag and restrict one built session when it is a known member."""
        spec = self.specs.get(session.record.meta.id)
        if spec is None:
            return
        existing = binding_for(session)
        if existing is not None and existing.service is spec.service:
            return
        self.approvals.register(
            WorkerRoute(
                worker_sid=spec.session_id,
                swarm_id=spec.swarm_id,
                coordinator_sid=spec.owner_session_id,
                member_name=spec.member_name,
            )
        )
        meta = session.record.meta
        meta.internal = True
        meta.swarm_id = spec.swarm_id
        meta.owner_session_id = spec.owner_session_id
        session.record.tape.rewrite()
        member = spec.service.roster.get(spec.member_name)
        worktree = member.worktree_path if member is not None else None
        session.extension_manager = None
        session.memory_store = None
        session.global_memory_store = None
        session.memory_provider = None
        section = worker_prompt(
            spec.member_name, spec.swarm_id, share=worktree is not None
        )
        tools = make_swarm_tools(
            SwarmToolContext(
                service=spec.service,
                member_name=spec.member_name,
                role="worker",
                models_report=models_report,
            )
        )
        if worktree is not None:
            registry = create_core_registry(Path(worktree))
        else:
            registry = session.session.tools.allowed({"read"})
        for tool in tools:
            registry.register(tool)
        prompt = session.session.config.system_prompt
        if section not in prompt:
            prompt = f"{prompt}\n\n{section}"
        base_config = session.session.config
        existing_roots = base_config.roots or AccessRoots(primary=base_config.workspace)
        member_roots = existing_roots.model_copy(update={"read_grants": ()})
        session.session = RuntimeSession(
            base_config.model_copy(
                update={"system_prompt": prompt, "roots": member_roots}
            ),
            registry,
            policy=self.approvals.wrap_policy(
                spec.session_id,
                session.session.executor.policy,
                owner_mode_fn=partial(self._owner_mode, spec.owner_session_id),
            ),
            stream_sinks=session.session.stream_sinks,
            tool_event_sinks=session.session.tool_event_sinks,
            tape=session.session.tape,
        )

        def rewire(app: AgentSession) -> None:
            self.approvals.bind(app, ask_owner=self._owner_ask)

        session.rewire_session_fn = rewire
        rewire(session)
        set_binding(
            session,
            SwarmBinding(
                service=spec.service,
                member_name=spec.member_name,
                role="worker",
                tools=tools,
                prompt_section=section,
                exec_root=Path(worktree) if worktree else None,
                core_tools=SHARE_CORE_TOOLS if worktree else ("read",),
            ),
        )

    def _owner_mode(self, owner_session_id: str) -> PermissionMode:
        """The owner session's live mode, whichever runtime last set it."""
        return shared_permission_mode(self._host.runtimes_on(owner_session_id))

    def _owner_ask(self, question: Question) -> Awaitable[str]:
        """Route one worker question to the host's owner ask (fail closed)."""
        ask = self._host.ask_user
        if ask is None:
            return auto_deny(question)
        return ask(question)

    def forget(self, swarm_id: str) -> None:
        """Drop the specs belonging to one swarm (swarm stopped)."""
        for session_id in [
            sid for sid, spec in self.specs.items() if spec.swarm_id == swarm_id
        ]:
            del self.specs[session_id]
        self.approvals.forget(swarm_id)
