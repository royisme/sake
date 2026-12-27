"""Sub-agent execution helpers for ``AgentSession``."""

from __future__ import annotations

import asyncio
import inspect
import uuid
from typing import Any, Protocol

from pydantic import BaseModel

from sake.agent.agents import ContextProjection
from sake.agent.harness.subagent_tree import (
    SealCommitResult,
    SealState,
    StructuredOutputSeal,
    SubagentDepthExceeded,
    SubagentOutput,
    SubagentTreeTracker,
    UnknownSubagentParent,
)
from sake.agent.harness.tasks import TaskLedger
from sake.agent.loop import AgentLoop, LoopConfig, LoopStatus
from sake.agent.runtime import InMemoryTape, RuntimeSession, TapeEntryKind
from sake.agent.runtime.aux_metering import MeteredClient
from sake.agent.runtime.events import ApprovalRequest, BeforeToolCall, RuntimeEvent
from sake.agent.runtime.nested import (
    enter_active_model,
    enter_subagent_context,
    leave_active_model,
    leave_subagent_context,
)
from sake.agent.runtime.roots import AccessRoots
from sake.agent.runtime.spill import artifacts_root
from sake.agent.tools import ToolRegistry
from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.roles import ROLE_SLOT_SET, resolve_role_model

_SUBAGENT_TAIL_TURNS = 4
_MODES_START = "<!-- sake:modes:start -->"
_MODES_END = "<!-- sake:modes:end -->"


def _strip_parent_modes_block(prompt: str) -> str:
    start = prompt.find(_MODES_START)
    if start < 0:
        return prompt
    end = prompt.find(_MODES_END, start + len(_MODES_START))
    if end < 0:
        return prompt
    prefix = prompt[:start]
    suffix = prompt[end + len(_MODES_END) :]
    if prefix.endswith("\n\n") and suffix.startswith("\n\n"):
        return prefix[:-2] + suffix
    if prefix.endswith("\n\n") and not suffix.strip():
        return prefix[:-2]
    if not prefix.strip() and suffix.startswith("\n\n"):
        return suffix[2:]
    return prefix + suffix


class ModelSpecHost(Protocol):
    """Minimal session slice needed to resolve a role or model spec."""

    provider: ProviderClient | None
    profile: str | None
    model: str | None
    role_models: dict[str, str]
    client_for_profile_fn: Any | None

    def _provider_request_kwargs(self) -> dict[str, Any]: ...


class SubagentHost(ModelSpecHost, Protocol):
    """Session slice for spawning a sub-agent.

    ``_provider_request_kwargs`` is a facade method (resolved from the provider
    options helper). ``client_for_profile_fn`` is an injected cross-profile
    client factory. Structural.
    """

    loop_config: LoopConfig
    tasks: TaskLedger
    goal: Any | None
    _subagents_in_flight: int

    @property
    def session(self) -> RuntimeSession: ...


def subagent_context_preamble(
    owner: SubagentHost, *, tail_turns: int | None = _SUBAGENT_TAIL_TURNS
) -> str:
    """Build a structured context preamble for a spawned sub-agent.

    ``tail_turns`` controls how many recent turns are included:
    - default (``_SUBAGENT_TAIL_TURNS = 4``): the partial-fork behaviour
    - ``None``: project ALL visible turns (forked mode — no truncation)
    """
    visible = owner.session.tape.provider_entries()
    recent: list[str] = []
    for entry in visible:
        if entry.kind == TapeEntryKind.USER:
            recent.append(f"User: {entry.payload.get('content', '')}")
        elif entry.kind == TapeEntryKind.ASSISTANT:
            msg = entry.payload.get("message", {})
            if isinstance(msg, dict) and not msg.get("tool_calls"):
                content = str(msg.get("content") or "").strip()
                if content:
                    recent.append(f"Assistant: {content}")
    if len(recent) < 2:
        return ""
    tail = recent if tail_turns is None else recent[-tail_turns:]
    lines = ["[Context from the parent session — recent turns:]"]
    lines.extend(tail)
    if owner.goal is not None and owner.goal.status == "active":
        lines.append(f"[Active goal: {owner.goal.objective}]")
    return "\n".join(lines)


def request_kwargs_for(
    client: ProviderClient | None,
    model: str | None,
) -> dict[str, Any]:
    """Translate reasoning + max_tokens for an arbitrary client+model."""
    if client is None:
        return {}
    reasoning = client.config.reasoning
    if reasoning is None:
        reasoning = model_registry.default_reasoning(model)
    max_tokens = client.config.max_tokens
    if max_tokens is None:
        max_tokens = model_registry.lookup(model).max_tokens
    return client.request_options(reasoning=reasoning, max_tokens=max_tokens)


def resolve_model_spec(
    owner: ModelSpecHost,
    spec: str | None,
) -> tuple[ProviderClient, str | None, dict[str, Any]]:
    """Resolve a model spec (slot name, ``<profile>@<model>``, alias, or
    ``inherit``/None) to ``(client, model, request_kwargs)``. Cross-provider via
    ``owner.client_for_profile_fn``. Unassigned slot / inherit → the owner's own
    provider+model. Shared by sub-agents and aspect jobs (compaction, judge)."""
    assert owner.provider is not None
    if not spec or spec == "inherit":
        return owner.provider, owner.model, owner._provider_request_kwargs()
    if spec in ROLE_SLOT_SET:
        # Reserved role-slot name: resolve through the role table *before* the
        # model-alias table (a slot name wins over a same-named shortcut). An
        # unassigned slot falls back to the DEFAULT model, exactly like inherit.
        slot_spec = resolve_role_model(spec, owner.role_models)
        if slot_spec is None:
            return owner.provider, owner.model, owner._provider_request_kwargs()
        spec = slot_spec
    if "@" in spec:
        profile, model = spec.split("@", 1)
        model = model_registry.resolve_alias(model)
    else:
        profile, model = owner.profile, model_registry.resolve_alias(spec)
    if profile == owner.profile and model == owner.model:
        return owner.provider, owner.model, owner._provider_request_kwargs()
    if profile is not None and profile != owner.profile:
        if owner.client_for_profile_fn is None:
            msg = f"cross-profile model {spec!r} needs a client factory"
            raise RuntimeError(msg)
        client = owner.client_for_profile_fn(profile, model)
        return client, model, request_kwargs_for(client, model)
    return owner.provider, model, request_kwargs_for(owner.provider, model)


def spec_profile(owner: Any, spec: str | None) -> str | None:
    """The profile a model spec runs on, as ``resolve_model_spec`` picks it."""
    if spec in ROLE_SLOT_SET:
        spec = resolve_role_model(spec, getattr(owner, "role_models", {}))
    if spec and "@" in spec:
        return spec.split("@", 1)[0]
    return getattr(owner, "profile", None)


def resolve_subagent_runtime(
    owner: SubagentHost,
    spec: str | None,
) -> tuple[ProviderClient, str | None, dict[str, Any]]:
    """Resolve a sub-agent model spec to ``(client, model, request_kwargs)``."""
    return resolve_model_spec(owner, spec)


def tree_tracker(owner: SubagentHost) -> SubagentTreeTracker:
    """Return the owner's sub-agent tree tracker, attaching one on first use."""
    tracker = getattr(owner, "subagent_tree", None)
    if not isinstance(tracker, SubagentTreeTracker):
        tracker = SubagentTreeTracker()
        owner.subagent_tree = tracker  # pyright: ignore[reportAttributeAccessIssue]
    return tracker


async def _emit_lifecycle(
    owner: SubagentHost, child_id: str, name: str, role: str | None, status: str
) -> None:
    emit = getattr(owner.session.bus, "emit", None)
    if callable(emit):
        outcome = emit(
            RuntimeEvent(
                "subagent.lifecycle",
                {"child_id": child_id, "name": name, "role": role, "status": status},
            )
        )
        if inspect.isawaitable(outcome):
            await outcome


async def run_subagent(
    owner: SubagentHost,
    task: str,
    registry: ToolRegistry,
    model: str | None,
    prompt_suffix: str = "",
    context: ContextProjection = "partial",
) -> str:
    """Seed a fresh tape, run the loop, record start/finish events.

    ``context`` controls how much parent context the sub-agent sees:
    - ``"fresh"``: only the task is seeded (no preamble)
    - ``"partial"``: 4-turn tail preamble then task (default, today's behaviour)
    - ``"forked"``: full visible transcript slice then task
    """
    return (
        await _run_subagent(owner, task, registry, model, prompt_suffix, context)
    ).text


async def run_structured_subagent(
    owner: SubagentHost,
    task: str,
    registry: ToolRegistry,
    model: str | None,
    schema: type[BaseModel],
    *,
    seal: StructuredOutputSeal | None = None,
    prompt_suffix: str = "",
    context: ContextProjection = "partial",
    child_id: str | None = None,
    parent_id: str | None = None,
) -> SubagentOutput:
    """Run a sub-agent whose final message must validate against ``schema``.

    Several runs may share one ``seal``; only the first valid output commits.
    A rejected output leaves the seal open, so rerun with the same seal to retry.
    """
    return await _run_subagent(
        owner,
        task,
        registry,
        model,
        prompt_suffix,
        context,
        schema=schema,
        seal=seal or StructuredOutputSeal(),
        child_id=child_id,
        parent_id=parent_id,
    )


async def _run_subagent(
    owner: SubagentHost,
    task: str,
    registry: ToolRegistry,
    model: str | None,
    prompt_suffix: str,
    context: ContextProjection,
    *,
    schema: type[BaseModel] | None = None,
    seal: StructuredOutputSeal | None = None,
    child_id: str | None = None,
    parent_id: str | None = None,
) -> SubagentOutput:
    seal = seal or StructuredOutputSeal()
    if owner.provider is None:
        return SubagentOutput("No model selected; cannot spawn sub-agent.", seal)
    tracker = tree_tracker(owner)
    child_id = child_id or f"sub-{uuid.uuid4().hex[:8]}"
    agent_name = child_id
    agent_role = model
    try:
        depth = tracker.register(
            child_id,
            parent_id=parent_id,
            task=task,
            name=agent_name,
            role=agent_role,
        )
    except (SubagentDepthExceeded, UnknownSubagentParent) as exc:
        owner.session.tape.append_event("subagent.rejected", {"reason": str(exc)})
        return SubagentOutput(f"Cannot spawn sub-agent: {exc}", seal)
    await _emit_lifecycle(owner, child_id, agent_name, agent_role, "running")
    final_status: str = "done"
    try:
        client, sub_model, sub_kwargs = resolve_subagent_runtime(owner, model)
    except (KeyError, RuntimeError) as exc:
        tracker.mark_done(child_id, status="failed")
        await _emit_lifecycle(owner, child_id, agent_name, agent_role, "failed")
        return SubagentOutput(f"Cannot spawn sub-agent: {exc}", seal, depth=depth)
    fork = InMemoryTape()
    if context != "fresh":
        tail = None if context == "forked" else _SUBAGENT_TAIL_TURNS
        preamble = subagent_context_preamble(owner, tail_turns=tail)
        if preamble:
            fork.append_user(preamble)
    fork.append_user(task)
    base_prompt = _strip_parent_modes_block(owner.session.config.system_prompt)
    updates: dict[str, Any] = {
        "task_ledger_context": owner.tasks.render(),
        "system_prompt": (
            f"{base_prompt}\n\n{prompt_suffix}".strip()
            if prompt_suffix
            else base_prompt
        ),
    }
    base_config = owner.session.config.model_copy(update=updates)
    workspace = getattr(base_config, "workspace", None)
    parent_roots = getattr(base_config, "roots", None)
    artifact_grants = (
        tuple(
            grant
            for grant in parent_roots.read_grants
            if grant.path == artifacts_root(workspace)
        )
        if parent_roots is not None and workspace is not None
        else ()
    )
    sub_config = base_config.model_copy(
        update={
            "confine_reads": True,
            "roots": (
                AccessRoots(primary=workspace, read_grants=artifact_grants)
                if workspace is not None
                else None
            ),
        }
    )
    sub = RuntimeSession(
        sub_config,
        registry,
        policy=owner.session.executor.policy,
        tape=fork,
    )
    sub.bus.subscribe(owner.session.bus.emit, event_type=ApprovalRequest)
    sub.bus.subscribe(owner.session.bus.emit, event_type=BeforeToolCall)
    owner._subagents_in_flight += 1
    owner.session.tape.append_event(
        "subagent.start",
        {"task": task, "model": sub_model, "child_id": child_id, "depth": depth},
    )
    # ponytail: mirrors config.DEFAULT_SESSION_MAX_STEPS (harness avoids config).
    sub_loop_config = (
        owner.loop_config
        if owner.loop_config.max_steps is not None
        else owner.loop_config.model_copy(update={"max_steps": 60})
    )
    sub_token = enter_subagent_context()
    model_token = enter_active_model(sub_model, spec=model or sub_model)
    try:
        metered_client = MeteredClient(
            client,
            owner.session.tape,
            source="subagent",
            caller=child_id,
            provider=spec_profile(owner, model),
        )
        result = await AgentLoop(
            metered_client,
            sub,
            sub_loop_config,
            model=sub_model,
            request_kwargs=sub_kwargs,
            propagate_cancel=True,
        ).run()
        commit = SealCommitResult(SealState.OPEN)
        if schema is not None and result.status is not LoopStatus.CANCELLED:
            commit = await seal.try_commit(result.assistant_text, schema)
    except asyncio.CancelledError:
        final_status = "cancelled"
        owner.session.tape.append_event(
            "subagent.cancelled",
            {
                "task": task,
                "model": sub_model,
                "steps": sum(
                    1 for entry in fork.entries if entry.kind == TapeEntryKind.ASSISTANT
                ),
            },
        )
        raise
    except Exception:
        final_status = "failed"
        raise
    finally:
        leave_active_model(model_token)
        leave_subagent_context(sub_token)
        owner._subagents_in_flight -= 1
        resolved = locals().get("result")
        if final_status == "done" and resolved is not None:
            if resolved.status is LoopStatus.CANCELLED:
                final_status = "cancelled"
            elif resolved.status in (
                LoopStatus.PROVIDER_ERROR,
                LoopStatus.TOOL_ERROR,
            ):
                final_status = "failed"
        tracker.mark_done(child_id, status=final_status)  # type: ignore[arg-type]
        await _emit_lifecycle(owner, child_id, agent_name, agent_role, final_status)
    if result.status is LoopStatus.CANCELLED:
        owner.session.tape.append_event(
            "subagent.cancelled",
            {"task": task, "model": sub_model, "steps": len(result.steps)},
        )
        text = result.assistant_text or "(sub-agent cancelled)"
    else:
        owner.session.tape.append_event(
            "subagent.finish",
            {
                "status": result.status.value,
                "steps": len(result.steps),
                "error": getattr(result, "error", None),
                "error_type": getattr(result, "error_type", None),
            },
        )
        text = result.assistant_text or "(sub-agent produced no output)"
    if schema is not None:
        owner.session.tape.append_event(
            "subagent.output_seal",
            {
                "child_id": child_id,
                "committed": commit.committed,
                "already_sealed": commit.already_sealed,
                "errors": list(commit.errors),
            },
        )
    return SubagentOutput(text, seal, commit=commit, child_id=child_id, depth=depth)
