"""Sub-agent execution helpers for ``AgentSession``."""

from __future__ import annotations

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
from sake.agent.runtime.events import ApprovalRequest, BeforeToolCall
from sake.agent.tools import ToolRegistry
from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.types import ReasoningLevel
from sake.roles import ROLE_SLOT_SET, resolve_role_model

_SUBAGENT_TAIL_TURNS = 4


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
        reasoning = (
            model_registry.lookup(model).default_reasoning or ReasoningLevel.NONE
        )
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
    try:
        depth = tracker.register(child_id, parent_id=parent_id, task=task)
    except (SubagentDepthExceeded, UnknownSubagentParent) as exc:
        owner.session.tape.append_event("subagent.rejected", {"reason": str(exc)})
        return SubagentOutput(f"Cannot spawn sub-agent: {exc}", seal)
    try:
        client, sub_model, sub_kwargs = resolve_subagent_runtime(owner, model)
    except (KeyError, RuntimeError) as exc:
        tracker.mark_done(child_id)
        return SubagentOutput(f"Cannot spawn sub-agent: {exc}", seal, depth=depth)
    fork = InMemoryTape()
    if context != "fresh":
        tail = None if context == "forked" else _SUBAGENT_TAIL_TURNS
        preamble = subagent_context_preamble(owner, tail_turns=tail)
        if preamble:
            fork.append_user(preamble)
    fork.append_user(task)
    updates: dict[str, Any] = {"task_ledger_context": owner.tasks.render()}
    if prompt_suffix:
        updates["system_prompt"] = (
            f"{owner.session.config.system_prompt}\n\n{prompt_suffix}".strip()
        )
    sub_config = owner.session.config.model_copy(update=updates)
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
    try:
        result = await AgentLoop(
            client,
            sub,
            owner.loop_config,
            model=sub_model,
            request_kwargs=sub_kwargs,
        ).run()
        commit = SealCommitResult(SealState.OPEN)
        if schema is not None and result.status is not LoopStatus.CANCELLED:
            commit = await seal.try_commit(result.assistant_text, schema)
    finally:
        owner._subagents_in_flight -= 1
        tracker.mark_done(child_id)
    if result.status is LoopStatus.CANCELLED:
        owner.session.tape.append_event(
            "subagent.cancelled",
            {"task": task, "model": sub_model},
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
