"""Runtime approval policy and channel-side approval handlers."""

import inspect
from collections.abc import Awaitable, Callable, MutableSet
from contextvars import ContextVar
from typing import NamedTuple

from sake.agent.harness import AskUser, Choice, Question
from sake.agent.runtime import ApprovalRequest, ToolPolicyRequest
from sake.agent.runtime.types import ToolPolicyCallback
from sake.agent.tools import ToolSideEffect
from sake.agent.tools.policy import PolicyDecision
from sake.app.permission_mode import PermissionMode, is_tool_allowed_in_plan
from sake.app.policy_format import (
    _DECIDING as _DECIDING,
)
from sake.app.policy_format import (
    _SUMMARY_CHARS as _SUMMARY_CHARS,
)
from sake.app.policy_format import (
    _approval_arguments as _approval_arguments,
)
from sake.app.policy_format import (
    _approval_detail as _approval_detail,
)
from sake.app.policy_format import (
    _deciding as _deciding,
)
from sake.app.policy_format import (
    _escape_unprintable as _escape_unprintable,
)
from sake.capability.codemode.dispatcher import (
    RunGrants,
    current_mcp_target,
    current_run_grants,
)

APPROVAL_REQUIRED = "approval_required"
EDIT_TOOLS: frozenset[str] = frozenset({"write", "edit"})
NEVER_ALLOWLIST_TOOLS: frozenset[str] = frozenset(
    {"run_code", "ctx_purge", "mcp__call"}
)
RUN_SCOPE_OPTION = Choice(
    label="Allow this run: all calls to this tool in this run_code only",
    value="allow_run",
)


class _RunScope(NamedTuple):
    grants: RunGrants
    target: tuple[str, str]


# Set only when the mode rules are what asks, the one prompt a run grant answers.
_ASKED_SCOPE: ContextVar[_RunScope | None] = ContextVar(
    "approval_run_scope", default=None
)


def _run_scope(request: ToolPolicyRequest) -> _RunScope | None:
    """Return the run-scoped grant slot of an ``mcp__call`` nested in run_code."""
    if request.tool_name != "mcp__call":
        return None
    grants = current_run_grants(request.tool_call_id)
    # Resolve from the post-BeforeToolCall-rewrite arguments: a hook may have
    # rewritten server/tool, and the grant must cover what will actually run.
    # An ambiguous rewritten alias raises ValueError; the caller denies it.
    resolved = current_mcp_target(request.arguments)
    if resolved is not None:
        if grants is None:
            return None
        return _RunScope(grants, resolved)
    server = getattr(request.arguments, "server", None)
    tool = getattr(request.arguments, "tool", None)
    if grants is None or not isinstance(server, str) or not isinstance(tool, str):
        return None
    return _RunScope(grants, (server, tool))


def _begin_decision(request: ToolPolicyRequest) -> None:
    _DECIDING.set(request)
    _ASKED_SCOPE.set(None)


def _arg_scope(arguments: object) -> str | None:
    if isinstance(arguments, dict):
        raw = arguments.get("scope")
        return str(raw) if raw is not None else None
    raw = getattr(arguments, "scope", None)
    return str(raw) if raw is not None else None


def _mandatory_decision(
    request: ToolPolicyRequest,
    *,
    live_trusted: bool | None,
    is_run_code_sandboxed: Callable[[], bool] | None,
) -> PolicyDecision | None:
    """Enforce non-waivable consent/trust gates across default and custom policies."""
    if request.tool_name == "run_code":
        if is_run_code_sandboxed is not None and is_run_code_sandboxed():
            return None
        if live_trusted is False:
            return PolicyDecision(
                allowed=False,
                reason="untrusted directory: unsandboxed run_code disabled",
            )
        return PolicyDecision(
            allowed=True,
            reason="unsandboxed run_code requires one-time approval",
            metadata={"approval_required": True, "allow_always": False},
        )
    if request.tool_name == "ctx_index" and live_trusted is False:
        return PolicyDecision(
            allowed=False,
            reason="untrusted directory: ctx_index disabled",
        )
    if (
        request.tool_name == "ctx_search"
        and _arg_scope(request.arguments) == "project"
        and live_trusted is False
    ):
        return PolicyDecision(
            allowed=False,
            reason="untrusted directory: project-scoped ctx_search disabled",
        )
    if request.tool_name == "ctx_purge":
        if live_trusted is False:
            return PolicyDecision(
                allowed=False,
                reason="untrusted directory: read-only (run from a trusted dir)",
            )
        if _arg_scope(request.arguments) == "project":
            return PolicyDecision(
                allowed=True,
                reason="project-scoped ctx_purge requires explicit approval",
                metadata={"approval_required": True, "allow_always": False},
            )
    return None


def _plan_denied(request: ToolPolicyRequest) -> PolicyDecision:
    return PolicyDecision(
        allowed=False,
        reason=f"plan mode: '{request.tool_name}' is blocked (read-only planning)",
    )


def tighten_for_mode(
    request: ToolPolicyRequest,
    decision: PolicyDecision,
    *,
    mode: PermissionMode,
    allowlist: MutableSet[str],
) -> PolicyDecision:
    """Apply ``mode`` on top of a mode-unaware decision; never loosens it."""
    if not decision.allowed or decision.fatal:
        return decision
    if mode is PermissionMode.PLAN:
        if is_tool_allowed_in_plan(request.tool_name, request.side_effect):
            return decision
        return _plan_denied(request)
    if (
        mode is PermissionMode.AUTO
        or decision.metadata.get(APPROVAL_REQUIRED) is True
        or request.side_effect in (ToolSideEffect.NONE, ToolSideEffect.READ)
        or (mode is PermissionMode.ACCEPT_EDITS and request.tool_name in EDIT_TOOLS)
    ):
        return decision
    return _ask_or_allowlist(request, allowlist)


def enforce_mandatory_policy(
    inner: ToolPolicyCallback,
    *,
    trusted: bool | None = None,
    trust_fn: Callable[[], bool | None] | None = None,
    is_run_code_sandboxed: Callable[[], bool] | None = None,
    mode_fn: Callable[[], PermissionMode] | None = None,
    allowlist: MutableSet[str] | None = None,
) -> ToolPolicyCallback:
    """Wrap any policy so trust, one-time-consent, and mode rules always apply."""
    session_allowlist: MutableSet[str] = allowlist if allowlist is not None else set()

    async def decide(request: ToolPolicyRequest) -> PolicyDecision:
        _begin_decision(request)
        base = inner(request)
        if inspect.isawaitable(base):
            base = await base
        if not base.allowed or base.fatal:
            return base
        live_trusted = trust_fn() if trust_fn is not None else trusted
        mandatory = _mandatory_decision(
            request,
            live_trusted=live_trusted,
            is_run_code_sandboxed=is_run_code_sandboxed,
        )
        decision = mandatory if mandatory is not None else base
        if live_trusted is False and request.side_effect not in (
            ToolSideEffect.NONE,
            ToolSideEffect.READ,
        ):
            return PolicyDecision(
                allowed=False,
                reason="untrusted directory: read-only (run from a trusted dir)",
            )
        if mode_fn is None:
            return decision
        return tighten_for_mode(
            request, decision, mode=mode_fn(), allowlist=session_allowlist
        )

    return decide


def _ask_or_allowlist(
    request: ToolPolicyRequest,
    allowlist: MutableSet[str],
) -> PolicyDecision:
    if (
        request.tool_name in allowlist
        and request.tool_name not in NEVER_ALLOWLIST_TOOLS
    ):
        return PolicyDecision(allowed=True, reason="tool allowed for session")
    try:
        scope = _run_scope(request)
    except ValueError as exc:
        return PolicyDecision(allowed=False, reason=f"ambiguous MCP target: {exc}")
    if scope is not None and scope.target in scope.grants.allowed:
        scope.grants.run_granted_calls[request.tool_call_id] = scope.target
        return PolicyDecision(allowed=True, reason="MCP tool allowed for this run_code")
    _ASKED_SCOPE.set(scope)

    meta: dict[str, object] = {"approval_required": True}
    if request.tool_name in NEVER_ALLOWLIST_TOOLS:
        meta["allow_always"] = False
    return PolicyDecision(
        allowed=True,
        reason="approval required",
        metadata=meta,
    )


def _legacy_decide(
    request: ToolPolicyRequest,
    allowlist: MutableSet[str],
    *,
    live_trusted: bool | None,
    is_run_code_sandboxed: Callable[[], bool] | None,
) -> PolicyDecision:
    if (
        request.tool_name == "run_code"
        and is_run_code_sandboxed is not None
        and is_run_code_sandboxed()
    ):
        return PolicyDecision(
            allowed=True,
            reason="sandboxed run_code; nested calls gated individually",
        )
    if request.side_effect in (ToolSideEffect.NONE, ToolSideEffect.READ):
        return PolicyDecision(allowed=True, reason="read-only tool allowed")
    if live_trusted is True:
        return PolicyDecision(allowed=True, reason="trusted workspace")
    if live_trusted is False:
        return PolicyDecision(
            allowed=False,
            reason="untrusted directory: read-only (run from a trusted dir)",
        )
    return _ask_or_allowlist(request, allowlist)


def _mode_decide(
    request: ToolPolicyRequest,
    allowlist: MutableSet[str],
    *,
    mode: PermissionMode,
    live_trusted: bool | None,
    is_run_code_sandboxed: Callable[[], bool] | None,
) -> PolicyDecision:
    if mode is PermissionMode.PLAN:
        if not is_tool_allowed_in_plan(request.tool_name, request.side_effect):
            return _plan_denied(request)
        if live_trusted is False and request.side_effect not in (
            ToolSideEffect.NONE,
            ToolSideEffect.READ,
        ):
            return PolicyDecision(
                allowed=False,
                reason="untrusted directory: read-only (run from a trusted dir)",
            )
        return PolicyDecision(
            allowed=True,
            reason="read-only tool allowed in plan mode",
        )

    if request.side_effect in (ToolSideEffect.NONE, ToolSideEffect.READ):
        return PolicyDecision(allowed=True, reason="read-only tool allowed")
    if live_trusted is False:
        return PolicyDecision(
            allowed=False,
            reason="untrusted directory: read-only (run from a trusted dir)",
        )
    if (
        request.tool_name == "run_code"
        and is_run_code_sandboxed is not None
        and is_run_code_sandboxed()
    ):
        return PolicyDecision(
            allowed=True,
            reason="sandboxed run_code; nested calls gated individually",
        )
    if mode is PermissionMode.AUTO and live_trusted is True:
        return PolicyDecision(allowed=True, reason="trusted workspace")
    if mode is PermissionMode.ACCEPT_EDITS and request.tool_name in EDIT_TOOLS:
        return PolicyDecision(allowed=True, reason="accept_edits mode")
    return _ask_or_allowlist(request, allowlist)


def approval_policy(
    allowlist: MutableSet[str],
    *,
    base_policy: ToolPolicyCallback | None = None,
    trusted: bool | None = None,
    trust_fn: Callable[[], bool | None] | None = None,
    is_run_code_sandboxed: Callable[[], bool] | None = None,
    mode_fn: Callable[[], PermissionMode] | None = None,
) -> ToolPolicyCallback:
    """Create a policy that silently allows reads and marks approvals.

    ``trusted`` reflects the directory's trust decision: ``True`` auto-allows
    side-effecting tools (no prompts), ``False`` makes the session read-only
    (side effects denied), ``None`` emits an ApprovalRequest through the
    runtime EventBus.
    """

    async def decide(request: ToolPolicyRequest) -> PolicyDecision:
        _begin_decision(request)
        base_approval: PolicyDecision | None = None
        if base_policy is not None:
            base_decision = base_policy(request)
            if inspect.isawaitable(base_decision):
                base_decision = await base_decision
            if not base_decision.allowed or base_decision.fatal:
                return base_decision
            if base_decision.metadata.get(APPROVAL_REQUIRED) is True:
                base_approval = base_decision

        live_trusted = trust_fn() if trust_fn is not None else trusted
        mode = mode_fn() if mode_fn is not None else None

        mandatory = _mandatory_decision(
            request,
            live_trusted=live_trusted,
            is_run_code_sandboxed=is_run_code_sandboxed,
        )
        if mandatory is not None:
            if not mandatory.allowed:
                return mandatory
            if mode is PermissionMode.PLAN and not is_tool_allowed_in_plan(
                request.tool_name, request.side_effect
            ):
                return _plan_denied(request)
            return mandatory

        if base_approval is not None:
            if mode is PermissionMode.PLAN and not is_tool_allowed_in_plan(
                request.tool_name, request.side_effect
            ):
                return _plan_denied(request)
            return base_approval

        if mode is None:
            return _legacy_decide(
                request,
                allowlist,
                live_trusted=live_trusted,
                is_run_code_sandboxed=is_run_code_sandboxed,
            )
        return _mode_decide(
            request,
            allowlist,
            mode=mode,
            live_trusted=live_trusted,
            is_run_code_sandboxed=is_run_code_sandboxed,
        )

    return decide


def approval_event_handler(
    ask_user: AskUser,
    allowlist: MutableSet[str],
) -> Callable[[ApprovalRequest], Awaitable[None]]:
    """Return an EventBus handler that resolves ApprovalRequest events."""

    async def ask(event: ApprovalRequest, *, run_scoped: bool = False) -> str:
        prompt = f"Allow tool `{event.tool_name}`?"
        if detail := _approval_detail(event):
            prompt = f"{prompt}\n\n{detail}"
        options = [
            Choice(label=option.label, value=option.value) for option in event.options
        ]
        if run_scoped:
            prompt += (
                '\n"Allow this run" covers all calls to this tool in this run_code '
                "only, whatever their arguments."
            )
            options.insert(1, RUN_SCOPE_OPTION)
        return await ask_user(Question(prompt=prompt, options=options))

    async def handle(event: ApprovalRequest) -> None:
        scope = _ASKED_SCOPE.get() if _deciding(event) is not None else None
        if scope is not None:
            async with scope.grants.prompt_lock:
                if scope.target not in scope.grants.allowed:
                    answer = await ask(event, run_scoped=True)
                    if answer != RUN_SCOPE_OPTION.value:
                        event.resolve(answer)
                        return
                    scope.grants.allowed.add(scope.target)
                scope.grants.run_granted_calls[event.tool_call_id] = scope.target
            event.resolve("once")
            return
        answer = await ask(event)
        if answer == "always" and event.tool_name not in NEVER_ALLOWLIST_TOOLS:
            allowlist.add(event.tool_name)
        event.resolve(answer)

    return handle


def interactive_policy(
    ask_user: AskUser,
    allowlist: MutableSet[str],
    *,
    base_policy: ToolPolicyCallback | None = None,
    trusted: bool | None = None,
) -> ToolPolicyCallback:
    """Backward-compatible alias for the pure approval policy.

    ``ask_user`` is intentionally unused; new composition wires it as an
    ApprovalRequest handler on the EventBus.
    """
    _ = ask_user
    return approval_policy(
        allowlist,
        base_policy=base_policy,
        trusted=trusted,
    )
