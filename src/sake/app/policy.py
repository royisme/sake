"""Runtime approval policy and channel-side approval handlers."""

import inspect
from collections.abc import Awaitable, Callable, MutableSet

from sake.agent.harness import AskUser, Choice, Question
from sake.agent.runtime import ApprovalRequest, ToolPolicyRequest
from sake.agent.runtime.types import ToolPolicyCallback
from sake.agent.tools import ToolSideEffect
from sake.agent.tools.policy import PolicyDecision

APPROVAL_REQUIRED = "approval_required"


def approval_policy(
    allowlist: MutableSet[str],
    *,
    base_policy: ToolPolicyCallback | None = None,
    trusted: bool | None = None,
) -> ToolPolicyCallback:
    """Create a policy that silently allows reads and marks approvals.

    ``trusted`` reflects the directory's trust decision: ``True`` auto-allows
    side-effecting tools (no prompts), ``False`` makes the session read-only
    (side effects denied), ``None`` emits an ApprovalRequest through the
    runtime EventBus.
    """

    async def decide(request: ToolPolicyRequest) -> PolicyDecision:
        if base_policy is not None:
            base_decision = base_policy(request)
            if inspect.isawaitable(base_decision):
                base_decision = await base_decision
            if not base_decision.allowed or base_decision.fatal:
                return base_decision

        if request.side_effect in (ToolSideEffect.NONE, ToolSideEffect.READ):
            return PolicyDecision(allowed=True, reason="read-only tool allowed")
        if trusted is True:
            return PolicyDecision(allowed=True, reason="trusted workspace")
        if trusted is False:
            return PolicyDecision(
                allowed=False,
                reason="untrusted directory: read-only (run from a trusted dir)",
            )
        if request.tool_name in allowlist:
            return PolicyDecision(allowed=True, reason="tool allowed for session")

        return PolicyDecision(
            allowed=True,
            reason="approval required",
            metadata={"approval_required": True},
        )

    return decide


def approval_event_handler(
    ask_user: AskUser,
    allowlist: MutableSet[str],
) -> Callable[[ApprovalRequest], Awaitable[None]]:
    """Return an EventBus handler that resolves ApprovalRequest events."""

    async def handle(event: ApprovalRequest) -> None:
        prompt = f"Allow tool `{event.tool_name}`?"
        if event.arguments_summary:
            summary = event.arguments_summary[:300]
            if len(event.arguments_summary) > 300:
                summary += "…"
            prompt = f"{prompt}\n\n{summary}"
        answer = await ask_user(
            Question(
                prompt=prompt,
                options=[
                    Choice(label=option.label, value=option.value)
                    for option in event.options
                ],
            ),
        )
        if answer == "always":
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
