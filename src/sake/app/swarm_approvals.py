"""Single-decision worker→human approval routing (swarm.md §7.2).

Each worker session gets a dedicated approval handler bound by the composition
root: the worker's EventBus is never forwarded to the parent session's bus,
the ``always`` scope is a per-worker allowlist, and an unknown or disconnected
owner endpoint fails closed with a deny.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sake.agent.harness import Choice, Question
from sake.agent.runtime import ApprovalRequest, ToolPolicyRequest
from sake.agent.runtime.types import ToolPolicyCallback
from sake.agent.tools.policy import PolicyDecision
from sake.app.policy import approval_policy

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession

log = logging.getLogger(__name__)

AskOwner = Callable[[Question], Awaitable[str]]


@dataclass(frozen=True)
class WorkerRoute:
    """Immutable owner mapping for one worker session."""

    worker_sid: str
    swarm_id: str
    coordinator_sid: str
    member_name: str


def swarm_prefix(member_name: str) -> str:
    """The question prefix marking one worker's approval request."""
    return f"[swarm:{member_name}]"


class SwarmApprovalRouter:
    """Resolve worker approvals to their owner endpoint; fail closed."""

    def __init__(self) -> None:
        self._routes: dict[str, WorkerRoute] = {}
        self._allowlists: dict[str, set[str]] = {}

    def register(self, route: WorkerRoute) -> None:
        """Install the immutable route plus a fresh per-worker allowlist."""
        self._routes[route.worker_sid] = route
        self._allowlists.setdefault(route.worker_sid, set())

    def resolve(self, worker_sid: str) -> WorkerRoute | None:
        """The route for one worker session, or None (fail-closed signal)."""
        return self._routes.get(worker_sid)

    def allowlist_for(self, worker_sid: str) -> set[str]:
        """The worker's private ``always`` allowlist."""
        return self._allowlists.setdefault(worker_sid, set())

    def forget(self, swarm_id: str) -> None:
        """Drop every route and allowlist belonging to one swarm."""
        stale = [
            sid for sid, route in self._routes.items() if route.swarm_id == swarm_id
        ]
        for sid in stale:
            del self._routes[sid]
            self._allowlists.pop(sid, None)

    def wrap_policy(
        self,
        worker_sid: str,
        base: ToolPolicyCallback | None,
        *,
        trusted: bool | None = None,
    ) -> ToolPolicyCallback:
        """Rebuild one worker's policy so ``always`` stays worker-scoped.

        A base decision that allows without asking (trusted workspace,
        read-only tool) passes through untouched; only a base
        ``approval_required`` decision consults the worker-scoped allowlist.
        """
        if base is None:
            return approval_policy(self.allowlist_for(worker_sid), trusted=trusted)
        allowlist = self.allowlist_for(worker_sid)

        async def decide(request: ToolPolicyRequest) -> PolicyDecision:
            decision = base(request)
            if inspect.isawaitable(decision):
                decision = await decision
            if not decision.allowed or decision.fatal:
                return decision
            if decision.metadata.get("approval_required") is not True:
                return decision
            if request.tool_name in allowlist:
                return PolicyDecision(allowed=True, reason="tool allowed for worker")
            return decision

        return decide

    def bind(self, session: AgentSession, *, ask_owner: AskOwner) -> None:
        """Subscribe the dedicated single-decision handler on the worker bus.

        The handler preserves the original ``(worker_sid, request_id,
        tool_call_id)``: it resolves the very ``ApprovalRequest`` the worker
        executor emitted, never a forwarded copy.
        """
        worker_sid = session.record.meta.id
        session.session.bus.subscribe(
            self._handler(worker_sid, ask_owner), event_type=ApprovalRequest
        )

    def _handler(
        self, worker_sid: str, ask_owner: AskOwner
    ) -> Callable[[ApprovalRequest], Awaitable[None]]:
        resolved: set[str] = set()

        async def handle(event: ApprovalRequest) -> None:
            if event.request_id in resolved:
                return
            resolved.add(event.request_id)
            route = self._routes.get(worker_sid)
            if route is None:
                event.resolve(_deny(event))
                return
            try:
                answer = await asyncio.wait_for(
                    ask_owner(_question(route, event)), event.timeout_seconds
                )
            except TimeoutError:
                log.warning("swarm approval for %r timed out", route.member_name)
                answer = _deny(event)
            except Exception:
                log.exception("swarm approval routing failed for %r", route.member_name)
                answer = _deny(event)
            if answer == "always":
                self._allowlists[worker_sid].add(event.tool_name)
            event.resolve(answer)

        return handle


def _question(route: WorkerRoute, event: ApprovalRequest) -> Question:
    """The owner-facing question: prefixed, with the bounded option set."""
    prompt = f"{swarm_prefix(route.member_name)} Allow tool `{event.tool_name}`?"
    if event.arguments_summary:
        summary = event.arguments_summary[:300]
        if len(event.arguments_summary) > 300:
            summary += "…"
        prompt = f"{prompt}\n\n{summary}"
    return Question(
        prompt=prompt,
        options=[
            Choice(label=option.label, value=option.value) for option in event.options
        ],
    )


def _deny(event: ApprovalRequest) -> str:
    """The fail-closed answer: ``deny`` when offered, else the first option."""
    for option in event.options:
        if option.value == "deny":
            return option.value
    return event.options[0].value if event.options else "deny"


__all__ = ["AskOwner", "SwarmApprovalRouter", "WorkerRoute", "swarm_prefix"]
