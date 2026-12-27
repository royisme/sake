"""Approval prompt formatting helpers and active-request context."""

import json
from contextvars import ContextVar
from typing import Any

from sake.agent.runtime import ApprovalRequest, ToolPolicyRequest

_SUMMARY_CHARS = 300
# The approval event carries only a capped summary, so the request being decided is
# handed to the handler, which runs later in the same task.
_DECIDING: ContextVar[ToolPolicyRequest | None] = ContextVar(
    "approval_request", default=None
)


def _deciding(event: ApprovalRequest) -> ToolPolicyRequest | None:
    request = _DECIDING.get()
    if (
        request is not None
        and request.tool_call_id == event.tool_call_id
        and request.tool_name == event.tool_name
    ):
        return request
    return None


def _approval_arguments(event: ApprovalRequest) -> dict[str, Any]:
    request = _deciding(event)
    if request is not None:
        return request.arguments.model_dump(mode="json")
    try:
        parsed = json.loads(event.arguments_summary)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _escape_unprintable(text: str) -> str:
    """Keep terminal controls and bidi marks from disguising reviewed code."""
    return "".join(
        char
        if char in "\n\t" or char.isprintable()
        else char.encode("unicode_escape").decode("ascii")
        for char in text
    )


def _approval_detail(event: ApprovalRequest) -> str:
    """Return what the user reviews: whole scripts, and MCP targets first."""
    summary = event.arguments_summary
    if event.tool_name == "run_code":
        code = _approval_arguments(event).get("code")
        if not isinstance(code, str):
            return summary
        size = f"{len(code.splitlines())} lines, {len(code)} chars"
        return f"Python script ({size}):\n{_escape_unprintable(code)}"
    if event.tool_name == "mcp__call":
        arguments = _approval_arguments(event)
        if "server" in arguments and "tool" in arguments:
            payload = json.dumps(arguments.get("arguments"), sort_keys=True)
            shown = payload[:_SUMMARY_CHARS]
            if len(payload) > _SUMMARY_CHARS:
                shown += f"… [truncated, {len(payload)} chars total]"
            return (
                f"server: {json.dumps(arguments['server'])}\n"
                f"tool: {json.dumps(arguments['tool'])}\n"
                f"arguments: {shown}"
            )
    if len(summary) > _SUMMARY_CHARS:
        return f"{summary[:_SUMMARY_CHARS]}…"
    return summary
