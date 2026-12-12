"""Policy metadata helpers for the harness layer.

This module does not enforce policy. It only provides classifications that the
harness can consume before runtime executes a tool.
"""

from dataclasses import dataclass

from pydantic import BaseModel, Field

from sake.agent.tools.types import (
    ToolDefinition,
    ToolPermission,
    ToolSideEffect,
)


@dataclass(frozen=True)
class ToolPolicyMetadata:
    """Small immutable policy view of a tool definition."""

    name: str
    permission: ToolPermission
    side_effect: ToolSideEffect


def metadata_for(tool: ToolDefinition) -> ToolPolicyMetadata:
    """Return the policy-relevant subset of a tool definition."""
    return ToolPolicyMetadata(
        name=tool.name,
        permission=tool.permission,
        side_effect=tool.side_effect,
    )


class PolicyDecision(BaseModel):
    """Decision returned by harness policy callbacks."""

    allowed: bool
    reason: str
    fatal: bool = False
    metadata: dict[str, object] = Field(default_factory=dict)
