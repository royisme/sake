"""Shared types for agent tool definitions and execution results."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sake.provider.types.media import ImageAttachment


class ToolSideEffect(StrEnum):
    """Side-effect class advertised to harness policy."""

    NONE = "none"
    READ = "read"
    WRITE = "write"
    NETWORK = "network"
    GIT = "git"


class PathAction(StrEnum):
    """Filesystem action class a tool path argument performs."""

    READ = "read"
    WRITE = "write"
    CWD = "cwd"
    INDEX = "index"


class ToolPermission(StrEnum):
    """Permission label consumed by harness policy."""

    READ_WORKSPACE = "read_workspace"
    WRITE_WORKSPACE = "write_workspace"
    RUN_SHELL = "run_shell"
    NETWORK = "network"
    GIT = "git"


class ToolOutput(BaseModel):
    """Structured output returned by tool handlers before runtime normalization."""

    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    images: list[ImageAttachment] = Field(default_factory=list)
    terminate: bool = False


class ToolResult(BaseModel):
    """Runtime-normalized result for a provider tool call."""

    tool_call_id: str
    tool_name: str
    status: Literal[
        "ok",
        "denied",
        "invalid_arguments",
        "unknown_tool",
        "timeout",
        "error",
    ]
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    images: list[ImageAttachment] = Field(default_factory=list)
    fatal: bool = False
    terminate: bool = False


class ToolExecutionError(Exception):
    """Raised by handlers when a tool action cannot be completed."""

    def __init__(
        self,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
        fatal: bool = False,
    ) -> None:
        super().__init__(message)
        self.metadata = metadata or {}
        self.fatal = fatal


class ToolTimeoutError(ToolExecutionError):
    """Raised when a tool exceeds its configured timeout."""

    def __init__(
        self,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
        fatal: bool = False,
        partial_output: str | None = None,
    ) -> None:
        super().__init__(message, metadata=metadata, fatal=fatal)
        self.partial_output = partial_output


ToolHandler = Callable[..., Awaitable[ToolOutput]]
ToolUpdateCallback = Callable[[str, dict[str, Any] | None], Awaitable[None]]


@dataclass(frozen=True)
class ToolContext:
    """Runtime context passed to context-aware tool handlers."""

    tool_call_id: str
    on_update: ToolUpdateCallback
    cancel_event: asyncio.Event
    timeout_seconds: float | None = None


class ToolDefinition(BaseModel):
    """A model-visible tool plus the handler used by the runtime executor."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    input_model: type[BaseModel]
    input_schema: dict[str, Any] | None = None
    handler: ToolHandler = Field(exclude=True)
    side_effect: ToolSideEffect
    permission: ToolPermission
    timeout_seconds: float | None = None
    max_output_bytes: int | None = None
    # Given validated arguments, return the filesystem paths this call will
    # access. The executor confines them to the workspace BEFORE the policy
    # gate, so a workspace-escaping call is rejected without asking the user.
    paths: Callable[[Any], list[str]] | None = Field(default=None, exclude=True)
    path_action: PathAction | None = None
    # Given validated arguments, return this call's timeout budget. Resolved
    # at execution time so one shared definition can price each call from its
    # target's configuration; a resolvable budget is authoritative and marks
    # a self-timed tool whose executor guard only acts as a backstop.
    timeout_resolver: Callable[[Any], float | None] | None = Field(
        default=None, exclude=True
    )

    @field_validator("name", "description")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            msg = "tool fields must not be blank"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _default_path_action(self) -> "ToolDefinition":
        if self.path_action is None:
            self.path_action = (
                PathAction.WRITE
                if self.side_effect is ToolSideEffect.WRITE
                else PathAction.READ
            )
        return self
