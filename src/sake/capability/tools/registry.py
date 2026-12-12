"""Registry assembly for the core coding tool surface."""

from pathlib import Path

from pydantic import BaseModel

from sake.agent.tools.operations import Operations
from sake.agent.tools.registry import ToolRegistry
from sake.agent.tools.types import (
    ToolContext,
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.tools.local import LocalOperations
from sake.capability.tools.schemas import (
    DEFAULT_BASH_TIMEOUT_SECONDS,
    DEFAULT_MAX_OUTPUT_BYTES,
    BashInput,
    EditInput,
    ReadInput,
    WriteInput,
)


def create_core_registry(
    workspace: Path | str | None = None,
    *,
    operations: Operations | None = None,
) -> ToolRegistry:
    """Create a registry containing the four V1 core tools, rooted at workspace."""
    return create_coding_tools(workspace, operations=operations)


def create_coding_tools(
    workspace: Path | str | None = None,
    *,
    operations: Operations | None = None,
) -> ToolRegistry:
    """Create the coding preset: read, write, edit, and bash."""
    return _registry_from_definitions(
        core_tool_definitions(workspace, operations=operations),
        {"read", "write", "edit", "bash"},
    )


def core_tool_definitions(
    workspace: Path | str | None = None,
    *,
    operations: Operations | None = None,
) -> list[ToolDefinition]:
    """Return the four V1 core tool definitions, rooted at ``workspace``."""
    ops = operations or LocalOperations(workspace)

    async def read_handler(input_data: BaseModel) -> ToolOutput:
        return await ops.read(input_data)

    async def write_handler(input_data: BaseModel) -> ToolOutput:
        return await ops.write(input_data)

    async def edit_handler(input_data: BaseModel) -> ToolOutput:
        return await ops.edit(input_data)

    async def bash_handler(
        input_data: BaseModel,
        context: ToolContext | None = None,
    ) -> ToolOutput:
        return await ops.bash(input_data, context)

    return [
        ToolDefinition(
            name="read",
            description="Read file contents, directory summaries, and image metadata.",
            input_model=ReadInput,
            handler=read_handler,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
            max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
            paths=lambda a: [a.path],
        ),
        ToolDefinition(
            name="write",
            description="Create a new file without overwriting an existing path.",
            input_model=WriteInput,
            handler=write_handler,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
            paths=lambda a: [a.path],
        ),
        ToolDefinition(
            name="edit",
            description=(
                "Edit an existing file by exact replacement, insertion, or patch."
            ),
            input_model=EditInput,
            handler=edit_handler,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
            paths=lambda a: [a.path],
        ),
        ToolDefinition(
            name="bash",
            description=(
                "Run a non-interactive shell command with timeout and output caps."
            ),
            input_model=BashInput,
            handler=bash_handler,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.RUN_SHELL,
            timeout_seconds=DEFAULT_BASH_TIMEOUT_SECONDS,
            max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
            paths=lambda a: [a.cwd] if a.cwd else [],
        ),
    ]


def _registry_from_definitions(
    definitions: list[ToolDefinition],
    names: set[str],
) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in definitions:
        if tool.name not in names:
            continue
        registry.register(tool)
    return registry
