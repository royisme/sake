"""Registry assembly for the core coding tool surface."""

from pathlib import Path

from pydantic import BaseModel

from sake.agent.runtime.nested import is_nested_call
from sake.agent.tools.operations import Operations
from sake.agent.tools.registry import ToolRegistry
from sake.agent.tools.types import (
    PathAction,
    ToolContext,
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.tools.local import LocalOperations
from sake.capability.tools.read_query import strip_read_selector
from sake.capability.tools.schemas import (
    DEFAULT_BASH_TIMEOUT_SECONDS,
    DEFAULT_MAX_OUTPUT_BYTES,
    BashInput,
    EditInput,
    ReadInput,
    WriteInput,
)
from sake.capability.tools.utils import coerce_input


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

    async def read_handler(
        input_data: BaseModel,
        context: ToolContext | None = None,
    ) -> ToolOutput:
        data = coerce_input(input_data, ReadInput)
        if (
            data.mode == "text"
            and data.max_bytes > DEFAULT_MAX_OUTPUT_BYTES
            and (context is None or not is_nested_call(context.tool_call_id))
        ):
            data = data.model_copy(update={"max_bytes": DEFAULT_MAX_OUTPUT_BYTES})
        return await ops.read(data)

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
            description=(
                "Read file contents, directory summaries, images, JSON jq queries "
                "(`file.json?q=.items[0]&limit=20&offset=0`), SQLite read-only "
                "queries (`db.sqlite`, `db.sqlite:table`, `db.sqlite?q=SELECT ...`), "
                "and delegated image questions (`img.png?q=<question>`). "
                "Read a file before you edit it, and use this rather than "
                "cat/sed/head through a shell."
            ),
            input_model=ReadInput,
            handler=read_handler,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
            max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
            paths=lambda a: [
                strip_read_selector(a.path, root=getattr(ops, "root", None))
            ],
        ),
        ToolDefinition(
            name="write",
            description=(
                "Create a new file only; refuses to overwrite an existing path "
                "(use edit to modify existing files)."
            ),
            input_model=WriteInput,
            handler=write_handler,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
            paths=lambda a: [a.path],
        ),
        ToolDefinition(
            name="edit",
            description=(
                "Edit an existing file with one mutually exclusive operation per "
                "call: exact replacement (path + old + new), insertion (path + "
                "insert_before or insert_after + content), or unified diff "
                "(path + patch)."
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
                "Run a command in a fresh non-interactive shell (/bin/bash if "
                "available, falling back to /bin/sh) with timeout and output caps. "
                "Working directory and environment variables do not persist across "
                "calls; redirect stdout/stderr when starting background processes. "
                "Use it for discovery and inspection (ls, rg, find; prefer rg over "
                "grep), builds and tests."
            ),
            input_model=BashInput,
            handler=bash_handler,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.RUN_SHELL,
            timeout_seconds=DEFAULT_BASH_TIMEOUT_SECONDS,
            max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
            paths=lambda a: [a.cwd] if a.cwd else [],
            path_action=PathAction.CWD,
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
