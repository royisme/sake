"""MCP tool schemas, status records, and direct-mode ToolDefinition builders."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, create_model

from sake.agent.tools.types import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.integrations.mcp_client import (
    McpServerConfig,
    McpToolSpec,
    Transport,
)
from sake.capability.integrations.mcp_protocol import (
    MAX_TOOL_NAME_LENGTH,
    registered_tool_name,
)
from sake.capability.tools.utils import coerce_input


class McpActivateInput(BaseModel):
    """Input for the lazy ``mcp__<server>__activate`` tool (takes nothing)."""


class McpCallInput(BaseModel):
    """Input for the lazy ``mcp__<server>__call`` dispatcher."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class McpServerStatus:
    """One server's configuration and live state, as shown by ``/mcp``."""

    name: str
    transport: Transport
    loading: str
    enabled: bool
    connected: bool
    tool_count: int
    last_error: str | None = None


def _unique(name: str, used: set[str]) -> str:
    """Keep sanitized names distinct when two servers collide after cleaning."""
    candidate, index = name, 2
    while candidate in used:
        suffix = f"_{index}"
        candidate = f"{name[: MAX_TOOL_NAME_LENGTH - len(suffix)]}{suffix}"
        index += 1
    used.add(candidate)
    return candidate


def _input_model(spec: McpToolSpec) -> type[BaseModel]:
    properties = spec.parameters.get("properties")
    properties = properties if isinstance(properties, dict) else {}
    required = spec.parameters.get("required")
    required = set(required) if isinstance(required, list) else set()
    fields: dict[str, Any] = {}
    for field_name, prop in properties.items():
        description = prop.get("description") if isinstance(prop, dict) else None
        default = ... if field_name in required else None
        fields[field_name] = (Any, Field(default=default, description=description))
    model_name = f"Mcp_{spec.registered_name}_Input"
    config = ConfigDict(extra="allow")
    try:
        return create_model(model_name, __config__=config, **fields)
    except ValueError:
        return create_model(model_name, __config__=config)


def _definition(
    name: str,
    description: str,
    input_model: type[BaseModel],
    handler: Callable[[BaseModel], Awaitable[ToolOutput]],
    *,
    timeout_seconds: float,
    timeout_resolver: Callable[[Any], float | None],
    input_schema: dict[str, Any] | None = None,
) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=description,
        input_model=input_model,
        input_schema=input_schema,
        handler=handler,
        side_effect=ToolSideEffect.NETWORK,
        permission=ToolPermission.NETWORK,
        timeout_seconds=timeout_seconds,
        timeout_resolver=timeout_resolver,
    )


def make_server_tool(
    spec: McpToolSpec,
    config: McpServerConfig,
    tool_name: str,
    *,
    call_server: Callable[[str, str, dict[str, Any]], Awaitable[ToolOutput]],
) -> ToolDefinition:
    """Build a direct-mode ToolDefinition for one connected MCP tool."""

    async def handler(input_data: BaseModel) -> ToolOutput:
        arguments = input_data.model_dump(exclude_none=True)
        return await call_server(spec.server_name, spec.raw_name, arguments)

    description = (
        spec.description
        or f"MCP tool '{spec.raw_name}' from server '{spec.server_name}'."
    )

    def timeout_resolver(_arguments: Any) -> float | None:
        return config.timeout_seconds

    return _definition(
        tool_name,
        description,
        _input_model(spec),
        handler,
        timeout_seconds=config.timeout_seconds,
        timeout_resolver=timeout_resolver,
        input_schema=spec.parameters,
    )


def make_activate_tool(
    name: str,
    config: McpServerConfig,
    used: set[str],
    *,
    connect_tools: Callable[[str], Awaitable[Sequence[ToolDefinition]]],
) -> ToolDefinition:
    """Build the on-demand ``mcp__<server>__activate`` tool."""

    async def handler(input_data: BaseModel) -> ToolOutput:
        listing = [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            }
            for tool in await connect_tools(name)
        ]
        content = json.dumps(listing, indent=2)
        return ToolOutput(content=content, metadata={"server": name})

    description = (
        f"Connect to MCP server '{name}' on demand and list its callable tools."
    )

    def timeout_resolver(_arguments: Any) -> float | None:
        # Startup runs initialize and tools/list as separate requests, each
        # bounded by the startup budget, so the guard backstops both.
        return 2 * config.effective_startup_timeout_seconds

    return _definition(
        _unique(registered_tool_name(name, "activate"), used),
        description,
        McpActivateInput,
        handler,
        timeout_seconds=config.effective_startup_timeout_seconds,
        timeout_resolver=timeout_resolver,
    )


def make_call_tool(
    name: str,
    config: McpServerConfig,
    used: set[str],
    activate: str,
    *,
    call_server: Callable[[str, str, dict[str, Any]], Awaitable[ToolOutput]],
) -> ToolDefinition:
    """Build the on-demand ``mcp__<server>__call`` dispatcher tool."""

    async def handler(input_data: BaseModel) -> ToolOutput:
        data = coerce_input(input_data, McpCallInput)
        return await call_server(name, data.name, data.arguments)

    description = (
        f"Call tool 'name' on MCP server '{name}' with JSON 'arguments'; "
        f"connects on first use. '{activate}' lists the tools."
    )

    def timeout_resolver(_arguments: Any) -> float | None:
        # A cold call also pays the two startup requests before the call.
        return 2 * config.effective_startup_timeout_seconds + config.timeout_seconds

    return _definition(
        _unique(registered_tool_name(name, "call"), used),
        description,
        McpCallInput,
        handler,
        timeout_seconds=config.timeout_seconds,
        timeout_resolver=timeout_resolver,
    )
