"""MCP server fleet: eager/on-demand servers and their ``mcp__`` tools."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from sake.agent.tools.registry import ToolRegistry
from sake.agent.tools.types import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.integrations.credentials import (
    CredentialResolutionError,
    CredentialResolver,
    EnvAndMappingCredentialResolver,
)
from sake.capability.integrations.mcp_client import (
    McpClient,
    McpClientError,
    McpServerConfig,
    McpStdioClient,
    McpToolSpec,
    Transport,
    registered_tool_name,
    sanitize_name_part,
)
from sake.capability.integrations.mcp_fs import (
    McpFsProjection,
    make_fs_tools,
    mcp_prompt_section,
    project_mcp_directory,
)
from sake.capability.integrations.mcp_http import McpHttpClient
from sake.capability.tools.utils import coerce_input

logger = logging.getLogger(__name__)
MCP_TOOL_PREFIX = "mcp__"
McpExposeMode = Literal["direct", "fs"]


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


class McpManager:
    """Owns MCP server connections and the registry of tools they expose.

    ``on_demand`` servers connect at first use; until then they expose
    ``mcp__<server>__activate`` (connect + list tools) and ``mcp__<server>__call``.
    ``eager`` servers connect inside ``reconcile``/``start_eager``. After every
    registry change ``on_registry_changed`` receives the new registry, so a live
    session registry can be kept in step via :meth:`sync_into`.
    """

    def __init__(
        self,
        *,
        resolver: CredentialResolver | None = None,
        on_registry_changed: Callable[[ToolRegistry], None] | None = None,
        expose_mode: McpExposeMode = "direct",
        fs_root: Path | None = None,
    ) -> None:
        self._resolver = resolver or EnvAndMappingCredentialResolver()
        self._on_registry_changed = on_registry_changed
        self._expose_mode: McpExposeMode = expose_mode
        self._fs_root = fs_root
        self._fs_projection: McpFsProjection | None = None
        self._configs: dict[str, McpServerConfig] = {}
        self._clients: dict[str, McpClient] = {}
        self._registry = ToolRegistry()
        self.failures: dict[str, str] = {}

    @property
    def expose_mode(self) -> McpExposeMode:
        return self._expose_mode

    @property
    def fs_root(self) -> Path | None:
        return self._fs_root

    @property
    def fs_projection(self) -> McpFsProjection | None:
        return self._fs_projection

    def connected_specs(self) -> list[McpToolSpec]:
        specs: list[McpToolSpec] = []
        for name, config in self._configs.items():
            if not config.enabled:
                continue
            client = self._clients.get(name)
            if client is not None and client.connected:
                specs.extend(client.tools)
        return specs

    def prompt_section(self) -> str:
        """Compact progressive-disclosure prompt block when ``fs_root`` is set."""
        if self._fs_root is None or self._expose_mode != "fs":
            return ""
        entries = self._fs_projection.entries if self._fs_projection is not None else ()
        return mcp_prompt_section(self._fs_root, self.server_statuses(), entries)

    @property
    def registry(self) -> ToolRegistry:
        """Registry as of the last ``reconcile`` or lazy activation."""
        return self._registry

    @property
    def configs(self) -> list[McpServerConfig]:
        """The configs currently applied (disabled ones included)."""
        return list(self._configs.values())

    def running_servers(self) -> list[str]:
        return sorted(
            name for name, client in self._clients.items() if client.connected
        )

    def server_statuses(self) -> list[McpServerStatus]:
        return [
            McpServerStatus(
                name=name,
                transport=config.transport,
                loading=config.loading,
                enabled=config.enabled,
                connected=(client := self._clients.get(name)) is not None
                and client.connected,
                tool_count=len(client.tools) if client is not None else 0,
                last_error=self.failures.get(name),
            )
            for name, config in self._configs.items()
        ]

    def prepare_on_demand(self, configs: Sequence[McpServerConfig]) -> list[str]:
        """Adopt ``configs`` synchronously without connecting anything.

        Registers the lazy ``activate``/``call`` tools so a sync builder can
        expose MCP immediately; eager servers wait for :meth:`start_eager`.
        """
        self._apply(configs)
        self._rebuild_registry()
        return self._registry.names()

    async def reconcile(self, configs: Sequence[McpServerConfig]) -> list[str]:
        """Apply a new config set: stop removed/changed servers, start eager ones."""
        stale = self._apply(configs)
        for name in stale:
            await self._clients.pop(name).close()
        if not await self.start_eager() or stale:
            self._rebuild_registry()
        return self._registry.names()

    async def start_eager(self) -> bool:
        """Connect every eager server not yet connected or already failed."""
        pending = [
            config
            for name, config in self._configs.items()
            if config.enabled
            and config.loading == "eager"
            and name not in self._clients
            and name not in self.failures
        ]
        for config in pending:
            try:
                await self._connect(config)
            except (McpClientError, CredentialResolutionError) as exc:
                self.failures[config.name] = str(exc)
                logger.error("mcp server %s failed to start: %s", config.name, exc)
        if pending:
            self._rebuild_registry()
        return bool(pending)

    async def connect(self, name: str, *, restart: bool = False) -> None:
        """Connect (or restart) one server; a failure is recorded and re-raised."""
        config = self._configs[name]
        if not config.enabled:
            raise McpClientError(f"{name} is disabled in its config")
        if restart:
            await self.disconnect(name)
        self.failures.pop(name, None)
        try:
            await self._connect(config)
        except (McpClientError, CredentialResolutionError) as exc:
            self.failures[name] = str(exc)
            raise
        finally:
            self._rebuild_registry()

    async def disconnect(self, name: str) -> McpClient | None:
        """Close one running server and drop its tools (lazy tools return).

        Returns the closed client, or None when the server was not running.
        """
        client = self._clients.pop(name, None)
        if client is not None:
            await client.close()
            self._rebuild_registry()
        return client

    def sync_into(self, target: ToolRegistry) -> None:
        """Make ``target`` hold exactly this manager's ``mcp__*`` definitions."""
        current = {tool.name: tool for tool in self._registry.definitions()}
        present = set(target.names())
        for name in present:
            if name.startswith(MCP_TOOL_PREFIX) and name not in current:
                target.remove(name)
        for name, tool in current.items():
            if name in present and target.get(name) is tool:
                continue
            target.remove(name)
            target.register(tool)

    async def close_all(self) -> None:
        clients, self._clients = list(self._clients.values()), {}
        for client in clients:
            await client.close()
        self._configs = {}
        self.failures = {}
        self._registry = ToolRegistry()
        if self._fs_root is not None:
            self._fs_projection = project_mcp_directory(self._fs_root, (), ())
        self._notify_changed()

    def _apply(self, configs: Sequence[McpServerConfig]) -> list[str]:
        desired = {config.name: config for config in configs}
        if len(desired) != len(configs):
            raise ValueError("duplicate mcp server name")
        stale = [
            name
            for name in self._clients
            if desired.get(name) != self._configs.get(name)
        ]
        self._configs = desired
        self.failures = {}
        return stale

    async def _connect(self, config: McpServerConfig) -> McpClient:
        client: McpClient = (
            McpHttpClient(config, resolver=self._resolver)
            if config.transport == "http"
            else McpStdioClient(config, resolver=self._resolver)
        )
        try:
            await client.start()
        except BaseException:
            await client.close()
            raise
        self._clients[config.name] = client
        self.failures.pop(config.name, None)
        return client

    async def _client_for(self, name: str) -> McpClient:
        client = self._clients.get(name)
        if client is None or not client.connected:
            client = await self._connect(self._configs[name])
            self._rebuild_registry()
        return client

    async def _call(
        self, server: str, tool: str, arguments: dict[str, Any]
    ) -> ToolOutput:
        result = await (await self._client_for(server)).call_tool(tool, arguments)
        metadata = {"server": server, "tool": tool, "is_error": result.is_error}
        if result.is_error:
            raise ToolExecutionError(result.content, metadata=metadata)
        return ToolOutput(content=result.content, metadata=metadata)

    def _rebuild_registry(self) -> None:
        if self._fs_root is not None:
            self._fs_projection = project_mcp_directory(
                self._fs_root, self.server_statuses(), self.connected_specs()
            )
        registry = ToolRegistry()
        if self._expose_mode == "fs":
            if any(config.enabled for config in self._configs.values()):
                for tool in make_fs_tools(
                    prefix=MCP_TOOL_PREFIX,
                    is_enabled=lambda s: (
                        s in self._configs and self._configs[s].enabled
                    ),
                    connect_server=self._connect_tools,
                    call_server=self._call,
                    get_projection=lambda: self._fs_projection,
                ):
                    registry.register(tool)
            self._registry = registry
            self._notify_changed()
            return
        used: set[str] = set()
        for name, config in self._configs.items():
            if not config.enabled:
                continue
            client = self._clients.get(name)
            if client is not None and client.connected:
                for spec in client.tools:
                    tool_name = _unique(spec.registered_name, used)
                    registry.register(self._server_tool(spec, config, tool_name))
            elif config.loading == "on_demand":
                registry.register(self._activate_tool(name, config, used))
                registry.register(self._call_tool(name, config, used))
        self._registry = registry
        self._notify_changed()

    async def _connect_tools(self, server: str) -> Sequence[McpToolSpec]:
        return (await self._client_for(server)).tools

    def _notify_changed(self) -> None:
        if self._on_registry_changed is not None:
            self._on_registry_changed(self._registry)

    def _server_tool(
        self, spec: McpToolSpec, config: McpServerConfig, tool_name: str
    ) -> ToolDefinition:
        async def handler(input_data: BaseModel) -> ToolOutput:
            arguments = input_data.model_dump(exclude_none=True)
            return await self._call(spec.server_name, spec.raw_name, arguments)

        description = (
            spec.description
            or f"MCP tool '{spec.raw_name}' from server '{spec.server_name}'."
        )
        return self._definition(
            tool_name, description, _input_model(spec), handler, config
        )

    def _activate_tool(
        self, name: str, config: McpServerConfig, used: set[str]
    ) -> ToolDefinition:
        async def handler(input_data: BaseModel) -> ToolOutput:
            client = await self._client_for(name)
            listing = [
                {
                    "name": spec.registered_name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                }
                for spec in client.tools
            ]
            content = json.dumps(listing, indent=2)
            return ToolOutput(content=content, metadata={"server": name})

        prefix = f"mcp__{sanitize_name_part(name)}__<tool>"
        description = (
            f"Connect to MCP server '{name}' on demand and list its tools, "
            f"callable as '{prefix}'."
        )
        return self._definition(
            _unique(registered_tool_name(name, "activate"), used),
            description,
            McpActivateInput,
            handler,
            config,
        )

    def _call_tool(
        self, name: str, config: McpServerConfig, used: set[str]
    ) -> ToolDefinition:
        async def handler(input_data: BaseModel) -> ToolOutput:
            data = coerce_input(input_data, McpCallInput)
            return await self._call(name, data.name, data.arguments)

        activate = registered_tool_name(name, "activate")
        description = (
            f"Call tool 'name' on MCP server '{name}' with JSON 'arguments'; "
            f"connects on first use. '{activate}' lists the tools."
        )
        return self._definition(
            _unique(registered_tool_name(name, "call"), used),
            description,
            McpCallInput,
            handler,
            config,
        )

    def _definition(
        self,
        name: str,
        description: str,
        input_model: type[BaseModel],
        handler: Any,
        config: McpServerConfig,
    ) -> ToolDefinition:
        return ToolDefinition(
            name=name,
            description=description,
            input_model=input_model,
            handler=handler,
            side_effect=ToolSideEffect.NETWORK,
            permission=ToolPermission.NETWORK,
            timeout_seconds=config.timeout_seconds,
        )


def _unique(name: str, used: set[str]) -> str:
    """Keep sanitized names distinct when two servers collide after cleaning."""
    candidate, index = name, 2
    while candidate in used:
        candidate = f"{name}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _input_model(spec: McpToolSpec) -> type[BaseModel]:
    """Build a permissive input model from the server's JSON schema."""
    raw = spec.parameters if isinstance(spec.parameters, dict) else {}
    properties = raw.get("properties")
    properties = properties if isinstance(properties, dict) else {}
    required = raw.get("required")
    required = set(required) if isinstance(required, list) else set()
    fields: dict[str, Any] = {}
    for field_name, prop in properties.items():
        description = prop.get("description") if isinstance(prop, dict) else None
        default = ... if field_name in required else None
        fields[field_name] = (Any, Field(default=default, description=description))
    model_name = f"Mcp_{sanitize_name_part(spec.registered_name)}_Input"
    config = ConfigDict(extra="allow")
    try:
        return create_model(model_name, __config__=config, **fields)
    except ValueError:
        return create_model(model_name, __config__=config)
