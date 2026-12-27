"""MCP server fleet: eager/on-demand servers and their ``mcp__`` tools."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from sake.agent.tools.registry import ToolRegistry
from sake.agent.tools.types import ToolDefinition, ToolExecutionError, ToolOutput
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
)
from sake.capability.integrations.mcp_fs import (
    McpFsProjection,
    make_fs_tools,
    mcp_prompt_section,
    project_mcp_directory,
)
from sake.capability.integrations.mcp_http import McpHttpClient
from sake.capability.integrations.mcp_tools import (
    McpActivateInput as McpActivateInput,
)
from sake.capability.integrations.mcp_tools import (
    McpCallInput as McpCallInput,
)
from sake.capability.integrations.mcp_tools import (
    McpServerStatus as McpServerStatus,
)
from sake.capability.integrations.mcp_tools import (
    _input_model as _input_model,
)
from sake.capability.integrations.mcp_tools import (
    _unique as _unique,
)
from sake.capability.integrations.mcp_tools import (
    make_activate_tool,
    make_call_tool,
    make_server_tool,
)

logger = logging.getLogger(__name__)
MCP_TOOL_PREFIX = "mcp__"
McpExposeMode = Literal["direct", "fs"]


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
        allowed_tools: frozenset[str] | None = None,
    ) -> None:
        self._resolver = resolver or EnvAndMappingCredentialResolver()
        self._on_registry_changed = on_registry_changed
        self._expose_mode: McpExposeMode = expose_mode
        self._fs_root = fs_root
        self._allowed_tools = allowed_tools
        self._fs_projection: McpFsProjection | None = None
        self._configs: dict[str, McpServerConfig] = {}
        self._direct_tool_servers: dict[str, str] = {}
        self._lazy_tool_names: dict[str, tuple[str, str]] = {}
        self._clients: dict[str, McpClient] = {}
        self._connect_inflight: dict[str, asyncio.Task[McpClient]] = {}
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
        if self._allowed_tools is not None and not self._registry.names():
            return ""
        entries = self._fs_projection.entries if self._fs_projection is not None else ()
        return mcp_prompt_section(self._fs_root, self.server_statuses(), entries)

    @property
    def registry(self) -> ToolRegistry:
        """Registry as of the last ``reconcile`` or lazy activation."""
        return self._registry

    def direct_tool_names(self, server: str) -> list[str]:
        """Return the registered direct-mode names owned by a server."""
        return [
            name
            for name in self._registry.names()
            if self._direct_tool_servers.get(name) == server
        ]

    def lazy_tool_names(self) -> dict[str, tuple[str, str]]:
        """Snapshot each lazy server's assigned (activate, call) names."""
        return self._lazy_tool_names.copy()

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
        await self._cancel_inflight(stale)
        for name in stale:
            if (client := self._clients.pop(name, None)) is not None:
                await client.close()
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
            if self._configs.get(config.name) != config:
                continue
            try:
                await self._connect(config)
            except (McpClientError, CredentialResolutionError) as exc:
                if self._configs.get(config.name) == config:
                    self.failures[config.name] = str(exc)
                logger.error("mcp server %s failed to start: %s", config.name, exc)
        if pending:
            self._rebuild_registry()
        return bool(pending)

    async def connect(self, name: str, *, restart: bool = False) -> None:
        """Connect (or restart) one server; a failure is recorded and re-raised."""
        config = self._configs[name]
        if not config.enabled:
            raise McpClientError(f"MCP server '{name}' is disabled")
        if restart:
            await self.disconnect(name)
        self.failures.pop(name, None)
        try:
            await self._connect(config)
        except (McpClientError, CredentialResolutionError) as exc:
            if self._configs.get(name) == config:
                self.failures[name] = str(exc)
            raise
        finally:
            self._rebuild_registry()

    async def disconnect(self, name: str) -> McpClient | None:
        """Close one running server and drop its tools (lazy tools return)."""
        client = self._clients.pop(name, None)
        if name in self._configs:
            self._rebuild_registry()
        await self._cancel_inflight([name])
        if client is not None:
            await client.close()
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
        self._configs = {}
        self._direct_tool_servers.clear()
        self._lazy_tool_names.clear()
        await self._cancel_inflight()
        clients, self._clients = list(self._clients.values()), {}
        for client in clients:
            await client.close()
        self.failures = {}
        self._registry = ToolRegistry()
        if self._fs_root is not None:
            self._fs_projection = project_mcp_directory(self._fs_root, (), ())
        self._notify_changed()

    async def _cancel_inflight(self, names: Sequence[str] | None = None) -> None:
        keys = list(self._connect_inflight) if names is None else list(names)
        tasks = [
            task
            for name in keys
            if (task := self._connect_inflight.pop(name, None)) is not None
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _apply(self, configs: Sequence[McpServerConfig]) -> list[str]:
        desired = {config.name: config for config in configs}
        if len(desired) != len(configs):
            raise ValueError("duplicate mcp server name")
        active = set(self._clients) | set(self._connect_inflight)
        stale = [
            name for name in active if desired.get(name) != self._configs.get(name)
        ]
        self._configs = desired
        self.failures = {}
        return stale

    async def _connect(self, config: McpServerConfig) -> McpClient:
        existing = self._clients.get(config.name)
        if existing is not None and existing.connected:
            return existing
        task = self._connect_inflight.get(config.name)
        if task is None or task.done():
            task = asyncio.create_task(self._attempt_connect(config))
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._connect_inflight[config.name] = task
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            if cur is not None and cur.cancelling() > 0:
                raise
            raise McpClientError(
                f"MCP server '{config.name}' connection interrupted"
            ) from None

    async def _attempt_connect(self, config: McpServerConfig) -> McpClient:
        try:
            existing = self._clients.get(config.name)
            if existing is not None and existing.connected:
                return existing
            if existing is not None:
                self._clients.pop(config.name, None)
                with suppress(Exception):
                    await existing.close()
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
            if self._configs.get(config.name) != config:
                await client.close()
                raise asyncio.CancelledError
            self._clients[config.name] = client
            self.failures.pop(config.name, None)
            self._rebuild_registry()
            return client
        finally:
            if self._connect_inflight.get(config.name) is asyncio.current_task():
                self._connect_inflight.pop(config.name, None)

    async def _client_for(self, name: str) -> McpClient:
        config = self._configs[name]
        if not config.enabled:
            raise McpClientError(f"MCP server '{name}' is disabled")
        client = self._clients.get(name)
        if client is None or not client.connected:
            client = await self._connect(config)
            self._rebuild_registry()
        return client

    async def _call(
        self, server: str, tool: str, arguments: dict[str, Any]
    ) -> ToolOutput:
        result = await (await self._client_for(server)).call_tool(tool, arguments)
        metadata = {"server": server, "tool": tool, "is_error": result.is_error}
        if result.is_error:
            raise ToolExecutionError(result.content, metadata=metadata)
        return ToolOutput(
            content=result.content, metadata=metadata, images=result.images
        )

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
                    get_config=lambda s: self._configs.get(s),
                ):
                    registry.register(tool)
            self._publish(registry)
            return
        used: set[str] = set()
        self._direct_tool_servers = {}
        self._lazy_tool_names = {}
        for name, config in self._configs.items():
            if not config.enabled:
                continue
            client = self._clients.get(name)
            if client is not None and client.connected:
                tools = [
                    make_server_tool(
                        spec,
                        config,
                        _unique(spec.registered_name, used),
                        call_server=self._call,
                    )
                    for spec in client.tools
                ]
            elif config.loading == "on_demand":
                activate = make_activate_tool(
                    name, config, used, connect_tools=self._activate_tools
                )
                call = make_call_tool(
                    name, config, used, activate.name, call_server=self._call
                )
                self._lazy_tool_names[name] = (activate.name, call.name)
                tools = [activate, call]
            else:
                continue
            for tool in tools:
                registry.register(tool)
                self._direct_tool_servers[tool.name] = name
        self._publish(registry)

    def _publish(self, registry: ToolRegistry) -> None:
        if self._allowed_tools is not None:
            registry = registry.allowed(self._allowed_tools)
        self._registry = registry
        self._notify_changed()

    async def _activate_tools(self, server: str) -> list[ToolDefinition]:
        await self._client_for(server)
        return [self._registry.get(name) for name in self.direct_tool_names(server)]

    async def _connect_tools(self, server: str) -> Sequence[McpToolSpec]:
        return (await self._client_for(server)).tools

    def _notify_changed(self) -> None:
        if self._on_registry_changed is not None:
            self._on_registry_changed(self._registry)
