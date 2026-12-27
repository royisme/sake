"""MCP server config and the stdio client contract."""

from __future__ import annotations

import asyncio
import os
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sake import __version__
from sake.capability.integrations.credentials import (
    CredentialResolver,
    EnvAndMappingCredentialResolver,
    expand_credentials,
    expand_env_vars,
)
from sake.capability.integrations.jsonrpc_stdio import JsonRpcProcess
from sake.capability.integrations.mcp_protocol import (
    McpClientError,
    McpToolResult,
    McpToolSpec,
    list_all_tool_specs,
    registered_tool_name,
    sanitize_name_part,
    tool_result_from,
    tool_specs_from,
)

__all__ = [
    "JsonRpcProcess",
    "McpClient",
    "McpClientError",
    "McpServerConfig",
    "McpToolResult",
    "McpToolSpec",
    "Transport",
    "initialize_params",
    "registered_tool_name",
    "sanitize_name_part",
    "tool_result_from",
    "tool_specs_from",
]

Transport = Literal["stdio", "http"]
PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "sake", "version": __version__}


class McpServerConfig(BaseModel):
    """Pure-JSON config for one MCP server over stdio or streamable HTTP."""

    model_config = ConfigDict(frozen=True)

    name: str
    transport: Transport = "stdio"
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    header_credentials: dict[str, str] = Field(default_factory=dict)
    loading: Literal["eager", "on_demand"] = "on_demand"
    enabled: bool = True
    timeout_seconds: float = Field(default=30.0, gt=0, le=3600.0)
    startup_timeout_seconds: float | None = Field(default=None, gt=0, le=3600.0)

    @property
    def effective_startup_timeout_seconds(self) -> float:
        """Per-request budget for ``initialize``/``tools/list`` calls."""
        if self.startup_timeout_seconds is not None:
            return self.startup_timeout_seconds
        return self.timeout_seconds

    @model_validator(mode="after")
    def _transport_fields(self) -> McpServerConfig:
        if self.transport == "stdio" and not self.command:
            raise ValueError("command is required for stdio MCP servers")
        if self.transport == "http" and not (
            self.url and self.url.startswith(("http://", "https://"))
        ):
            raise ValueError(
                "url must be an http:// or https:// URL for http MCP servers"
            )
        return self


class McpClient(Protocol):
    """The transport-agnostic client contract the manager drives."""

    config: McpServerConfig

    @property
    def tools(self) -> tuple[McpToolSpec, ...]: ...

    @property
    def connected(self) -> bool: ...

    async def start(self) -> None: ...

    async def list_tools(self) -> tuple[McpToolSpec, ...]: ...

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> McpToolResult: ...

    async def close(self) -> None: ...


def _envelope(
    method: str, params: dict[str, Any] | None, request_id: int = 0
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "jsonrpc": "2.0",
        "method": method,
        "params": params or {},
    }
    if request_id:
        message["id"] = request_id
    return message


def initialize_params() -> dict[str, Any]:
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": CLIENT_INFO,
    }


class McpStdioClient:
    """One stdio MCP server; credentials resolve only at spawn time."""

    def __init__(
        self, config: McpServerConfig, *, resolver: CredentialResolver | None = None
    ) -> None:
        self.config = config
        self._resolver = resolver or EnvAndMappingCredentialResolver()
        self._rpc = JsonRpcProcess(
            timeout=config.effective_startup_timeout_seconds, name=config.name
        )
        self._tools: tuple[McpToolSpec, ...] = ()

    @property
    def tools(self) -> tuple[McpToolSpec, ...]:
        return self._tools

    @property
    def connected(self) -> bool:
        return self._rpc.running

    async def start(self) -> None:
        secrets: list[str] = []
        args = [self._expand(arg, secrets) for arg in self.config.args]
        env = {
            key: self._expand(value, secrets) for key, value in self.config.env.items()
        }
        await self._rpc.start(
            [self.config.command, *args],
            env=os.environ | env,
            cwd=self.config.cwd,
            secrets=secrets,
        )
        try:
            await self._rpc.request(
                "initialize",
                initialize_params(),
                timeout=self.config.effective_startup_timeout_seconds,
            )
            await self._rpc.notify("notifications/initialized")
            await self.list_tools()
        except BaseException:
            await self.close()
            raise

    async def list_tools(self) -> tuple[McpToolSpec, ...]:
        async def fetch_page(params: dict[str, Any] | None) -> Any:
            return await self._rpc.request(
                "tools/list",
                params,
                timeout=self.config.effective_startup_timeout_seconds,
            )

        self._tools = await list_all_tool_specs(
            fetch_page, server_name=self.config.name, scrub=self._rpc.scrub
        )
        return self._tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> McpToolResult:
        result = await self._rpc.request(
            "tools/call",
            {"name": name, "arguments": arguments},
            timeout=self.config.timeout_seconds,
            progress=True,
        )
        return await asyncio.to_thread(tool_result_from, result, self._rpc.scrub)

    async def close(self) -> None:
        await self._rpc.close()

    def _expand(self, template: str, secrets: list[str]) -> str:
        value, found = expand_credentials(template, self._resolver)
        secrets.extend(found)
        value, found = expand_env_vars(value)
        secrets.extend(found)
        return value
