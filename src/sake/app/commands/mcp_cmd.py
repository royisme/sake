"""``/mcp``: inspect and manage MCP servers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.agent.tools import ToolRegistry
from sake.app.commands.types import CommandResult
from sake.app.mcp_wiring import reload_mcp, set_mcp_server_enabled
from sake.capability.integrations.credentials import CredentialResolutionError
from sake.capability.integrations.mcp_client import McpClientError
from sake.capability.integrations.mcp_config import McpLoadResult
from sake.capability.integrations.mcp_manager import MCP_TOOL_PREFIX, McpManager

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.app.commands.router import SlashCommandRouter

USAGE = (
    "Usage: /mcp [tools [server] | connect <name> | reconnect <name> "
    "| disconnect <name> | enable <server> | disable <server> | reload]"
)


async def handle_mcp(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    app = router.runtime
    manager = app.mcp_manager
    diagnostics = app.mcp_diagnostics
    if manager is None or diagnostics is None:
        return CommandResult("MCP is not configured for this session.")
    if not args:
        return CommandResult(_status(diagnostics, manager))
    action, *rest = args
    if action == "tools":
        return CommandResult(
            _tools(app.session.tools, manager, rest[0] if rest else None)
        )
    if action in ("connect", "reconnect"):
        if not rest:
            return CommandResult(USAGE)
        return await _connect(manager, rest[0], restart=action == "reconnect")
    if action in ("enable", "disable"):
        if len(rest) != 1:
            return CommandResult(USAGE)
        return await _set_enabled(app, manager, rest[0], enabled=action == "enable")
    if action == "disconnect":
        if not rest:
            return CommandResult(USAGE)
        if await manager.disconnect(rest[0]) is None:
            return CommandResult(f"'{rest[0]}' is not connected.")
        return CommandResult(f"Disconnected MCP server '{rest[0]}'.")
    if action == "reload":
        result = await reload_mcp(app)
        return CommandResult(_status(result, manager, prefix="Reloaded "))
    return CommandResult(USAGE)


async def _connect(manager: McpManager, name: str, *, restart: bool) -> CommandResult:
    try:
        await manager.connect(name, restart=restart)
    except KeyError:
        return CommandResult(f"Unknown MCP server '{name}'.")
    except (McpClientError, CredentialResolutionError) as exc:
        return CommandResult(f"Failed to connect '{name}': {exc}")
    verb = "Reconnected" if restart else "Connected"
    if manager.expose_mode == "fs":
        projection = manager.fs_projection
        files = [
            entry.file_name
            for entry in (projection.entries if projection is not None else ())
            if entry.server == name
        ]
        if files:
            return CommandResult(
                f"{verb} '{name}' ({len(files)} tools projected): {', '.join(files)}"
            )
        specs = [
            spec.raw_name
            for spec in manager.connected_specs()
            if spec.server_name == name
        ]
        return CommandResult(
            f"{verb} '{name}' ({len(specs)} tools): {', '.join(specs)}"
        )
    tools = manager.direct_tool_names(name)
    return CommandResult(f"{verb} '{name}' ({len(tools)} tools): {', '.join(tools)}")


async def _set_enabled(
    app: AgentSession, manager: McpManager, name: str, *, enabled: bool
) -> CommandResult:
    try:
        path = await set_mcp_server_enabled(app, name, enabled=enabled)
    except KeyError:
        return CommandResult(f"Unknown MCP server '{name}'.")
    except OSError as exc:
        return CommandResult(str(exc))
    state = "Enabled" if enabled else "Disabled"
    message = f"{state} MCP server '{name}' in {path}."
    if enabled and (error := manager.failures.get(name)):
        message += f" Connection failed: {error}"
    return CommandResult(message)


def _status(result: McpLoadResult, manager: McpManager, *, prefix: str = "") -> str:
    lines: list[str] = []
    for status in manager.server_statuses():
        if status.connected:
            state = "connected"
        elif status.enabled:
            state = "disconnected"
        else:
            state = "disabled"
        line = (
            f"{prefix}{status.name}  {status.transport}  {status.loading}  "
            f"{state}  {status.tool_count} tool(s)"
        )
        if status.last_error:
            line += f"\n    error: {status.last_error}"
        lines.append(line)
    if manager.fs_root is not None and manager.expose_mode == "fs" and manager.configs:
        lines.append(f"{prefix}directory: {manager.fs_root}")
    lines += [
        f"{prefix}skipped (untrusted): {path}" for path in result.skipped_untrusted
    ]
    lines += [f"{prefix}config error: {error}" for error in result.errors]
    if not lines:
        return "No MCP servers configured."
    return "\n".join(lines)


def _tools(registry: ToolRegistry, manager: McpManager, server: str | None) -> str:
    if manager.expose_mode == "fs":
        projection = manager.fs_projection
        entries = [
            entry
            for entry in (projection.entries if projection is not None else ())
            if server is None or entry.server == server
        ]
        if entries:
            return "\n".join(
                (
                    f"tools/{entry.file_name}  ({entry.server})  {entry.description}"
                ).rstrip()
                for entry in entries
            )
        registered = [
            f"{tool.name}  {tool.description}".rstrip()
            for tool in registry.definitions()
            if tool.name.startswith(MCP_TOOL_PREFIX)
        ]
        if registered:
            return "\n".join(registered)
        return "No MCP tools available."
    names = set(
        manager.registry.names()
        if server is None
        else manager.direct_tool_names(server)
    )
    lines = [
        f"{tool.name}  {tool.description}".rstrip()
        for tool in registry.definitions()
        if tool.name in names
    ]
    if lines:
        return "\n".join(lines)
    if server is not None:
        return f"No MCP tools available for '{server}'."
    return "No MCP tools available."
