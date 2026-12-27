"""Attach the MCP fleet to an ``AgentSession`` and keep its live registry in step."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from sake.agent.harness import AgentSession
from sake.agent.tools import ToolRegistry
from sake.capability.codemode.catalog import McpDirectory
from sake.capability.integrations.mcp_config import (
    McpConfigSources,
    McpLoadResult,
    load_mcp_configs,
    save_mcp_server_enabled,
)
from sake.capability.integrations.mcp_manager import McpExposeMode, McpManager

__all__ = [
    "McpConfigSources",
    "attach_mcp",
    "ensure_mcp_ready",
    "mcp_directory_getter",
    "mcp_prompt_block",
    "project_mcp_paths",
    "reload_mcp",
    "set_mcp_server_enabled",
    "sync_mcp_tools",
]

_MCP_SECTION_HEADER = "MCP tools directory (flattened files):"


def project_mcp_paths(config_root: Path) -> list[Path]:
    return [config_root / ".mcp.json", config_root / ".sake" / "mcp.json"]


def _resolve_expose_mode(explicit: McpExposeMode | None) -> McpExposeMode:
    if explicit is not None:
        return explicit
    raw = os.environ.get("SAKE_MCP_MODE", "").strip().lower()
    return "direct" if raw == "direct" else "fs"


def attach_mcp(
    app: AgentSession,
    sources: McpConfigSources,
    *,
    fs_root: Path | None = None,
    expose_mode: McpExposeMode | None = None,
    allowed_tools: frozenset[str] | None = None,
) -> McpLoadResult:
    """Load config and expose flattened or direct lazy MCP tools synchronously.

    Synchronous by design: eager servers connect later, inside a running event
    loop, via ``await app.ensure_mcp_ready()`` (run before each turn).
    """
    result = load_mcp_configs(
        global_path=sources.global_path,
        project_paths=sources.project_paths,
        trusted=sources.trusted,
    )
    mode = _resolve_expose_mode(expose_mode)
    manager = McpManager(
        on_registry_changed=lambda _registry: _sync(app, manager),
        expose_mode=mode,
        fs_root=fs_root,
        allowed_tools=allowed_tools,
    )
    app.mcp_manager = manager
    app.mcp_diagnostics = result
    app.ensure_mcp_ready = lambda: ensure_mcp_ready(app)
    manager.prepare_on_demand(result.servers)
    _bind_catalog(app, manager)
    return result


def mcp_directory_getter(manager: McpManager) -> Callable[[], McpDirectory]:
    """Read-only directory snapshot getter; never connects a server."""

    def _get() -> McpDirectory:
        try:
            specs = tuple(manager.connected_specs())
        except Exception:
            specs = ()
        try:
            statuses = manager.server_statuses()
        except Exception:
            statuses = []
        servers = tuple(s.name for s in statuses if s.enabled)
        if not servers:
            servers = tuple(dict.fromkeys(spec.server_name for spec in specs))
        return McpDirectory(
            specs=specs,
            servers=servers,
            mode=str(getattr(manager, "expose_mode", "fs") or "fs"),
            connected_servers=tuple(s.name for s in statuses if s.connected),
            lazy_tool_names=manager.lazy_tool_names(),
        )

    return _get


def _bind_catalog(app: AgentSession, manager: McpManager) -> None:
    controller = getattr(app, "codemode", None)
    setter = getattr(controller, "set_mcp_directory_getter", None)
    if callable(setter):
        setter(mcp_directory_getter(manager))


async def ensure_mcp_ready(app: AgentSession) -> None:
    """Connect eager servers that are not up yet; idempotent per turn."""
    if app.mcp_manager is not None:
        await app.mcp_manager.start_eager()


def _effective_trusted(app: AgentSession, sources: McpConfigSources) -> bool | None:
    fn = getattr(app, "_trust_decision_fn", None)
    if callable(fn):
        value = fn()
        if isinstance(value, bool):
            return value
    if sources.trusted is not None:
        return sources.trusted
    trusted = getattr(app, "trusted", None)
    return trusted if isinstance(trusted, bool) else None


async def reload_mcp(app: AgentSession) -> McpLoadResult:
    """Re-read the config files and reconcile the fleet against them."""
    assert app.mcp_diagnostics is not None and app.mcp_manager is not None
    sources = replace(
        app.mcp_diagnostics.sources,
        trusted=_effective_trusted(app, app.mcp_diagnostics.sources),
    )
    result = load_mcp_configs(
        global_path=sources.global_path,
        project_paths=sources.project_paths,
        trusted=sources.trusted,
    )
    app.mcp_diagnostics = result
    await app.mcp_manager.reconcile(result.servers)
    return result


async def set_mcp_server_enabled(
    app: AgentSession, name: str, *, enabled: bool
) -> Path:
    """Save the toggle in the winning config file, then reload the fleet."""
    result = app.mcp_diagnostics
    assert result is not None
    path = result.server_paths[name]
    sources = result.sources
    if path != sources.global_path and _effective_trusted(app, sources) is not True:
        raise PermissionError(f"Project MCP config is untrusted: {path}")
    if not save_mcp_server_enabled(path, name, enabled=enabled):
        raise OSError(
            f"Could not update {path}. Check that the file is writable "
            f"and still defines MCP server '{name}'."
        )
    await reload_mcp(app)
    return path


def sync_mcp_tools(app: AgentSession, registry: ToolRegistry) -> None:
    """Re-add the fleet's tools to a rebuilt session registry (``/reload``)."""
    if app.mcp_manager is not None:
        app.mcp_manager.sync_into(registry)


def mcp_prompt_block(app: AgentSession) -> str:
    """Return the compact MCP directory prompt section for ``app``, or ``''``."""
    manager = getattr(app, "mcp_manager", None)
    if manager is None or not hasattr(manager, "prompt_section"):
        return ""
    return str(manager.prompt_section())


def _refresh_prompt_section(app: AgentSession, manager: McpManager) -> None:
    section = manager.prompt_section()
    prompt = app.session.config.system_prompt
    marker = f"\n\n{_MCP_SECTION_HEADER}"
    if marker in prompt:
        prompt = prompt.split(marker, 1)[0]
    elif prompt.startswith(_MCP_SECTION_HEADER):
        prompt = ""
    if section:
        prompt = f"{prompt}\n\n{section}" if prompt else section
    if prompt != app.session.config.system_prompt:
        app.session.config.system_prompt = prompt


def _sync(app: AgentSession, manager: McpManager) -> None:
    manager.sync_into(app.session.tools)
    _refresh_prompt_section(app, manager)
