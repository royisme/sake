"""Attach the MCP fleet to an ``AgentSession`` and keep its live registry in step."""

from __future__ import annotations

import os
from pathlib import Path

from sake.agent.harness import AgentSession
from sake.agent.tools import ToolRegistry
from sake.capability.integrations.mcp_config import (
    McpConfigSources,
    McpLoadResult,
    load_mcp_configs,
)
from sake.capability.integrations.mcp_manager import McpExposeMode, McpManager

__all__ = [
    "McpConfigSources",
    "attach_mcp",
    "ensure_mcp_ready",
    "mcp_prompt_block",
    "project_mcp_paths",
    "reload_mcp",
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
    )
    app.mcp_manager = manager
    app.mcp_diagnostics = result
    app.ensure_mcp_ready = lambda: ensure_mcp_ready(app)
    manager.prepare_on_demand(result.servers)
    return result


async def ensure_mcp_ready(app: AgentSession) -> None:
    """Connect eager servers that are not up yet; idempotent per turn."""
    if app.mcp_manager is not None:
        await app.mcp_manager.start_eager()


async def reload_mcp(app: AgentSession) -> McpLoadResult:
    """Re-read the config files and reconcile the fleet against them."""
    assert app.mcp_diagnostics is not None and app.mcp_manager is not None
    sources = app.mcp_diagnostics.sources
    result = load_mcp_configs(
        global_path=sources.global_path,
        project_paths=sources.project_paths,
        trusted=sources.trusted,
    )
    app.mcp_diagnostics = result
    await app.mcp_manager.reconcile(result.servers)
    return result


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
    app.session.config.system_prompt = prompt


def _sync(app: AgentSession, manager: McpManager) -> None:
    manager.sync_into(app.session.tools)
    _refresh_prompt_section(app, manager)
