"""Pluggable integrations: credential scrubbing, MCP clients, read-only LSP."""

from sake.capability.integrations.credentials import (
    REDACTED,
    CredentialResolutionError,
    CredentialResolver,
    EnvAndMappingCredentialResolver,
    expand_credentials,
    expand_env_vars,
    scrub_resolved_secrets,
)
from sake.capability.integrations.lsp_stdio import (
    LspError,
    LspHoverResult,
    LspLocation,
    LspRouter,
    LspServerConfig,
    LspStdioClient,
    LspSymbol,
    create_lsp_tools,
)
from sake.capability.integrations.mcp_client import (
    McpClientError,
    McpServerConfig,
    McpStdioClient,
    McpToolResult,
    McpToolSpec,
    registered_tool_name,
)
from sake.capability.integrations.mcp_config import (
    McpLoadResult,
    load_mcp_configs,
    save_mcp_server_enabled,
)
from sake.capability.integrations.mcp_fs import (
    McpFsEntry,
    McpFsProjection,
    mcp_prompt_section,
    project_mcp_directory,
)
from sake.capability.integrations.mcp_http import McpHttpClient
from sake.capability.integrations.mcp_manager import McpExposeMode, McpManager
from sake.capability.integrations.ssh_ops import SshOperations, SshTargetConfig

__all__ = [
    "REDACTED",
    "CredentialResolutionError",
    "CredentialResolver",
    "EnvAndMappingCredentialResolver",
    "LspError",
    "LspHoverResult",
    "LspLocation",
    "LspRouter",
    "LspServerConfig",
    "LspStdioClient",
    "LspSymbol",
    "McpClientError",
    "McpExposeMode",
    "McpFsEntry",
    "McpFsProjection",
    "McpHttpClient",
    "McpLoadResult",
    "McpManager",
    "McpServerConfig",
    "McpStdioClient",
    "McpToolResult",
    "McpToolSpec",
    "SshOperations",
    "SshTargetConfig",
    "create_lsp_tools",
    "expand_credentials",
    "expand_env_vars",
    "load_mcp_configs",
    "mcp_prompt_section",
    "project_mcp_directory",
    "registered_tool_name",
    "save_mcp_server_enabled",
    "scrub_resolved_secrets",
]
