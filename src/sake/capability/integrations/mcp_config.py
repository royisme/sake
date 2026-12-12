"""Loading the standard ``mcpServers`` JSON config (Claude Code / Cursor / pi)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from sake.capability.integrations.mcp_client import McpServerConfig

SERVERS_KEY = "mcpServers"
PROJECT_CONFIG_NAMES = (".mcp.json", ".sake/mcp.json")


@dataclass(frozen=True)
class McpConfigSources:
    """Where ``load_mcp_configs`` looks: one global file plus trusted project files."""

    global_path: Path
    project_paths: Sequence[Path]
    trusted: bool | None


@dataclass(frozen=True)
class McpLoadResult:
    """Merged servers plus per-file diagnostics; never raises on bad files."""

    sources: McpConfigSources
    servers: list[McpServerConfig] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped_untrusted: list[Path] = field(default_factory=list)


def parse_mcp_servers(data: Mapping[str, Any]) -> list[McpServerConfig]:
    """Parse one ``{"mcpServers": {...}}`` document; ``ValueError`` if malformed."""
    raw_servers = data.get(SERVERS_KEY)
    if not isinstance(raw_servers, dict):
        raise ValueError(f"'{SERVERS_KEY}' must be an object")
    servers = []
    for name, entry in raw_servers.items():
        if not isinstance(entry, dict):
            raise ValueError(f"server '{name}' must be an object")
        servers.append(_server_config(name, entry))
    return servers


def _server_config(name: str, entry: Mapping[str, Any]) -> McpServerConfig:
    fields = dict(entry)
    kind = fields.pop("type", None)
    if "transport" not in fields:
        fields["transport"] = kind or ("http" if "url" in fields else "stdio")
    elif kind is not None and kind != fields["transport"]:
        raise ValueError(f"server '{name}': type {kind!r} conflicts with transport")
    try:
        return McpServerConfig(name=name, **fields)
    except ValidationError as exc:
        raise ValueError(f"server '{name}': {_first_error(exc)}") from exc


def _first_error(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in exc.errors()
    )


def read_mcp_config(path: Path) -> list[McpServerConfig]:
    """Read and parse one config file."""
    return parse_mcp_servers(json.loads(path.read_text(encoding="utf-8")))


def load_mcp_configs(
    *,
    global_path: Path,
    project_paths: Sequence[Path],
    trusted: bool | None,
) -> McpLoadResult:
    """Merge global then (trusted-only) project configs; later files win by name.

    Project files are read only when ``trusted is True``: an untrusted repo must
    never get its commands executed, so its config is recorded and skipped.
    Malformed files become diagnostics instead of startup failures.
    """
    sources = McpConfigSources(global_path, tuple(project_paths), trusted)
    errors: list[str] = []
    skipped: list[Path] = []
    merged: dict[str, McpServerConfig] = {}
    _merge_file(errors, global_path, merged)
    for path in project_paths:
        if not path.is_file():
            continue
        if trusted is not True:
            skipped.append(path)
            continue
        _merge_file(errors, path, merged)
    return McpLoadResult(
        sources,
        servers=list(merged.values()),
        errors=errors,
        skipped_untrusted=skipped,
    )


def _merge_file(
    errors: list[str], path: Path, merged: dict[str, McpServerConfig]
) -> None:
    if not path.is_file():
        return
    try:
        servers = read_mcp_config(path)
    except (OSError, ValueError) as exc:
        errors.append(f"{path}: {exc}")
        return
    for server in servers:
        merged[server.name] = server


def save_mcp_server_enabled(path: Path, name: str, *, enabled: bool) -> bool:
    """Persist ``enabled`` for one server; False when absent or unwritable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = data[SERVERS_KEY][name]
        if not isinstance(entry, dict):
            return False
        entry["enabled"] = enabled
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True
