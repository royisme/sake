"""Loading the standard ``mcpServers`` JSON config (Claude Code / Cursor / pi)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile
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
    server_paths: dict[str, Path] = field(default_factory=dict)


def parse_mcp_servers(data: Mapping[str, Any]) -> list[McpServerConfig]:
    """Parse one ``{"mcpServers": {...}}``; ``ValueError`` if any entry is bad."""
    servers, errors = _collect_servers(data)
    if errors:
        raise ValueError(errors[0])
    return servers


def _collect_servers(
    data: Mapping[str, Any],
) -> tuple[list[McpServerConfig], list[str]]:
    """Parse entries independently: bad ones are reported, good ones kept."""
    if not isinstance(data, Mapping):
        raise ValueError("config must be an object")
    raw_servers = data.get(SERVERS_KEY)
    if not isinstance(raw_servers, dict):
        raise ValueError(f"'{SERVERS_KEY}' must be an object")
    servers: list[McpServerConfig] = []
    errors: list[str] = []
    for name, entry in raw_servers.items():
        if not isinstance(entry, dict):
            errors.append(f"server '{name}' must be an object")
            continue
        try:
            servers.append(_server_config(name, entry))
        except ValueError as exc:
            errors.append(str(exc))
    return servers, errors


def _server_config(name: str, entry: Mapping[str, Any]) -> McpServerConfig:
    fields = dict(entry)
    kind = fields.pop("type", None)
    if kind == "sse":
        raise ValueError(
            f"server '{name}': legacy SSE transport is not supported; "
            "use the streamable HTTP URL"
        )
    if kind == "streamable-http":
        kind = "http"
    if "timeout" in fields:
        fields.setdefault("timeout_seconds", fields.pop("timeout"))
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
    server_paths: dict[str, Path] = {}
    _merge_file(errors, global_path, merged, server_paths)
    for path in project_paths:
        if not path.is_file():
            continue
        if trusted is not True:
            skipped.append(path)
            continue
        _merge_file(errors, path, merged, server_paths)
    return McpLoadResult(
        sources,
        servers=list(merged.values()),
        errors=errors,
        skipped_untrusted=skipped,
        server_paths=server_paths,
    )


def _merge_file(
    errors: list[str],
    path: Path,
    merged: dict[str, McpServerConfig],
    server_paths: dict[str, Path],
) -> None:
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        servers, entry_errors = _collect_servers(data)
    except (OSError, ValueError) as exc:
        errors.append(f"{path}: {exc}")
        return
    errors.extend(f"{path}: {error}" for error in entry_errors)
    for server in servers:
        merged[server.name] = server
        server_paths[server.name] = path


def save_mcp_server_enabled(path: Path, name: str, *, enabled: bool) -> bool:
    """Persist one server's toggle in an existing, writable config file."""
    temporary: Path | None = None
    try:
        target = path.resolve(strict=True)
        with target.open("r+", encoding="utf-8") as config:
            data = json.load(config)
            mode = S_IMODE(os.fstat(config.fileno()).st_mode)
        entry = data[SERVERS_KEY][name]
        if not isinstance(entry, dict):
            return False
        if enabled:
            entry.pop("enabled", None)
        else:
            entry["enabled"] = False
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2)
            handle.write("\n")
            os.fchmod(handle.fileno(), mode)
        os.replace(temporary, target)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
    return True
