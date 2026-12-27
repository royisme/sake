"""Flat filesystem projection for MCP servers (OpenAI ``mcpfs`` style).

Projects connected MCP tool specs into ``<root>/tools/<tool>.json`` and writes
a compact ``<root>/INDEX.md`` so the model explores tool schemas on demand with
ordinary file tools instead of loading every JSON schema into the prompt.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from sake.agent.tools.types import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.integrations.mcp_client import McpServerConfig, McpToolSpec
from sake.capability.integrations.mcp_protocol import sanitize_name_part
from sake.capability.tools.utils import coerce_input

INDEX_FILENAME = "INDEX.md"
TOOLS_DIRNAME = "tools"
_DESC_MAX_CHARS = 120


class _ServerStatusLike(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def transport(self) -> str: ...

    @property
    def loading(self) -> str: ...

    @property
    def enabled(self) -> bool: ...

    @property
    def connected(self) -> bool: ...

    @property
    def tool_count(self) -> int: ...

    @property
    def last_error(self) -> str | None: ...


class McpFsActivateInput(BaseModel):
    """Input for the flat ``mcp__activate`` tool."""

    server: str = Field(description="Configured MCP server name to connect.")


class McpFsCallInput(BaseModel):
    """Input for the flat ``mcp__call`` dispatcher."""

    server: str = Field(description="Configured MCP server name.")
    tool: str = Field(description="Tool name or projected filename from tools/.")
    arguments: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class McpFsEntry:
    """One projected tool file inside ``<root>/tools/``."""

    file_name: str
    server: str
    raw_name: str
    description: str
    path: Path


@dataclass(frozen=True)
class McpFsProjection:
    """Snapshot of the flattened MCP directory on disk."""

    root: Path
    index_path: Path
    tools_dir: Path
    entries: tuple[McpFsEntry, ...] = ()

    def resolve_tool(self, server: str, tool: str) -> str:
        """Accept raw tool name, projected filename, or ``tools/<file>``.

        An explicit ``tools/`` prefix matches the projected ``file_name`` first;
        otherwise an exact ``raw_name`` wins before filename aliases, and an
        alias shared by several tools raises ``ValueError``.
        """
        candidate = tool.strip()
        has_tools_prefix = candidate.startswith(f"{TOOLS_DIRNAME}/")
        if has_tools_prefix:
            candidate = candidate[len(TOOLS_DIRNAME) + 1 :]
            by_filename = {
                entry.raw_name
                for entry in self.entries
                if entry.server == server and entry.file_name == candidate
            }
            if len(by_filename) == 1:
                return next(iter(by_filename))
            if len(by_filename) > 1:
                joined = ", ".join(sorted(by_filename))
                raise ValueError(
                    f"ambiguous MCP tool filename {tool!r} "
                    f"for server {server!r}: {joined}"
                )
        # An exact raw name wins before any suffix stripping: a tool literally
        # named ``lookup.json`` must not collapse onto ``lookup``.
        if any(
            entry.server == server and entry.raw_name == candidate
            for entry in self.entries
        ):
            return candidate
        if candidate.endswith(".json"):
            candidate = candidate[:-5]
            # Stripped name that is itself a raw tool still beats a filename
            # alias belonging to another tool.
            if any(
                entry.server == server and entry.raw_name == candidate
                for entry in self.entries
            ):
                return candidate
        aliased = {
            entry.raw_name
            for entry in self.entries
            if entry.server == server
            and candidate
            in (
                entry.file_name[:-5]
                if entry.file_name.endswith(".json")
                else entry.file_name,
                entry.file_name,
            )
        }
        if len(aliased) == 1:
            return next(iter(aliased))
        if len(aliased) > 1:
            joined = ", ".join(sorted(aliased))
            raise ValueError(
                f"ambiguous MCP tool filename {tool!r} for server {server!r}: {joined}"
            )
        return tool


def flat_tool_filenames(specs: Sequence[McpToolSpec]) -> dict[tuple[str, str], str]:
    """Assign flat ``<tool>.json`` names; prefix ``<server>__`` only on collision."""
    sanitized = {
        (spec.server_name, spec.raw_name): sanitize_name_part(spec.raw_name)
        for spec in specs
    }
    counts = Counter(sanitized.values())
    used: set[str] = set()
    assigned: dict[tuple[str, str], str] = {}
    for spec in specs:
        key = (spec.server_name, spec.raw_name)
        base = sanitized[key]
        if counts[base] > 1:
            base = f"{sanitize_name_part(spec.server_name)}__{base}"
        candidate, suffix = base, 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        assigned[key] = f"{candidate}.json"
    return assigned


def project_mcp_directory(
    root: Path,
    statuses: Sequence[_ServerStatusLike],
    specs: Sequence[McpToolSpec],
) -> McpFsProjection:
    """Materialize ``INDEX.md`` and ``tools/*.json`` under ``root``."""
    tools_dir = root / TOOLS_DIRNAME
    index_path = root / INDEX_FILENAME
    enabled_statuses = [status for status in statuses if status.enabled]
    if not enabled_statuses and not specs:
        _clear_projection(tools_dir, index_path)
        return McpFsProjection(root=root, index_path=index_path, tools_dir=tools_dir)

    tools_dir.mkdir(parents=True, exist_ok=True)
    filenames = flat_tool_filenames(specs)
    expected: set[str] = set()
    entries: list[McpFsEntry] = []
    for spec in specs:
        file_name = filenames[(spec.server_name, spec.raw_name)]
        expected.add(file_name)
        path = tools_dir / file_name
        payload = {
            "server": spec.server_name,
            "tool": spec.raw_name,
            "description": spec.description,
            "parameters": spec.parameters,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        entries.append(
            McpFsEntry(
                file_name=file_name,
                server=spec.server_name,
                raw_name=spec.raw_name,
                description=spec.description,
                path=path,
            )
        )

    for existing in tools_dir.glob("*.json"):
        if existing.name not in expected:
            existing.unlink(missing_ok=True)

    index_path.write_text(_render_index(statuses, entries), encoding="utf-8")
    return McpFsProjection(
        root=root,
        index_path=index_path,
        tools_dir=tools_dir,
        entries=tuple(entries),
    )


def make_fs_tools(
    *,
    prefix: str,
    is_enabled: Callable[[str], bool],
    connect_server: Callable[[str], Awaitable[Sequence[McpToolSpec]]],
    call_server: Callable[[str, str, dict[str, Any]], Awaitable[ToolOutput]],
    get_projection: Callable[[], McpFsProjection | None],
    get_config: Callable[[str], McpServerConfig | None] | None = None,
) -> list[ToolDefinition]:
    """Build the two constant-size MCP tools (``mcp__activate`` and ``mcp__call``)."""

    async def activate_handler(input_data: BaseModel) -> ToolOutput:
        data = coerce_input(input_data, McpFsActivateInput)
        if not is_enabled(data.server):
            raise ToolExecutionError(f"Unknown or disabled MCP server: {data.server}")
        specs = await connect_server(data.server)
        projection = get_projection()
        entries = (
            [entry for entry in projection.entries if entry.server == data.server]
            if projection is not None
            else []
        )
        lines = [f"Connected '{data.server}' ({len(specs)} tools)."]
        if entries:
            lines.extend(
                (
                    f"- {entry.path} ({entry.raw_name}): "
                    f"{_compact_desc(entry.description)}"
                ).rstrip()
                for entry in entries
            )
        else:
            lines.extend(
                f"- {spec.raw_name}: {_compact_desc(spec.description)}".rstrip()
                for spec in specs
            )
        return ToolOutput(content="\n".join(lines), metadata={"server": data.server})

    async def call_handler(input_data: BaseModel) -> ToolOutput:
        data = coerce_input(input_data, McpFsCallInput)
        if not is_enabled(data.server):
            raise ToolExecutionError(f"Unknown or disabled MCP server: {data.server}")
        await connect_server(data.server)
        projection = get_projection()
        raw_tool = (
            projection.resolve_tool(data.server, data.tool)
            if projection is not None
            else data.tool
        )
        return await call_server(data.server, raw_tool, data.arguments)

    def resolve_target(server: str, tool: object) -> str:
        projection = get_projection()
        if projection is None or not isinstance(tool, str):
            return tool if isinstance(tool, str) else ""
        return projection.resolve_tool(server, tool)

    # Dispatcher/policy read this to bind approvals and receipts to the
    # resolved raw tool instead of the caller's (possibly aliased) string.
    call_handler.mcp_resolve_target = resolve_target  # type: ignore[attr-defined]

    def _server_config(arguments: Any) -> McpServerConfig | None:
        if isinstance(arguments, dict):
            server = arguments.get("server")
        else:
            server = getattr(arguments, "server", None)
        if get_config is None or not isinstance(server, str):
            return None
        return get_config(server)

    def activate_timeout(arguments: Any) -> float | None:
        # Startup runs initialize and tools/list as separate requests, each
        # bounded by the startup budget, so the guard backstops both.
        config = _server_config(arguments)
        if config is None:
            return None
        return 2 * config.effective_startup_timeout_seconds

    def call_timeout(arguments: Any) -> float | None:
        # A cold call also pays the two startup requests before the call.
        config = _server_config(arguments)
        if config is None:
            return None
        return 2 * config.effective_startup_timeout_seconds + config.timeout_seconds

    return [
        ToolDefinition(
            name=f"{prefix}activate",
            description=(
                "Connect an MCP server on demand and project its tool schemas into "
                "the flat MCP tools directory."
            ),
            input_model=McpFsActivateInput,
            handler=activate_handler,
            side_effect=ToolSideEffect.NETWORK,
            permission=ToolPermission.NETWORK,
            timeout_resolver=activate_timeout,
        ),
        ToolDefinition(
            name=f"{prefix}call",
            description=(
                "Call one MCP tool by server and tool name (or projected filename) "
                "with JSON arguments; connects on demand if needed."
            ),
            input_model=McpFsCallInput,
            handler=call_handler,
            side_effect=ToolSideEffect.NETWORK,
            permission=ToolPermission.NETWORK,
            timeout_resolver=call_timeout,
        ),
    ]


def mcp_prompt_section(
    root: Path,
    statuses: Sequence[_ServerStatusLike],
    entries: Sequence[McpFsEntry],
) -> str:
    """Compact prompt pointer for progressive-disclosure MCP discovery."""
    active = [status for status in statuses if status.enabled]
    if not active:
        return ""
    summary = ", ".join(sorted(s.name for s in active))
    return "\n".join(
        [
            f"MCP tools directory (flattened files): {root}",
            f"- Servers: {summary}",
            (
                f"- Read `{root / INDEX_FILENAME}` or "
                f"`{root / TOOLS_DIRNAME}/<tool>.json` for tool schemas."
            ),
            (
                "- Call `mcp__activate(server='...')` to connect a server; call "
                "`mcp__call(server='...', tool='...', arguments={...})` to invoke "
                "any tool, or discover tools via Code Mode "
                "`search_tools`/`describe_tool`."
            ),
        ]
    )


def _clear_projection(tools_dir: Path, index_path: Path) -> None:
    if tools_dir.is_dir():
        for existing in tools_dir.glob("*.json"):
            existing.unlink(missing_ok=True)
    index_path.unlink(missing_ok=True)


def _compact_desc(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) <= _DESC_MAX_CHARS:
        return flat
    return flat[: _DESC_MAX_CHARS - 1].rstrip() + "…"


def _render_index(
    statuses: Sequence[_ServerStatusLike], entries: Sequence[McpFsEntry]
) -> str:
    lines = [
        "# MCP Tools Directory",
        "",
        "Read `tools/<file>.json` for full JSON parameter schemas.",
        "Use `mcp__activate(server)` to connect an on-demand server, and "
        "`mcp__call(server, tool, arguments)` to invoke a tool.",
        "",
        "## Servers",
    ]
    for status in statuses:
        if status.connected:
            state = "connected"
        elif status.enabled:
            state = "disconnected"
        else:
            state = "disabled"
        entry = (
            f"- {status.name} ({status.transport}, {status.loading}, "
            f"{state}, {status.tool_count} tool(s))"
        )
        if status.last_error:
            entry += f" — error: {status.last_error}"
        lines.append(entry)
    lines.extend(["", "## Tools"])
    if not entries:
        lines.append("(no connected tools yet — call `mcp__activate` for a server)")
    else:
        for item in entries:
            desc = _compact_desc(item.description)
            suffix = f" — {desc}" if desc else ""
            lines.append(
                f"- `{TOOLS_DIRNAME}/{item.file_name}` ({item.server}){suffix}"
            )
    return "\n".join(lines) + "\n"


__all__ = [
    "INDEX_FILENAME",
    "TOOLS_DIRNAME",
    "McpFsActivateInput",
    "McpFsCallInput",
    "McpFsEntry",
    "McpFsProjection",
    "flat_tool_filenames",
    "make_fs_tools",
    "mcp_prompt_section",
    "project_mcp_directory",
]
