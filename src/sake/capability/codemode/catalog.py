"""Live-registry catalog: aliasing, namespaces, signatures, RPC."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from sake.agent.tools import ToolRegistry
from sake.agent.tools.types import ToolDefinition
from sake.capability.codemode.catalog_format import (
    McpSpecLike,
    _schema_summary,
    _spec_signature,
    _tokens,
    render_signature,
    spec_example,
)

EXCLUDED_NESTED_TOOLS: frozenset[str] = frozenset(
    {"run_code", "exit_plan_mode", "subagent"}
)


@dataclass(frozen=True)
class McpDirectory:
    """Read-only in-memory MCP directory snapshot (never connects)."""

    specs: tuple[McpSpecLike, ...] = ()
    servers: tuple[str, ...] = ()
    mode: str = "fs"
    connected_servers: tuple[str, ...] = ()
    lazy_tool_names: dict[str, tuple[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.connected_servers and self.specs:
            connected = tuple(dict.fromkeys(s.server_name for s in self.specs))
            object.__setattr__(self, "connected_servers", connected)


def _normalize(name: str) -> str:
    return name.lower().replace("-", "_")


def _tool_callee(name: str) -> str:
    return f"tools.{name}" if name.isidentifier() else f"getattr(tools, {name!r})"


def resolve_alias(
    registry: ToolRegistry,
    raw_name: str,
    excluded: frozenset[str] = EXCLUDED_NESTED_TOOLS,
) -> str | None:
    """Resolve an exact or normalized tool name; raise when ambiguous."""
    if raw_name in excluded:
        return None
    names = [t.name for t in registry.definitions() if t.name not in excluded]
    if raw_name in names:
        return raw_name
    wanted = _normalize(raw_name)
    matches = [name for name in names if _normalize(name) == wanted]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        joined = ", ".join(sorted(matches))
        raise ValueError(f"ambiguous tool alias {raw_name!r}: {joined}")
    return None


def namespace_of(tool_name: str) -> str:
    """Group a tool name into its catalog namespace."""
    if tool_name.startswith("mcp__"):
        parts = tool_name.split("__")
        return f"mcp__{parts[1]}" if len(parts) >= 3 and parts[1] else "mcp"
    if tool_name.startswith("ctx_"):
        return "context"
    if tool_name.startswith("memory_"):
        return "memory"
    return "core"


@dataclass(frozen=True)
class _Entry:
    name: str
    namespace: str
    description: str
    tool: ToolDefinition | None = None
    spec: McpSpecLike | None = None


class RegistryCatalog:
    """``PtcCatalogHandler`` over a live registry getter plus MCP directory."""

    def __init__(
        self,
        get_registry: Callable[[], ToolRegistry],
        get_mcp_directory: Callable[[], Any] | None = None,
        *,
        get_mcp_specs: Callable[[], Sequence[McpSpecLike]] | None = None,
    ) -> None:
        self._get_registry = get_registry
        self._get_mcp_directory = get_mcp_directory or get_mcp_specs

    def _directory(self) -> McpDirectory:
        raw = self._get_mcp_directory() if self._get_mcp_directory else None
        if raw is None:
            return McpDirectory()
        if isinstance(raw, McpDirectory):
            return raw
        if isinstance(raw, dict):
            return McpDirectory(
                specs=tuple(raw.get("specs") or ()),
                servers=tuple(raw.get("servers") or ()),
                mode=str(raw.get("mode") or "fs"),
                connected_servers=tuple(raw.get("connected_servers") or ()),
                lazy_tool_names=raw.get("lazy_tool_names") or {},
            )
        specs = tuple(raw)
        servers = tuple(dict.fromkeys(spec.server_name for spec in specs))
        return McpDirectory(specs, servers)

    def _definitions(self) -> list[ToolDefinition]:
        return [
            tool
            for tool in self._get_registry().definitions()
            if tool.name not in EXCLUDED_NESTED_TOOLS
        ]

    def _specs(self) -> list[McpSpecLike]:
        names = set(self._get_registry().names())
        if "mcp__call" not in names:
            return []
        return [
            spec
            for spec in self._directory().specs
            if spec.registered_name not in names
        ]

    def _pending_examples(self) -> dict[str, str]:
        directory = self._directory()
        connected = set(directory.connected_servers)
        names = set(self._get_registry().names())
        examples: dict[str, str] = {}
        for server in directory.servers:
            if server in connected:
                continue
            if directory.mode == "direct":
                lazy = directory.lazy_tool_names.get(server)
                if lazy is None:
                    continue
                activate, call = lazy
                if activate in names:
                    examples[server] = f"await {_tool_callee(activate)}()"
                elif call in names:
                    examples[server] = (
                        f"await {_tool_callee(call)}(name='<raw tool name>', arguments="
                        "{})"
                    )
            elif "mcp__call" in names:
                if "mcp__activate" in names:
                    examples[server] = f"await tools.mcp__activate(server={server!r})"
                else:
                    examples[server] = (
                        f"await tools.mcp__call(server={server!r}, "
                        "tool='<raw tool name>', arguments={...})"
                    )
        return examples

    def _pending_hint(self, server: str, example: str) -> str:
        return (
            f"MCP server {server!r} is not connected; first run "
            f"`{example}`, then search again."
        )

    def _pending_match(self, raw: str) -> tuple[str, str] | None:
        examples = self._pending_examples()
        for server, example in examples.items():
            if raw in (server, f"mcp__{server}") or raw.startswith(f"mcp__{server}__"):
                return server, example
        wanted = _tokens(raw)
        for server, example in examples.items():
            if wanted & _tokens(server):
                return server, example
        return None

    def _entries(self) -> list[_Entry]:
        entries = [
            _Entry(tool.name, namespace_of(tool.name), tool.description, tool=tool)
            for tool in self._definitions()
        ]
        for spec in self._specs():
            name = spec.registered_name
            entries.append(
                _Entry(name, namespace_of(name), spec.description, spec=spec)
            )
        return entries

    def _pending_row(
        self, server: str, example: str, name: str | None = None
    ) -> dict[str, Any]:
        return {
            "name": name or f"mcp__{server}",
            "namespace": f"mcp__{server}",
            "description": self._pending_hint(server, example),
            "signature": example,
            "server": server,
            "connected": False,
            "hint": example,
            "example": example,
        }

    def _row(self, entry: _Entry) -> dict[str, Any]:
        row: dict[str, Any] = {
            "name": entry.name,
            "namespace": entry.namespace,
            "description": entry.description,
        }
        if entry.spec is not None:
            row.update(
                server=entry.spec.server_name,
                tool=entry.spec.raw_name,
                example=spec_example(entry.spec),
                connected=True,
            )
        return row

    def _entry_signature(self, entry: _Entry) -> str:
        if entry.spec is not None:
            return _spec_signature(entry.spec)
        assert entry.tool is not None
        return render_signature(entry.tool)

    def _entry_lines(self, entry: _Entry) -> list[str]:
        if entry.spec is None:
            return [self._entry_signature(entry)]
        schema = entry.spec.parameters
        if not isinstance(schema, dict):
            schema = {}
        return [
            self._entry_signature(entry),
            f"example: {spec_example(entry.spec)}",
            f"schema: {json.dumps(schema, ensure_ascii=False, sort_keys=True)}",
        ]

    def _resolve_entry(self, raw_name: str) -> _Entry | None:
        entries = self._entries()
        try:
            canonical = resolve_alias(self._get_registry(), raw_name)
        except ValueError:
            canonical = None
        match = next((e for e in entries if e.name == canonical), None)
        if match is not None:
            return match
        wanted = _normalize(raw_name)
        for entry in entries:
            if entry.spec is None:
                continue
            spec = entry.spec
            candidates = {
                spec.registered_name,
                spec.raw_name,
                f"{spec.server_name}__{spec.raw_name}",
                f"mcp__{spec.server_name}__{spec.raw_name}",
            }
            if raw_name in candidates or wanted in map(_normalize, candidates):
                return entry
        return None

    def all_tools(self) -> list[dict[str, Any]]:
        """Return name/namespace/description rows for every allowed tool."""
        return [self._row(entry) for entry in self._entries()]

    def namespaces(self) -> list[str]:
        """Return sorted catalog namespaces over allowed tools."""
        return sorted({entry.namespace for entry in self._entries()})

    def handle_rpc(self, method: str, params: dict[str, Any]) -> Any:
        """Dispatch one catalog RPC method from the worker."""
        handlers = {
            "catalog.api": self._api,
            "catalog.search": self._search,
            "catalog.describe_tool": self._describe_tool,
            "catalog.describe_namespace": self._describe_namespace,
        }
        handler = handlers.get(method)
        if handler is None:
            raise ValueError(f"unknown catalog method: {method}")
        return handler(params)

    def _api(self, params: dict[str, Any]) -> str:
        lines = [
            line for arg in params.get("args") or [] for line in self._api_arg(arg)
        ]
        return "\n".join(lines) if lines else "(no tools matched)"

    def _api_arg(self, arg: Any) -> list[str]:
        if isinstance(arg, dict):
            if "query" in arg:
                return self._search_lines(arg)
            if "namespace" in arg:
                return self._namespace_lines(str(arg["namespace"]))
            return ["(unrecognized api argument)"]
        if isinstance(arg, str):
            entry = self._resolve_entry(arg)
            entries = self._entries()
            namespaced = [e for e in entries if e.namespace == arg]
            if namespaced and arg not in {e.name for e in entries}:
                return [self._entry_signature(e) for e in namespaced]
            if entry is not None:
                return self._entry_lines(entry)
            pending = self._pending_match(arg)
            if pending is not None:
                return [self._pending_hint(*pending)]
            return self._search_lines({"query": arg})
        return [f"(unsupported api argument: {arg!r})"]

    def _namespace_lines(self, namespace: str) -> list[str]:
        entries = [e for e in self._entries() if e.namespace == namespace]
        if entries:
            return [self._entry_signature(e) for e in entries]
        pending = self._pending_match(namespace)
        if pending is not None and namespace in (pending[0], f"mcp__{pending[0]}"):
            return [self._pending_hint(*pending)]
        return [f"(no tools in namespace {namespace!r})"]

    def _pending_hints_for(self, query: str) -> list[str]:
        pending = self._pending_match(query) if query.strip() else None
        return [self._pending_hint(*pending)] if pending is not None else []

    def _search_lines(self, params: dict[str, Any]) -> list[str]:
        query = str(params.get("query") or "")
        hits = self._search_hits(query)
        namespace = params.get("namespace")
        if namespace:
            hits = [e for e in hits if e.namespace == str(namespace)]
        limit = _bounded_limit(params.get("limit"), default=8, maximum=25)
        lines = [self._entry_signature(e) for e in hits[:limit]]
        if not namespace and len(lines) < limit:
            lines.extend(self._pending_hints_for(query))
        return lines

    def _search_hits(self, query: str) -> list[_Entry]:
        wanted = _tokens(query)
        if query.strip() and not wanted:
            return []
        scored: list[tuple[int, str, _Entry]] = []
        for entry in self._entries():
            spec = entry.spec
            name_text = (
                f"{spec.registered_name} {spec.raw_name} {spec.server_name}"
                if spec is not None
                else entry.name
            )
            haystack_text = f"{name_text} {entry.namespace} {entry.description}"
            name_tokens = _tokens(name_text)
            haystack = _tokens(haystack_text)
            score = 3 * len(wanted & name_tokens) + len(wanted & haystack)
            if wanted and score == 0:
                continue
            scored.append((score, entry.name, entry))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [entry for _score, _name, entry in scored]

    def _search(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        query = str(params.get("query") or "")
        namespace = params.get("namespace")
        hits = self._search_hits(query)
        if namespace:
            hits = [e for e in hits if e.namespace == str(namespace)]
        limit = _bounded_limit(params.get("limit"), default=8, maximum=25)
        rows = [
            {**self._row(e), "signature": self._entry_signature(e)}
            for e in hits[:limit]
        ]
        if not namespace and query.strip() and len(rows) < limit:
            pending = self._pending_match(query)
            if pending is not None and all(
                row.get("server") != pending[0] for row in rows
            ):
                rows.append(self._pending_row(*pending))
        return rows

    def _describe_tool(self, params: dict[str, Any]) -> dict[str, Any] | None:
        raw_name = str(params.get("name") or "")
        entry = self._resolve_entry(raw_name)
        if entry is not None and entry.spec is not None:
            schema = entry.spec.parameters
            if not isinstance(schema, dict):
                schema = {}
            row = self._row(entry)
            row.update(
                signature=self._entry_signature(entry),
                schema=schema,
                parameters=schema,
                schema_summary=_schema_summary(schema),
            )
            return row
        if entry is not None and entry.tool is not None:
            tool = entry.tool
            schema = tool.input_model.model_json_schema()
            row = self._row(entry)
            row.update(
                signature=render_signature(tool, schema),
                schema=schema,
                schema_summary=_schema_summary(schema),
            )
            return row
        pending = self._pending_match(raw_name) if raw_name else None
        return (
            self._pending_row(*pending, name=raw_name) if pending is not None else None
        )

    def _describe_namespace(self, params: dict[str, Any]) -> dict[str, Any] | None:
        namespace = str(params.get("name") or params.get("namespace") or "")
        matched = [self._row(e) for e in self._entries() if e.namespace == namespace]
        if matched:
            return {"name": namespace, "tools": matched}
        pending = self._pending_match(namespace)
        if pending is not None and namespace in (pending[0], f"mcp__{pending[0]}"):
            return {**self._pending_row(*pending, name=namespace), "tools": []}
        return None


def _bounded_limit(raw: Any, *, default: int, maximum: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return default
    return max(1, min(maximum, raw))
