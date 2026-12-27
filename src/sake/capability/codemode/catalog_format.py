"""Pure formatting helpers for the Code Mode catalog."""

from __future__ import annotations

import re
from typing import Any, Protocol

from sake.agent.tools.types import ToolDefinition

_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7a3]+")
_HYPHEN_RUN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")


class McpSpecLike(Protocol):
    server_name: str
    raw_name: str
    registered_name: str
    description: str
    parameters: dict[str, Any]


def _first_sentence(text: str, limit: int = 180) -> str:
    cleaned = " ".join(text.split())
    sentence = re.split(r"(?<=[.!?])\s", cleaned, maxsplit=1)[0]
    return sentence[:limit]


def _type_name(schema: dict[str, Any]) -> str:
    if "anyOf" in schema or "oneOf" in schema:
        variants = schema.get("anyOf") or schema.get("oneOf") or []
        names = [
            _type_name(variant) for variant in variants if isinstance(variant, dict)
        ]
        return " | ".join(dict.fromkeys(names)) or "Any"
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(str(part) for part in kind)
    if kind == "array":
        items = schema.get("items") or {}
        return f"list[{_type_name(items) if isinstance(items, dict) else 'Any'}]"
    if kind == "object":
        return "dict"
    return str(kind) if kind else "Any"


def render_signature(defn: ToolDefinition, schema: dict[str, Any] | None = None) -> str:
    """Render a compact Python-style signature for one tool."""
    if schema is None:
        schema = defn.input_model.model_json_schema()
    properties = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    params: list[str] = []
    for name, spec in properties.items():
        spec = spec if isinstance(spec, dict) else {}
        type_name = _type_name(spec)
        if name in required:
            params.append(f"{name}: {type_name}")
        else:
            default = spec.get("default")
            rendered = "None" if default is None else repr(default)
            if len(rendered) > 40:
                rendered = rendered[:37] + "..."
            params.append(f"{name}: {type_name} = {rendered}")
    description = _first_sentence(defn.description)
    head = f"{defn.name}({', '.join(params)})"
    return f"{head}  # {description}" if description else head


def _tokens(text: str) -> set[str]:
    lowered = text.lower()
    tokens: set[str] = set()
    for match in re.findall(r"[a-z0-9_]+", lowered):
        whole = match.strip("_")
        if not whole:
            continue
        tokens.add(whole)
        tokens.update(part for part in whole.split("_") if part)
    for match in _HYPHEN_RUN.findall(lowered):
        tokens.add(match.replace("-", "_"))
        tokens.update(part for part in match.split("-") if part)
    for run in _CJK_RUN.findall(text):
        tokens.add(run)
        tokens.update(run)
        tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def _placeholder(spec: Any) -> Any:
    if isinstance(spec, dict) and spec.get("enum"):
        return spec["enum"][0]
    kind = spec.get("type") if isinstance(spec, dict) else None
    values = {"integer": 0, "number": 0, "boolean": True, "array": [], "object": {}}
    return values.get(kind, "...") if isinstance(kind, str) else "..."


def _schema_summary(schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "parameters": sorted((schema.get("properties") or {}).keys()),
        "required": list(schema.get("required") or []),
    }


def spec_example(spec: McpSpecLike) -> str:
    """Executable standard call for one connected MCP spec (fs mode)."""
    schema = spec.parameters if isinstance(spec.parameters, dict) else {}
    properties = schema.get("properties") or {}
    names = [n for n in schema.get("required") or [] if n in properties]
    names = names or list(properties)
    arguments = {name: _placeholder(properties.get(name)) for name in names}
    return (
        f"await tools.mcp__call(server={spec.server_name!r}, "
        f"tool={spec.raw_name!r}, arguments={arguments!r})"
    )


def _spec_signature(spec: McpSpecLike) -> str:
    description = _first_sentence(spec.description or "")
    head = f"{spec.registered_name}(server: str, tool: str, arguments: dict)"
    line = f"{head}  # {description}" if description else head
    return f"{line} | {spec_example(spec)}"
