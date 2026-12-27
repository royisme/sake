"""MCP wire shapes: tool specs and ``tools/call`` result conversion."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sake.provider.media import ImageAttachmentError, store_image_bytes
from sake.provider.types.media import ImageAttachment

_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")
MAX_TOOL_NAME_LENGTH = 64
MAX_LIST_PAGES = 1000


class McpClientError(RuntimeError):
    """Raised when a server cannot start, answers with an error, or dies."""


class McpToolSpec(BaseModel):
    """One tool advertised by a server, with its registry-facing name."""

    model_config = ConfigDict(frozen=True)

    server_name: str
    raw_name: str
    registered_name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})


class McpToolResult(BaseModel):
    """Text and image content of one ``tools/call`` reply and its error flag."""

    content: str
    images: list[ImageAttachment] = Field(default_factory=list)
    is_error: bool = False


def sanitize_name_part(name: str) -> str:
    """Keep only ``[A-Za-z0-9_-]`` so the name is safe for the model."""
    return _UNSAFE_NAME_CHARS.sub("_", name.strip()) or "_"


def registered_tool_name(server_name: str, raw_name: str) -> str:
    """Build a provider-safe registry name, hashing the full identity if shortened."""
    name = f"mcp__{sanitize_name_part(server_name)}__{sanitize_name_part(raw_name)}"
    if len(name) <= MAX_TOOL_NAME_LENGTH:
        return name
    digest = hashlib.sha256(f"{server_name}\0{raw_name}".encode()).hexdigest()[:8]
    return f"{name[: MAX_TOOL_NAME_LENGTH - len(digest) - 1]}_{digest}"


def tool_specs_from(
    result: Any, *, server_name: str, scrub: Callable[[str], str]
) -> tuple[McpToolSpec, ...]:
    tools = result.get("tools", []) if isinstance(result, dict) else []
    specs = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("name"):
            name = tool["name"]
            schema = tool.get("inputSchema")
            if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                schema = {"type": "object"}
            specs.append(
                McpToolSpec(
                    server_name=server_name,
                    raw_name=name,
                    registered_name=registered_tool_name(server_name, name),
                    description=scrub(tool.get("description") or ""),
                    parameters=schema,
                )
            )
    return tuple(specs)


async def list_all_tool_specs(
    fetch: Callable[[dict[str, Any] | None], Awaitable[Any]],
    *,
    server_name: str,
    scrub: Callable[[str], str],
) -> tuple[McpToolSpec, ...]:
    """Collect every ``tools/list`` page, following ``nextCursor`` to the end."""
    specs: list[McpToolSpec] = []
    seen_cursors: set[str] = set()
    cursor: str | None = None
    for _ in range(MAX_LIST_PAGES):
        page = await fetch({"cursor": cursor} if cursor is not None else None)
        specs.extend(tool_specs_from(page, server_name=server_name, scrub=scrub))
        next_cursor = page.get("nextCursor") if isinstance(page, dict) else None
        if not isinstance(next_cursor, str) or not next_cursor:
            return tuple(specs)
        if next_cursor in seen_cursors:
            raise McpClientError(f"tools/list returned duplicate cursor: {next_cursor}")
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    raise McpClientError(f"tools/list exceeded {MAX_LIST_PAGES} pages")


def _image_attachment(data: Any, mime_type: Any) -> ImageAttachment | None:
    if not isinstance(data, str) or not data:
        return None
    try:
        raw = base64.b64decode(data)
        return store_image_bytes(
            raw, media_type=mime_type if isinstance(mime_type, str) else None
        )
    except (ImageAttachmentError, OSError, ValueError):
        return None


def _append_image(
    data: Any,
    mime_type: Any,
    images: list[ImageAttachment],
    texts: list[str],
) -> None:
    attachment = _image_attachment(data, mime_type)
    if attachment is None:
        label = (
            mime_type if isinstance(mime_type, str) and mime_type else "unknown type"
        )
        texts.append(f"[image {label} omitted]")
    else:
        images.append(attachment)


def tool_result_from(result: Any, scrub: Callable[[str], str]) -> McpToolResult:
    texts: list[str] = []
    images: list[ImageAttachment] = []
    items = result.get("content") if isinstance(result, dict) else None
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "text":
                text = item.get("text")
                texts.append(text if isinstance(text, str) else "")
            elif kind == "image":
                _append_image(item.get("data"), item.get("mimeType"), images, texts)
            elif kind == "audio":
                mime_type = item.get("mimeType")
                label = (
                    mime_type
                    if isinstance(mime_type, str) and mime_type
                    else "unknown type"
                )
                texts.append(f"[audio {label} omitted]")
            elif kind == "resource_link":
                texts.append(f"{item.get('name') or ''}: {item.get('uri') or ''}")
            elif kind == "resource":
                resource = item.get("resource")
                resource = resource if isinstance(resource, dict) else {}
                if isinstance(resource.get("text"), str):
                    texts.append(resource["text"])
                elif isinstance(resource.get("mimeType"), str) and resource[
                    "mimeType"
                ].startswith("image/"):
                    _append_image(
                        resource.get("blob"), resource.get("mimeType"), images, texts
                    )
                else:
                    mime_type = resource.get("mimeType") or "unknown type"
                    uri = resource.get("uri") or "unknown uri"
                    texts.append(f"[binary resource {uri} ({mime_type}) omitted]")
            else:
                texts.append(f"[unsupported MCP content {kind or 'unknown'}]")
    if not texts and not images:
        if isinstance(result, dict) and "structuredContent" in result:
            texts.append(json.dumps(result["structuredContent"], indent=2))
        else:
            texts.append(json.dumps(result))
    is_error = bool(isinstance(result, dict) and result.get("isError"))
    return McpToolResult(
        content=scrub("\n".join(texts)), images=images, is_error=is_error
    )
