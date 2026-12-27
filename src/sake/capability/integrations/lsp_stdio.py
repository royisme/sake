"""Read-only LSP tools (definition, references, hover, document symbols)."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

from sake.agent.runtime.roots import AccessRoots, PathAction
from sake.agent.tools.types import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.integrations.mcp_client import JsonRpcProcess, McpClientError

logger = logging.getLogger(__name__)

LSP_METHODS = frozenset(
    {
        "textDocument/definition",
        "textDocument/references",
        "textDocument/hover",
        "textDocument/documentSymbol",
    }
)
LSP_CAPABILITIES = {
    "textDocument": {
        "definition": {},
        "references": {},
        "hover": {},
        "documentSymbol": {},
    }
}
LANGUAGE_IDS = {
    ".py": "python",
    ".ts": "typescript",
    ".js": "javascript",
    ".rs": "rust",
}


class LspServerConfig(BaseModel):
    """Pure-JSON config for one stdio LSP server and the suffixes it owns."""

    model_config = ConfigDict(frozen=True)

    name: str
    extensions: tuple[str, ...]
    command: str
    args: tuple[str, ...] = ()
    root_uri: str | None = None
    timeout_seconds: float = Field(default=20.0, gt=0)

    @field_validator("extensions")
    @classmethod
    def _dot_prefixed(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if not values:
            raise ValueError("at least one extension is required")
        return tuple(
            value if value.startswith(".") else f".{value}" for value in values
        )


class LspLocation(BaseModel):
    """A file range (0-based line, UTF-16 character)."""

    path: str
    line: int
    character: int
    end_line: int | None = None
    end_character: int | None = None


class LspSymbol(BaseModel):
    """A declared symbol and where it starts."""

    name: str
    kind: int
    path: str
    line: int
    character: int


class LspHoverResult(BaseModel):
    """Hover text for one position."""

    contents: str
    path: str
    line: int
    character: int


class LspError(RuntimeError):
    """Raised when no server owns a file or a server cannot answer."""


class LspStdioClient:
    """One LSP server over Content-Length stdio; documents open on first use."""

    def __init__(self, config: LspServerConfig, workspace: Path) -> None:
        self.config = config
        self._workspace = workspace
        self._rpc = JsonRpcProcess(
            timeout=config.timeout_seconds, framing="content_length"
        )
        self._opened: set[str] = set()

    @property
    def connected(self) -> bool:
        return self._rpc.running

    async def start(self) -> None:
        if self._rpc.running:
            return
        self._opened.clear()
        root_uri = self.config.root_uri or _file_uri(self._workspace)
        await self._rpc.start(
            [self.config.command, *self.config.args],
            env=None,
            cwd=str(self._workspace),
        )
        try:
            await self._rpc.request(
                "initialize",
                {
                    "processId": None,
                    "rootUri": root_uri,
                    "capabilities": LSP_CAPABILITIES,
                },
            )
            await self._rpc.notify("initialized", {})
        except BaseException:
            await self.close()
            raise

    async def definition(
        self, path: Path, line: int, character: int
    ) -> list[LspLocation]:
        uri = await self._ensure_open(path)
        result = await self._request(
            "textDocument/definition", _position(uri, line, character)
        )
        return _locations(result, _file_uri(path))

    async def references(
        self,
        path: Path,
        line: int,
        character: int,
        *,
        include_declaration: bool = False,
    ) -> list[LspLocation]:
        uri = await self._ensure_open(path)
        params = _position(uri, line, character) | {
            "context": {"includeDeclaration": include_declaration}
        }
        result = await self._request("textDocument/references", params)
        return _locations(result, _file_uri(path))

    async def hover(
        self, path: Path, line: int, character: int
    ) -> LspHoverResult | None:
        uri = await self._ensure_open(path)
        result = await self._request(
            "textDocument/hover", _position(uri, line, character)
        )
        if not isinstance(result, dict) or not result.get("contents"):
            return None
        return LspHoverResult(
            contents=_hover_text(result["contents"]),
            path=str(path),
            line=line,
            character=character,
        )

    async def document_symbols(self, path: Path) -> list[LspSymbol]:
        uri = await self._ensure_open(path)
        result = await self._request(
            "textDocument/documentSymbol", {"textDocument": {"uri": uri}}
        )
        return _symbols(result, str(path))

    async def close(self) -> None:
        await self._rpc.close()

    async def _ensure_open(self, path: Path) -> str:
        await self.start()
        uri = _file_uri(path)
        if uri not in self._opened:
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise LspError(f"cannot read {path}: {exc}") from exc
            document = {
                "uri": uri,
                "languageId": LANGUAGE_IDS.get(
                    path.suffix, path.suffix.lstrip(".") or "plaintext"
                ),
                "version": 1,
                "text": text,
            }
            await self._rpc.notify("textDocument/didOpen", {"textDocument": document})
            self._opened.add(uri)
        return uri

    async def _request(self, method: str, params: dict[str, Any]) -> Any:
        if method not in LSP_METHODS:
            raise LspError(f"refusing non read-only LSP method '{method}'")
        try:
            return await self._rpc.request(method, params)
        except McpClientError as exc:
            raise LspError(f"lsp server '{self.config.name}': {exc}") from exc


class LspRouter:
    """Routes files to the LSP server registered for their suffix."""

    def __init__(
        self, workspace: Path, configs: Sequence[LspServerConfig] = ()
    ) -> None:
        self._workspace = workspace.resolve()
        self._configs = {
            suffix: config for config in configs for suffix in config.extensions
        }
        self._clients: dict[str, LspStdioClient] = {}

    def running_servers(self) -> list[str]:
        return sorted(
            name for name, client in self._clients.items() if client.connected
        )

    def client_for(self, path: Path) -> LspStdioClient:
        config = self._configs.get(path.suffix)
        if config is None:
            raise LspError(f"no LSP server configured for '{path.suffix}'")
        client = self._clients.get(config.name)
        if client is None:
            client = self._clients[config.name] = LspStdioClient(
                config, self._workspace
            )
        return client

    async def close_all(self) -> None:
        clients, self._clients = list(self._clients.values()), {}
        for client in clients:
            await client.close()


class LspDefinitionInput(BaseModel):
    """Position of a symbol (0-based line, UTF-16 character)."""

    path: str
    line: int = Field(ge=0)
    character: int = Field(ge=0)


class LspReferencesInput(LspDefinitionInput):
    """Position of a symbol plus whether to include its declaration."""

    include_declaration: bool = False


class LspSymbolsInput(BaseModel):
    """File whose declared symbols are requested."""

    path: str


def create_lsp_tools(router: LspRouter, workspace: Path) -> list[ToolDefinition]:
    """The four read-only LSP tools, confined to ``workspace``."""
    workspace = workspace.resolve()

    async def definition(data: LspDefinitionInput) -> ToolOutput:
        path = _confined(workspace, data.path)
        return _output(
            await router.client_for(path).definition(path, data.line, data.character)
        )

    async def references(data: LspReferencesInput) -> ToolOutput:
        path = _confined(workspace, data.path)
        client = router.client_for(path)
        return _output(
            await client.references(
                path,
                data.line,
                data.character,
                include_declaration=data.include_declaration,
            )
        )

    async def hover(data: LspDefinitionInput) -> ToolOutput:
        path = _confined(workspace, data.path)
        result = await router.client_for(path).hover(path, data.line, data.character)
        content = json.dumps(
            result.model_dump(mode="json") if result else None, indent=2
        )
        return ToolOutput(content=content, metadata={"path": str(path)})

    async def document_symbols(data: LspSymbolsInput) -> ToolOutput:
        path = _confined(workspace, data.path)
        return _output(await router.client_for(path).document_symbols(path))

    def tool(
        name: str, description: str, input_model: type[BaseModel], handler: Any
    ) -> ToolDefinition:
        return ToolDefinition(
            name=name,
            description=description,
            input_model=input_model,
            handler=handler,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
            paths=lambda a: [a.path],
        )

    return [
        tool(
            "lsp_definition",
            "LSP: where the symbol at path:line:character is defined.",
            LspDefinitionInput,
            definition,
        ),
        tool(
            "lsp_references",
            "LSP: references to the symbol at path:line:character.",
            LspReferencesInput,
            references,
        ),
        tool(
            "lsp_hover",
            "LSP: type/doc hover for the symbol at path:line:character.",
            LspDefinitionInput,
            hover,
        ),
        tool(
            "lsp_document_symbols",
            "LSP: symbols declared in a file.",
            LspSymbolsInput,
            document_symbols,
        ),
    ]


def _confined(workspace: Path, path: str) -> Path:
    candidate = AccessRoots(primary=workspace).check(path, action=PathAction.READ)
    if candidate is None:
        raise ToolExecutionError(f"path escapes workspace: {path}")
    return candidate


def _output(items: Sequence[LspLocation] | Sequence[LspSymbol]) -> ToolOutput:
    content = json.dumps([item.model_dump(mode="json") for item in items], indent=2)
    return ToolOutput(content=content, metadata={"count": len(items)})


def _file_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _position(uri: str, line: int, character: int) -> dict[str, Any]:
    return {
        "textDocument": {"uri": uri},
        "position": {"line": line, "character": character},
    }


def _uri_path(uri: str) -> str | None:
    parsed = urlparse(uri)
    return unquote(parsed.path) if parsed.scheme == "file" else None


def _locations(result: Any, fallback_uri: str) -> list[LspLocation]:
    items = result if isinstance(result, list) else [result] if result else []
    fallback = _uri_path(fallback_uri)
    locations = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if "targetUri" in item:
            uri, rng = item["targetUri"], item.get("targetRange", {})
        else:
            uri, rng = item.get("uri", fallback_uri), item.get("range", {})
        path = _uri_path(uri) or fallback
        if path is None:
            continue
        start, end = rng.get("start", {}), rng.get("end", {})
        locations.append(
            LspLocation(
                path=path,
                line=start.get("line", 0),
                character=start.get("character", 0),
                end_line=end.get("line"),
                end_character=end.get("character"),
            )
        )
    return locations


def _symbols(result: Any, path: str) -> list[LspSymbol]:
    symbols: list[LspSymbol] = []
    for item in result or []:
        if not isinstance(item, dict) or "name" not in item:
            continue
        if "location" in item:
            for location in _locations(item["location"], ""):
                symbols.append(
                    LspSymbol(
                        name=item["name"],
                        kind=item.get("kind", 0),
                        path=location.path,
                        line=location.line,
                        character=location.character,
                    )
                )
            continue
        start = item.get("range", {}).get("start", {})
        symbols.append(
            LspSymbol(
                name=item["name"],
                kind=item.get("kind", 0),
                path=path,
                line=start.get("line", 0),
                character=start.get("character", 0),
            )
        )
        symbols.extend(_symbols(item.get("children"), path))
    return symbols


def _hover_text(contents: Any) -> str:
    if isinstance(contents, str):
        return contents
    if isinstance(contents, dict):
        return str(contents.get("value", ""))
    return "\n\n".join(
        _hover_text(item) for item in contents if isinstance(item, (str, dict))
    )
