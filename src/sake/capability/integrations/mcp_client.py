"""MCP server config, the stdio JSON-RPC 2.0 transport, and the client contract."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sake import __version__
from sake.capability.integrations.credentials import (
    CredentialResolver,
    EnvAndMappingCredentialResolver,
    expand_credentials,
    scrub_resolved_secrets,
)

logger = logging.getLogger(__name__)
PIPE = asyncio.subprocess.PIPE
Framing = Literal["newline", "content_length"]
Transport = Literal["stdio", "http"]
PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "sake", "version": __version__}
CLOSE_GRACE_SECONDS = 2.0
STDERR_TAIL_BYTES = 2000
CONTENT_LENGTH = re.compile(rb"Content-Length:\s*(\d+)", re.IGNORECASE)
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")


class McpServerConfig(BaseModel):
    """Pure-JSON config for one MCP server over stdio or streamable HTTP."""

    model_config = ConfigDict(frozen=True)

    name: str
    transport: Transport = "stdio"
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    header_credentials: dict[str, str] = Field(default_factory=dict)
    loading: Literal["eager", "on_demand"] = "on_demand"
    enabled: bool = True
    timeout_seconds: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _transport_fields(self) -> McpServerConfig:
        if self.transport == "stdio" and not self.command:
            raise ValueError("command is required for stdio MCP servers")
        if self.transport == "http" and not (
            self.url and self.url.startswith(("http://", "https://"))
        ):
            raise ValueError(
                "url must be an http:// or https:// URL for http MCP servers"
            )
        return self


class McpToolSpec(BaseModel):
    """One tool advertised by a server, with its registry-facing name."""

    model_config = ConfigDict(frozen=True)

    server_name: str
    raw_name: str
    registered_name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class McpToolResult(BaseModel):
    """Text content of one ``tools/call`` reply and the server's error flag."""

    content: str
    is_error: bool = False


class McpClientError(RuntimeError):
    """Raised when a server cannot start, answers with an error, or dies."""


def sanitize_name_part(name: str) -> str:
    """Keep only ``[A-Za-z0-9_-]`` so the name is safe for the model."""
    return _UNSAFE_NAME_CHARS.sub("_", name.strip()) or "_"


def registered_tool_name(server_name: str, raw_name: str) -> str:
    """Registry name for a server tool: ``mcp__<server_name>__<raw_name>``."""
    return f"mcp__{sanitize_name_part(server_name)}__{sanitize_name_part(raw_name)}"


class McpClient(Protocol):
    """The transport-agnostic client contract the manager drives."""

    config: McpServerConfig

    @property
    def tools(self) -> tuple[McpToolSpec, ...]: ...

    @property
    def connected(self) -> bool: ...

    async def start(self) -> None: ...

    async def list_tools(self) -> tuple[McpToolSpec, ...]: ...

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> McpToolResult: ...

    async def close(self) -> None: ...


def _envelope(
    method: str, params: dict[str, Any] | None, request_id: int = 0
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "jsonrpc": "2.0",
        "method": method,
        "params": params or {},
    }
    if request_id:
        message["id"] = request_id
    return message


def initialize_params() -> dict[str, Any]:
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": CLIENT_INFO,
    }


def tool_specs_from(
    result: Any, *, server_name: str, scrub: Callable[[str], str]
) -> tuple[McpToolSpec, ...]:
    tools = result.get("tools", []) if isinstance(result, dict) else []
    specs = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("name"):
            name = tool["name"]
            specs.append(
                McpToolSpec(
                    server_name=server_name,
                    raw_name=name,
                    registered_name=registered_tool_name(server_name, name),
                    description=scrub(tool.get("description") or ""),
                    parameters=tool.get("inputSchema") or {},
                )
            )
    return tuple(specs)


def tool_result_from(result: Any, scrub: Callable[[str], str]) -> McpToolResult:
    items = result.get("content", []) if isinstance(result, dict) else []
    texts = [
        item.get("text") or json.dumps(item) for item in items if isinstance(item, dict)
    ]
    text = "\n".join(texts) if texts else json.dumps(result)
    is_error = bool(isinstance(result, dict) and result.get("isError"))
    return McpToolResult(content=scrub(text), is_error=is_error)


class JsonRpcProcess:
    """JSON-RPC 2.0 over one child's stdio, owning its process group.

    Replies may be newline-delimited or ``Content-Length``-framed; outgoing
    framing follows ``framing``. Every string leaving here is scrubbed of the
    secrets resolved for the spawn.
    """

    def __init__(self, *, timeout: float, framing: Framing = "newline") -> None:
        self._timeout = timeout
        self._framing = framing
        self._secrets: list[str] = []
        self._process: asyncio.subprocess.Process | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 0
        self._buffer = b""
        self._stderr_tail = b""
        self._closing = False
        self._tasks: list[asyncio.Task[None]] = []

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    def scrub(self, text: str) -> str:
        return scrub_resolved_secrets(text, self._secrets)

    async def start(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None,
        cwd: str | None,
        secrets: Sequence[str] = (),
    ) -> None:
        self._secrets = list(secrets)
        try:
            self._process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=dict(env) if env is not None else None,
                start_new_session=True,
                stdin=PIPE,
                stdout=PIPE,
                stderr=PIPE,
            )
        except OSError as exc:
            raise McpClientError(
                self.scrub(f"failed to start {argv[0]}: {exc}")
            ) from exc
        readers = (self._read_stdout, self._read_stderr)
        self._tasks = [asyncio.create_task(read()) for read in readers]

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._send(_envelope(method, params, request_id))
            return await asyncio.wait_for(future, self._timeout)
        except TimeoutError as exc:
            await self.kill()
            raise McpClientError(
                f"{method} timed out after {self._timeout:g}s"
            ) from exc
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        await self._send(_envelope(method, params))

    async def kill(self) -> None:
        if self._process is None:
            return
        self._closing = True
        with suppress(ProcessLookupError):
            if hasattr(os, "killpg"):
                os.killpg(self._process.pid, signal.SIGKILL)
            else:
                self._process.kill()
        await self._process.wait()

    async def close(self) -> None:
        if self._process is None:
            return
        self._closing = True
        if self.running:
            assert self._process.stdin is not None
            with suppress(OSError):
                self._process.stdin.close()
            try:
                await asyncio.wait_for(self._process.wait(), CLOSE_GRACE_SECONDS)
            except TimeoutError:
                await self.kill()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._fail_pending("server closed")
        self._secrets.clear()

    async def _read_stdout(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        try:
            while chunk := await self._process.stdout.read(65536):
                self._buffer += chunk
                for frame in self._extract_frames():
                    await self._dispatch(frame)
        except (ValueError, McpClientError) as exc:
            if not self._closing:
                logger.warning("jsonrpc stream error: %s", self.scrub(str(exc)))
            await self.kill()
        finally:
            self._fail_pending(
                "server closed" if self._closing else self._exit_reason()
            )

    async def _read_stderr(self) -> None:
        assert self._process is not None and self._process.stderr is not None
        while chunk := await self._process.stderr.read(4096):
            self._stderr_tail = (self._stderr_tail + chunk)[-STDERR_TAIL_BYTES:]

    def _extract_frames(self) -> list[dict[str, Any]]:
        frames: list[dict[str, Any]] = []
        while (body := self._next_frame()) is not None:
            if body.strip():
                frames.append(json.loads(body))
        return frames

    def _next_frame(self) -> bytes | None:
        buffer = self._buffer.lstrip(b"\r\n")
        if buffer.startswith(b"Content-Length:"):
            header_end = buffer.find(b"\r\n\r\n")
            if header_end < 0:
                return None
            match = CONTENT_LENGTH.search(buffer, 0, header_end)
            if match is None:
                raise ValueError("Content-Length header without a length")
            start, length = header_end + 4, int(match.group(1))
            if len(buffer) < start + length:
                return None
            self._buffer = buffer[start + length :]
            return buffer[start : start + length]
        newline = buffer.find(b"\n")
        if newline < 0:
            return None
        self._buffer = buffer[newline + 1 :]
        return buffer[:newline]

    async def _dispatch(self, message: dict[str, Any]) -> None:
        if "method" in message and "id" in message:
            error = {"code": -32601, "message": "method not found"}
            await self._send({"jsonrpc": "2.0", "id": message["id"], "error": error})
            return
        if "id" not in message:
            logger.debug("server notification: %s", self.scrub(json.dumps(message)))
            return
        future = self._pending.get(message["id"])
        if future is None or future.done():
            return
        if "error" not in message:
            future.set_result(message.get("result"))
            return
        error = message["error"]
        code = error.get("code") if isinstance(error, dict) else ""
        detail = error.get("message", "") if isinstance(error, dict) else error
        future.set_exception(
            McpClientError(self.scrub(f"jsonrpc error {code}: {detail}"))
        )

    async def _send(self, message: dict[str, Any]) -> None:
        stdin = self._process.stdin if self._process is not None else None
        if not self.running or stdin is None:
            raise McpClientError("server is not connected")
        body = json.dumps(message).encode("utf-8")
        if self._framing == "content_length":
            body = b"Content-Length: %d\r\n\r\n%b" % (len(body), body)
        else:
            body += b"\n"
        try:
            stdin.write(body)
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise McpClientError("server closed its stdin") from exc

    def _fail_pending(self, reason: str) -> None:
        while self._pending:
            _, future = self._pending.popitem()
            if not future.done():
                future.set_exception(McpClientError(self.scrub(reason)))

    def _exit_reason(self) -> str:
        code = self._process.returncode if self._process is not None else "unknown"
        tail = self._stderr_tail.decode("utf-8", "replace").strip()
        return self.scrub(
            f"server exited (code {code})" + (f": {tail}" if tail else "")
        )


class McpStdioClient:
    """One stdio MCP server; credentials resolve only at spawn time."""

    def __init__(
        self, config: McpServerConfig, *, resolver: CredentialResolver | None = None
    ) -> None:
        self.config = config
        self._resolver = resolver or EnvAndMappingCredentialResolver()
        self._rpc = JsonRpcProcess(timeout=config.timeout_seconds)
        self._tools: tuple[McpToolSpec, ...] = ()

    @property
    def tools(self) -> tuple[McpToolSpec, ...]:
        return self._tools

    @property
    def connected(self) -> bool:
        return self._rpc.running

    async def start(self) -> None:
        secrets: list[str] = []
        args = [self._expand(arg, secrets) for arg in self.config.args]
        env = {
            key: self._expand(value, secrets) for key, value in self.config.env.items()
        }
        await self._rpc.start(
            [self.config.command, *args],
            env=os.environ | env,
            cwd=self.config.cwd,
            secrets=secrets,
        )
        await self._rpc.request("initialize", initialize_params())
        await self._rpc.notify("notifications/initialized")
        await self.list_tools()

    async def list_tools(self) -> tuple[McpToolSpec, ...]:
        self._tools = tool_specs_from(
            await self._rpc.request("tools/list"),
            server_name=self.config.name,
            scrub=self._rpc.scrub,
        )
        return self._tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> McpToolResult:
        result = await self._rpc.request(
            "tools/call", {"name": name, "arguments": arguments}
        )
        return tool_result_from(result, self._rpc.scrub)

    async def close(self) -> None:
        await self._rpc.close()

    def _expand(self, template: str, secrets: list[str]) -> str:
        value, found = expand_credentials(template, self._resolver)
        secrets.extend(found)
        return value
