"""Streamable HTTP MCP transport (JSON-RPC 2.0 POST, JSON or SSE replies)."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from sake.capability.integrations.credentials import (
    CredentialResolver,
    EnvAndMappingCredentialResolver,
    expand_credentials,
    scrub_resolved_secrets,
)
from sake.capability.integrations.mcp_client import (
    PROTOCOL_VERSION,
    McpClientError,
    McpServerConfig,
    McpToolResult,
    McpToolSpec,
    _envelope,
    initialize_params,
    tool_result_from,
    tool_specs_from,
)

logger = logging.getLogger(__name__)
ACCEPT = "application/json, text/event-stream"
SESSION_HEADER = "mcp-session-id"
ERROR_BODY_CHARS = 500
_NO_REPLY = object()


class McpHttpClient:
    """One streamable-HTTP MCP server; credentials resolve only at start time."""

    def __init__(
        self,
        config: McpServerConfig,
        *,
        resolver: CredentialResolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._resolver = resolver or EnvAndMappingCredentialResolver()
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._session_id: str | None = None
        self._next_id = 0
        self._tools: tuple[McpToolSpec, ...] = ()
        self._secrets: list[str] = []

    @property
    def tools(self) -> tuple[McpToolSpec, ...]:
        return self._tools

    @property
    def connected(self) -> bool:
        return self._client is not None and not self._client.is_closed

    async def start(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.config.timeout_seconds),
            transport=self._transport,
            headers={"Accept": ACCEPT, "Content-Type": "application/json"}
            | self._headers(),
        )
        try:
            await self._request("initialize", initialize_params())
            await self._notify("notifications/initialized")
            await self.list_tools()
        except BaseException:
            await self.close()
            raise

    async def list_tools(self) -> tuple[McpToolSpec, ...]:
        self._tools = tool_specs_from(
            await self._request("tools/list"),
            server_name=self.config.name,
            scrub=self.scrub,
        )
        return self._tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> McpToolResult:
        result = await self._request(
            "tools/call", {"name": name, "arguments": arguments}
        )
        return tool_result_from(result, self.scrub)

    async def close(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()
        self._secrets.clear()

    def scrub(self, text: str) -> str:
        return scrub_resolved_secrets(text, self._secrets)

    def _headers(self) -> dict[str, str]:
        headers = {key: self._expand(v) for key, v in self.config.headers.items()}
        for key, credential in self.config.header_credentials.items():
            value = self._resolver.resolve(credential)
            self._secrets.append(value)
            headers[key] = value
        return headers

    def _expand(self, template: str) -> str:
        value, found = expand_credentials(template, self._resolver)
        self._secrets.extend(found)
        return value

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        request_id = self._next_id
        response = await self._post(_envelope(method, params, request_id))
        try:
            await self._check_status(response, method)
            if session := response.headers.get(SESSION_HEADER):
                self._session_id = session
            if "text/event-stream" in response.headers.get("content-type", ""):
                reply = await self._read_sse(response, request_id)
            else:
                await response.aread()
                reply = self._decode(response.text, request_id)
            if reply is _NO_REPLY:
                raise McpClientError(
                    f"{method}: server closed the stream without a reply"
                )
            return reply
        except McpClientError as exc:
            raise McpClientError(self.scrub(str(exc))) from None
        finally:
            await response.aclose()

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        response = await self._post(_envelope(method, params))
        try:
            await self._check_status(response, method)
        except McpClientError as exc:
            raise McpClientError(self.scrub(str(exc))) from None
        finally:
            await response.aclose()

    async def _check_status(self, response: httpx.Response, method: str) -> None:
        if response.status_code < 400:
            return
        await response.aread()
        if response.status_code == 404:
            # The server forgot our session; drop it so the manager reconnects.
            await self.close()
            raise McpClientError(f"{method}: server rejected the session (404)")
        raise McpClientError(
            f"{method} failed: HTTP {response.status_code}: "
            + response.text[:ERROR_BODY_CHARS]
        )

    async def _post(self, message: dict[str, Any]) -> httpx.Response:
        assert self.config.url is not None and self._client is not None
        headers: dict[str, str] = {}
        if self._session_id is not None:
            headers[SESSION_HEADER] = self._session_id
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        method = str(message.get("method"))
        try:
            request = self._client.build_request(
                "POST", self.config.url, json=message, headers=headers
            )
            return await self._client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            raise McpClientError(
                f"{method} timed out after {self.config.timeout_seconds:g}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise McpClientError(self.scrub(f"{method} failed: {exc}")) from exc

    def _decode(self, body: str, request_id: int) -> Any:
        try:
            message = json.loads(body)
        except json.JSONDecodeError as exc:
            raise McpClientError("invalid JSON response") from exc
        if not isinstance(message, dict):
            raise McpClientError("jsonrpc response is not an object")
        return self._unwrap(message, request_id)

    async def _read_sse(self, response: httpx.Response, request_id: int) -> Any:
        data: list[str] = []
        async for line in response.aiter_lines():
            if line:
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                continue
            if data and (reply := self._sse_reply(data, request_id)) is not _NO_REPLY:
                return reply
            data = []
        return self._sse_reply(data, request_id) if data else _NO_REPLY

    def _sse_reply(self, data: list[str], request_id: int) -> Any:
        try:
            message = json.loads("\n".join(data))
        except json.JSONDecodeError:
            return _NO_REPLY
        if not isinstance(message, dict) or "id" not in message:
            logger.debug("server notification: %s", self.scrub(str(message)))
            return _NO_REPLY
        return self._unwrap(message, request_id)

    def _unwrap(self, message: dict[str, Any], request_id: int) -> Any:
        if message["id"] != request_id:
            raise McpClientError(f"jsonrpc response id {message['id']!r} mismatch")
        if "error" not in message:
            return message.get("result")
        error = message["error"]
        code = error.get("code") if isinstance(error, dict) else ""
        detail = error.get("message", "") if isinstance(error, dict) else error
        raise McpClientError(f"jsonrpc error {code}: {detail}")
