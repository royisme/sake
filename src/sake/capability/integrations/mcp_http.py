"""Streamable HTTP MCP transport (JSON-RPC 2.0 POST, JSON or SSE replies)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import httpx

from sake.capability.integrations.credentials import (
    CredentialResolver,
    EnvAndMappingCredentialResolver,
    expand_credentials,
    expand_env_vars,
    scrub_resolved_secrets,
)
from sake.capability.integrations.jsonrpc_stdio import CANCEL_REASON, _envelope
from sake.capability.integrations.mcp_client import (
    PROTOCOL_VERSION,
    McpClientError,
    McpServerConfig,
    McpToolResult,
    McpToolSpec,
    initialize_params,
    tool_result_from,
)
from sake.capability.integrations.mcp_protocol import list_all_tool_specs

logger = logging.getLogger(__name__)
ACCEPT = "application/json, text/event-stream"
SESSION_HEADER = "mcp-session-id"
ERROR_BODY_CHARS = 500
_NO_REPLY = object()


class _SessionExpired(McpClientError):
    """The server forgot our session (HTTP 404); the request did not run."""


class _CallTimeout(McpClientError):
    pass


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
        self._cancel_tasks: set[asyncio.Task[None]] = set()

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
            await self._request(
                "initialize",
                initialize_params(),
                timeout=self.config.effective_startup_timeout_seconds,
            )
            await self._notify(
                "notifications/initialized",
                timeout=self.config.effective_startup_timeout_seconds,
            )
            await self.list_tools()
        except BaseException:
            await self.close()
            raise

    async def list_tools(self) -> tuple[McpToolSpec, ...]:
        async def fetch_page(params: dict[str, Any] | None) -> Any:
            return await self._request(
                "tools/list",
                params,
                timeout=self.config.effective_startup_timeout_seconds,
            )

        self._tools = await list_all_tool_specs(
            fetch_page, server_name=self.config.name, scrub=self.scrub
        )
        return self._tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> McpToolResult:
        result = await self._request(
            "tools/call",
            {"name": name, "arguments": arguments},
            timeout=self.config.timeout_seconds,
        )
        return await asyncio.to_thread(tool_result_from, result, self.scrub)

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
        value, found = expand_env_vars(value)
        self._secrets.extend(found)
        return value

    async def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        _retried: bool = False,
    ) -> Any:
        effective = self.config.timeout_seconds if timeout is None else timeout
        self._next_id += 1
        request_id = self._next_id
        had_session = self._session_id is not None
        progress_token = request_id if method == "tools/call" else None
        call_params = params
        if progress_token is not None:
            meta = (params or {}).get("_meta")
            call_params = {
                **(params or {}),
                "_meta": {
                    **(meta if isinstance(meta, dict) else {}),
                    "progressToken": progress_token,
                },
            }
        try:
            return await self._run_attempt(
                _envelope(method, call_params, request_id),
                effective,
                request_id,
                had_session,
                progress_token,
            )
        except _SessionExpired as exc:
            if _retried or method == "initialize":
                await self.close()
                raise McpClientError(self.scrub(str(exc))) from None
            # The server forgot our session without running the request, so
            # re-initialize on a fresh session and retry the request once.
            self._session_id = None
            await self._request("initialize", initialize_params(), timeout=effective)
            await self._notify("notifications/initialized", timeout=effective)
            return await self._request(method, params, timeout=timeout, _retried=True)
        except _CallTimeout as exc:
            if method != "initialize":
                await self._send_cancelled(request_id, effective)
            raise McpClientError(
                f"{self.config.name}: {method} timed out after {effective:g}s"
            ) from exc
        except asyncio.CancelledError:
            if method != "initialize":
                task = asyncio.create_task(self._send_cancelled(request_id, effective))
                self._cancel_tasks.add(task)
                task.add_done_callback(self._cancel_tasks.discard)
            raise
        except McpClientError as exc:
            raise McpClientError(self.scrub(str(exc))) from None

    async def _run_attempt(
        self,
        message: dict[str, Any],
        effective: float,
        request_id: int,
        had_session: bool,
        progress_token: int | None,
    ) -> Any:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + effective
        woke = asyncio.Event()

        def on_progress() -> None:
            nonlocal deadline
            deadline = loop.time() + effective
            woke.set()

        task = asyncio.create_task(
            self._attempt(
                message, effective, request_id, had_session, progress_token, on_progress
            )
        )
        waiter = asyncio.create_task(woke.wait())
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise _CallTimeout()
                done, _ = await asyncio.wait(
                    {task, waiter},
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if task in done:
                    return task.result()
                if waiter in done:
                    woke.clear()
                    waiter = asyncio.create_task(woke.wait())
                    continue
                raise _CallTimeout()
        finally:
            waiter.cancel()
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await asyncio.gather(task, return_exceptions=True)

    async def _attempt(
        self,
        message: dict[str, Any],
        effective: float,
        request_id: int,
        had_session: bool,
        progress_token: int | None,
        on_progress: Callable[[], None],
    ) -> Any:
        method = str(message.get("method"))
        response = await self._post(message, effective)
        try:
            await self._check_status(response, method, had_session=had_session)
            if session := response.headers.get(SESSION_HEADER):
                self._session_id = session
            if "text/event-stream" in response.headers.get("content-type", ""):
                reply = await self._read_sse(
                    response, request_id, progress_token, on_progress
                )
            else:
                await response.aread()
                reply = self._decode(response.text, request_id)
            if reply is _NO_REPLY:
                raise McpClientError(
                    f"{method}: server closed the stream without a reply"
                )
            return reply
        finally:
            await response.aclose()

    async def _send_cancelled(self, request_id: int, timeout: float) -> None:
        if self._client is None or self._client.is_closed:
            return
        with suppress(McpClientError):
            await self._notify(
                "notifications/cancelled",
                {"requestId": request_id, "reason": CANCEL_REASON},
                timeout=timeout,
            )

    async def _notify(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> None:
        effective = self.config.timeout_seconds if timeout is None else timeout
        response = await self._post(_envelope(method, params), effective)
        try:
            await self._check_status(response, method)
        except McpClientError as exc:
            raise McpClientError(self.scrub(str(exc))) from None
        finally:
            await response.aclose()

    async def _check_status(
        self, response: httpx.Response, method: str, *, had_session: bool = False
    ) -> None:
        if response.status_code < 400:
            return
        await response.aread()
        if response.status_code == 404:
            if had_session:
                raise _SessionExpired(f"{method}: server rejected the session (404)")
            await self.close()
            raise McpClientError(f"{method}: server rejected the session (404)")
        raise McpClientError(
            f"{method} failed: HTTP {response.status_code}: "
            + response.text[:ERROR_BODY_CHARS]
        )

    async def _post(self, message: dict[str, Any], timeout: float) -> httpx.Response:
        assert self.config.url is not None and self._client is not None
        headers: dict[str, str] = {}
        if self._session_id is not None:
            headers[SESSION_HEADER] = self._session_id
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        method = str(message.get("method"))
        try:
            request = self._client.build_request(
                "POST", self.config.url, json=message, headers=headers, timeout=timeout
            )
            return await self._client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            raise _CallTimeout(
                f"{self.config.name}: {method} timed out after {timeout:g}s"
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

    async def _read_sse(
        self,
        response: httpx.Response,
        request_id: int,
        progress_token: int | None,
        on_progress: Callable[[], None],
    ) -> Any:
        data: list[str] = []
        async for line in response.aiter_lines():
            if line:
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                continue
            if (
                data
                and (
                    reply := self._sse_reply(
                        data, request_id, progress_token, on_progress
                    )
                )
                is not _NO_REPLY
            ):
                return reply
            data = []
        if not data:
            return _NO_REPLY
        return self._sse_reply(data, request_id, progress_token, on_progress)

    def _sse_reply(
        self,
        data: list[str],
        request_id: int,
        progress_token: int | None,
        on_progress: Callable[[], None],
    ) -> Any:
        try:
            message = json.loads("\n".join(data))
        except json.JSONDecodeError:
            return _NO_REPLY
        if not isinstance(message, dict):
            logger.debug("server notification: %s", self.scrub(str(message)))
            return _NO_REPLY
        if "id" not in message:
            params = message.get("params")
            if (
                message.get("method") == "notifications/progress"
                and progress_token is not None
                and isinstance(params, dict)
                and params.get("progressToken") == progress_token
            ):
                on_progress()
            else:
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
