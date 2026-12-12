"""Loopback-only HTTP gateway: socket lifecycle, Host/token checks, framing."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
import socket
from collections.abc import AsyncGenerator, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Protocol
from urllib.parse import parse_qs, unquote, urlsplit

log = logging.getLogger(__name__)

BIND_HOST = "127.0.0.1"
TOKEN_HEADER = "x-sake-token"
TOKEN_COOKIE = "sake_token"
_MAX_HEADER_BYTES = 16 * 1024
_MAX_BODY_BYTES = 1024 * 1024
_ALLOWED_HOSTS = ("127.0.0.1", "localhost")


@dataclass
class HttpRequest:
    method: str
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    body: bytes = b""


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    content_type: str = "application/json"
    headers: list[tuple[str, str]] = field(default_factory=list)
    stream: AsyncGenerator[bytes, None] | None = None


class HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class RequestHandler(Protocol):
    async def dispatch(self, request: HttpRequest) -> Response: ...


class WebUiChannel:
    """``LifecycleChannel`` bound to ``127.0.0.1`` only; there is no host option.

    ``start`` serves until ``stop_event`` is set and then releases the socket,
    so the channel also ends cleanly when its task is cancelled.
    """

    def __init__(
        self,
        handler: RequestHandler,
        *,
        port: int = 0,
        token: str | None = None,
        on_bound: Callable[[str], None] | None = None,
    ) -> None:
        self._handler = handler
        self._on_bound = on_bound
        self._requested_port = port
        self.token = token or secrets.token_urlsafe(24)
        self._server: asyncio.AbstractServer | None = None
        self._bound_port = port
        self._connections: set[asyncio.Task[None]] = set()
        self._writers: set[asyncio.StreamWriter] = set()

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def bound(self) -> str:
        return f"{BIND_HOST}:{self.port}"

    @property
    def url(self) -> str:
        return f"http://{self.bound}/?token={self.token}"

    async def start(self, stop_event: asyncio.Event) -> None:
        sock = _listen(self._requested_port)
        try:
            self._bound_port = int(sock.getsockname()[1])
            self._server = await asyncio.start_server(
                self._handle, sock=sock, limit=_MAX_HEADER_BYTES
            )
        except BaseException:
            sock.close()
            raise
        log.info("web control plane listening on %s", self.bound)
        if self._on_bound is not None:
            self._on_bound(self.bound)
        try:
            await stop_event.wait()
        finally:
            await self.stop()

    async def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
        for writer in list(self._writers):
            writer.close()
        tasks = list(self._connections)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for writer in list(self._writers):
            writer.transport.abort()
        if server is not None:
            if hasattr(server, "close_clients"):
                server.close_clients()
            with suppress(TimeoutError):
                await asyncio.wait_for(server.wait_closed(), timeout=1.0)
            if hasattr(server, "abort_clients"):
                server.abort_clients()

    def authorized(self, request: HttpRequest) -> bool:
        cookie = _parse_cookies(request.headers.get("cookie", "")).get(TOKEN_COOKIE, "")
        supplied = (
            request.headers.get(TOKEN_HEADER, ""),
            request.query.get("token", ""),
            cookie,
        )
        return any(hmac.compare_digest(self.token, s) for s in supplied if s)

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        self._writers.add(writer)
        try:
            await self._serve_one(reader, writer)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception:
            log.exception("web control plane request failed")
        finally:
            self._writers.discard(writer)
            if not writer.is_closing():
                writer.close()
            with suppress(ConnectionError, OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), timeout=0.2)
            if task is not None:
                self._connections.discard(task)

    async def _serve_one(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            request = await self._read_request(reader)
        except (HttpError, ValueError, asyncio.LimitOverrunError) as exc:
            await _write(writer, _error_response(HTTPStatus.BAD_REQUEST, str(exc)))
            return
        if not _host_allowed(request.headers.get("host", "")):
            await _write(writer, _error_response(HTTPStatus.FORBIDDEN, "host rejected"))
            return
        if request.method == "POST" and not self.authorized(request):
            await _write(
                writer, _error_response(HTTPStatus.FORBIDDEN, "token rejected")
            )
            return
        try:
            response = await self._handler.dispatch(request)
        except HttpError as exc:
            response = _error_response(exc.status, exc.message)
        if request.method == "GET" and request.path == "/" and self.authorized(request):
            response.headers.append(_set_cookie(self.token))
        if response.stream is None:
            await _write(writer, response)
            return
        await self._stream(writer, reader, response)

    async def _read_request(self, reader: asyncio.StreamReader) -> HttpRequest:
        lines = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
        method, target, _version = lines[0].split(" ", 2)
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        length = int(headers.get("content-length", "0"))
        if length > _MAX_BODY_BYTES:
            raise HttpError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
        body = await reader.readexactly(length) if length else b""
        split = urlsplit(target)
        query = {k: v[0] for k, v in parse_qs(split.query).items()}
        return HttpRequest(method, unquote(split.path), query, headers, body)

    async def _stream(
        self,
        writer: asyncio.StreamWriter,
        reader: asyncio.StreamReader,
        response: Response,
    ) -> None:
        assert response.stream is not None
        writer.write(_head(response))
        await writer.drain()
        disconnected = asyncio.ensure_future(reader.read(1))
        pending: asyncio.Future[bytes] | None = None
        try:
            while True:
                pending = asyncio.ensure_future(response.stream.__anext__())
                await asyncio.wait(
                    {pending, disconnected}, return_when=asyncio.FIRST_COMPLETED
                )
                if disconnected.done():
                    break
                writer.write(pending.result())
                await writer.drain()
        except StopAsyncIteration:
            pass
        finally:
            for fut in (pending, disconnected):
                if fut is not None and not fut.done():
                    fut.cancel()
            await asyncio.gather(
                *(fut for fut in (pending, disconnected) if fut is not None),
                return_exceptions=True,
            )
            await response.stream.aclose()


def _listen(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((BIND_HOST, port))
    sock.listen(128)
    return sock


def _host_allowed(host: str) -> bool:
    name, sep, port = host.strip().lower().partition(":")
    if name not in _ALLOWED_HOSTS:
        return False
    return not sep or (port.isdigit() and 1 <= int(port) <= 65535)


def _parse_cookies(header: str) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for part in header.split(";"):
        if "=" in part:
            name, value = part.strip().split("=", 1)
            cookies[name] = value
    return cookies


def _set_cookie(token: str) -> tuple[str, str]:
    return "Set-Cookie", f"{TOKEN_COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict"


def _head(response: Response) -> bytes:
    headers = [
        *(f"{name}: {value}" for name, value in response.headers),
        f"Content-Type: {response.content_type}",
        "Cache-Control: no-store",
        "X-Content-Type-Options: nosniff",
        "Connection: close",
    ]
    if response.stream is None:
        headers.append(f"Content-Length: {len(response.body)}")
    reason = HTTPStatus(response.status).phrase
    return (
        f"HTTP/1.1 {response.status} {reason}\r\n" + "\r\n".join(headers) + "\r\n\r\n"
    ).encode("latin-1")


async def _write(writer: asyncio.StreamWriter, response: Response) -> None:
    writer.write(_head(response) + response.body)
    await writer.drain()


def _error_response(status: int, message: str) -> Response:
    return Response(status, json.dumps({"error": message}).encode())
