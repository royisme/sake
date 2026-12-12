"""Isolated ``run_code`` worker: stdlib-only JSON-RPC over stdio, run with ``-I``."""

import ast
import asyncio
import functools
import json
import sys
import traceback
from collections.abc import Awaitable, Callable
from typing import Any, cast

RESULT_UNSERIALIZABLE = "RESULT_UNSERIALIZABLE"
CODE_ERROR = "PTC_CODE_ERROR"
HOST_CLOSED = "PTC_HOST_CLOSED"
MAX_FRAME_BYTES = 1 << 26

Json = dict[str, Any]


class PtcError(Exception):
    """Failure reported to the host as a structured error code."""

    def __init__(self, code: str, message: str, **data: Any) -> None:
        super().__init__(message)
        self.code, self.data = code, data

    def frame(self) -> Json:
        data = {"error_code": self.code, **self.data}
        return {"code": -32000, "message": str(self), "data": data}


def require_json(value: Any) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PtcError(
            RESULT_UNSERIALIZABLE, f"value is not JSON serializable: {exc}"
        ) from exc


def compile_user_code(code: str) -> Any:
    flags = ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
    tree = compile(code, "<run_code>", "exec", flags=flags)
    entry = ast.parse("async def __ptc_run__(tools, inspect): pass").body[0]
    cast("ast.AsyncFunctionDef", entry).body = tree.body
    module = ast.fix_missing_locations(ast.Module(body=[entry], type_ignores=[]))
    return compile(module, "<run_code>", "exec")


class HostLink:
    """Newline-framed JSON-RPC 2.0 channel to the host process."""

    def __init__(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._reader, self._writer = reader, writer
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Json]] = {}
        self.inspect: Callable[[Any, str | None], None] | None = None

    def send(self, message: Json) -> None:
        self._writer.write(json.dumps(message, allow_nan=False).encode("utf-8") + b"\n")

    async def call_tool(self, name: str, /, **arguments: Any) -> Json:
        rid = self._next_id
        self._next_id += 1
        future: asyncio.Future[Json] = asyncio.get_running_loop().create_future()
        self._pending[rid] = future
        try:
            params = {"name": name, "arguments": arguments}
            self.send(
                {"jsonrpc": "2.0", "id": rid, "method": "tool.call", "params": params}
            )
        except (TypeError, ValueError) as exc:
            del self._pending[rid]
            raise PtcError(RESULT_UNSERIALIZABLE, f"tool arguments: {exc}") from exc
        return await future

    async def serve(self) -> None:
        task: asyncio.Task[None] | None = None
        while line := await self._reader.readline():
            message = json.loads(line)
            method = message.get("method")
            if method == "code.run":
                task = asyncio.create_task(self._run(message))
            elif method == "inspect" and self.inspect is not None:
                params = message["params"]
                self.inspect(params["value"], params.get("label"))
            elif method is None:
                self._resolve(message)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run(self, message: Json) -> None:
        rid, params = message.get("id"), message.get("params") or {}
        try:
            code = params.get("code")
            if not isinstance(code, str):
                raise PtcError(CODE_ERROR, "code must be a string")
            reply = {"id": rid, "result": await self._execute(code)}
        except PtcError as exc:
            reply = {"id": rid, "error": exc.frame()}
        self.send({"jsonrpc": "2.0", **reply})

    async def _execute(self, code: str) -> Json:
        def inspect(value: Any, label: str | None = None) -> None:
            require_json(value)
            params = {"label": label, "value": value}
            self.send({"jsonrpc": "2.0", "method": "inspect", "params": params})

        namespace: dict[str, Any] = {"__name__": "__ptc__"}
        self.inspect = inspect
        try:
            exec(compile_user_code(code), namespace)
            entry = cast(
                "Callable[[ToolProxy, Any], Awaitable[Any]]", namespace["__ptc_run__"]
            )
            value = await entry(ToolProxy(self), inspect)
            require_json(value)
            return {"status": "ok", "value": value}
        except PtcError:
            raise
        except Exception as exc:
            trace = "".join(traceback.format_exception(exc))[-4000:]
            raise PtcError(
                CODE_ERROR, f"{type(exc).__name__}: {exc}", traceback=trace
            ) from exc
        finally:
            self.inspect = None

    def _resolve(self, message: dict[str, Any]) -> None:
        rid = message.get("id")
        future = self._pending.pop(rid, None) if isinstance(rid, int) else None
        if future is None or future.done():
            return
        if "error" in message:
            code, _, text = str(message["error"].get("message")).partition(": ")
            future.set_exception(PtcError(code, text or "tool call failed"))
        else:
            future.set_result(
                message.get("result") or {"status": "error", "content": "empty"}
            )


class ToolProxy:
    """``tools`` object handed to user code; attributes become host tool calls."""

    def __init__(self, link: HostLink) -> None:
        self._link = link

    def __getattr__(self, name: str) -> Callable[..., Awaitable[Json]]:
        if name.startswith("_"):
            raise AttributeError(name)
        return functools.partial(self._link.call_tool, name)


async def main() -> None:
    loop = asyncio.get_running_loop()
    source = asyncio.StreamReader(limit=MAX_FRAME_BYTES)
    read_protocol = asyncio.StreamReaderProtocol(source)
    transport, _ = await loop.connect_read_pipe(lambda: read_protocol, sys.stdin.buffer)
    sink = asyncio.StreamReader(limit=MAX_FRAME_BYTES)
    write_protocol = asyncio.StreamReaderProtocol(sink)
    transport, _ = await loop.connect_write_pipe(
        lambda: write_protocol, sys.stdout.buffer
    )
    writer = asyncio.StreamWriter(transport, write_protocol, source, loop)
    try:
        await HostLink(source, writer).serve()
    finally:
        writer.close()
        await writer.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
