"""Isolated ``run_code`` worker: stdlib-only JSON-RPC over dedicated fd."""

import ast
import asyncio
import functools
import io
import json
import os
import sys
import threading
import time
import traceback
from collections.abc import Awaitable, Callable
from typing import Any, cast

RESULT_UNSERIALIZABLE = "RESULT_UNSERIALIZABLE"
CODE_ERROR = "PTC_CODE_ERROR"
HOST_CLOSED = "PTC_HOST_CLOSED"
MAX_FRAME_BYTES = 1 << 26
MAX_STDOUT_BYTES = 256 * 1024
EVIDENCE_TAIL_BYTES = 1024
USER_FILENAME = "<run_code>"
PROTOCOL_VERSION = 1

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
    tree = compile(code, USER_FILENAME, "exec", flags=flags)
    header = (
        "async def __ptc_run__(tools, inspect, text, store, load, "
        "api, search_tools, describe_tool, describe_namespace, ALL_TOOLS): pass"
    )
    entry = ast.parse(header).body[0]
    cast("ast.AsyncFunctionDef", entry).body = tree.body
    module = ast.fix_missing_locations(ast.Module(body=[entry], type_ignores=[]))
    return compile(module, USER_FILENAME, "exec")


def _tail(text: str) -> str:
    raw = text.encode("utf-8", errors="replace")[-EVIDENCE_TAIL_BYTES:]
    return raw.decode("utf-8", errors="ignore")


def _user_frames(exc: BaseException) -> list[traceback.FrameSummary]:
    frames = traceback.extract_tb(exc.__traceback__)
    return [frame for frame in frames if frame.filename == USER_FILENAME]


def _user_line(exc: BaseException) -> int | None:
    if isinstance(exc, SyntaxError) and exc.filename == USER_FILENAME:
        return exc.lineno
    frames = _user_frames(exc)
    return frames[-1].lineno if frames else None


def _user_trace(exc: BaseException) -> str:
    """Render the traceback without host frames, so no host path leaks."""
    lines = [
        f"  {USER_FILENAME} line {frame.lineno}, in {frame.name}"
        for frame in _user_frames(exc)[-20:]
    ]
    return "\n".join([*lines, f"{type(exc).__name__}: {exc}"])[-4000:]


class _BoundedStdout(io.TextIOBase):
    """In-memory stdout capture capped to ``MAX_STDOUT_BYTES`` UTF-8 bytes."""

    def __init__(self, limit: int = MAX_STDOUT_BYTES) -> None:
        self._limit = limit
        self._chunks: list[str] = []
        self._size = 0
        self.truncated = False

    def write(self, s: str) -> int:
        if not s:
            return 0
        raw = s.encode("utf-8")
        if self._size >= self._limit:
            self.truncated = True
            return len(s)
        remaining = self._limit - self._size
        if len(raw) > remaining:
            self._chunks.append(raw[:remaining].decode("utf-8", errors="ignore"))
            self._size = self._limit
            self.truncated = True
        else:
            self._chunks.append(s)
            self._size += len(raw)
        return len(s)

    def getvalue(self) -> str:
        text = "".join(self._chunks)
        if self.truncated:
            return f"{text}\n[stdout truncated at {self._limit} bytes]"
        return text


class HostLink:
    """Newline-framed JSON-RPC 2.0 channel to the host process."""

    def __init__(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._reader, self._writer = reader, writer
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}

    def send(self, message: Json) -> None:
        self._writer.write(json.dumps(message, allow_nan=False).encode("utf-8") + b"\n")

    async def rpc_request(self, method: str, params: Json) -> Any:
        rid = self._next_id
        self._next_id += 1
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[rid] = future
        try:
            self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        except (TypeError, ValueError) as exc:
            del self._pending[rid]
            raise PtcError(RESULT_UNSERIALIZABLE, f"{method} arguments: {exc}") from exc
        return await future

    async def call_tool(self, name: str, /, *args: Any, **arguments: Any) -> Json:
        if args:
            raise TypeError(
                f"tools.{name}() supports keyword arguments only: "
                f"call tools.{name}(param=value)"
            )
        return cast(
            "Json",
            await self.rpc_request("tool.call", {"name": name, "arguments": arguments}),
        )

    async def serve(self) -> None:
        self.send(
            {
                "jsonrpc": "2.0",
                "method": "worker.ready",
                "params": {"version": PROTOCOL_VERSION},
            }
        )
        task: asyncio.Task[None] | None = None
        while line := await self._reader.readline():
            message = json.loads(line)
            method = message.get("method")
            if method == "code.run":
                task = asyncio.create_task(self._run(message))
            elif method == "code.abort" and task is not None:
                task.cancel()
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
            store_snapshot = params.get("store_snapshot")
            all_tools = params.get("all_tools")
            reply = {
                "id": rid,
                "result": await self._execute(
                    code,
                    store_snapshot=dict(store_snapshot)
                    if isinstance(store_snapshot, dict)
                    else {},
                    all_tools=list(all_tools) if isinstance(all_tools, list) else [],
                ),
            }
        except PtcError as exc:
            reply = {"id": rid, "error": exc.frame()}
        self.send({"jsonrpc": "2.0", **reply})

    async def _execute(
        self,
        code: str,
        *,
        store_snapshot: dict[str, Any],
        all_tools: list[dict[str, Any]],
    ) -> Json:
        texts: list[Any] = []
        staged_set: dict[str, Any] = {}
        staged_del: set[str] = set()
        state = dict(store_snapshot)

        def inspect(value: Any, label: str | None = None) -> None:
            require_json(value)
            self.send(
                {
                    "jsonrpc": "2.0",
                    "method": "inspect",
                    "params": {"label": label, "value": value},
                }
            )

        def text(value: Any) -> None:
            if isinstance(value, str):
                texts.append(value)
                return
            require_json(value)
            encoded = json.dumps(value, ensure_ascii=False)
            is_block = isinstance(value, (dict, list, tuple))
            texts.append(json.loads(encoded) if is_block else encoded)

        def store(key: str, value: Any) -> None:
            if not isinstance(key, str) or not key:
                raise PtcError(CODE_ERROR, "store key must be a non-empty string")
            if value is None:
                state.pop(key, None)
                staged_set.pop(key, None)
                staged_del.add(key)
                return
            require_json(value)
            copied = json.loads(json.dumps(value, allow_nan=False))
            state[key] = copied
            staged_del.discard(key)
            staged_set[key] = copied

        def load(key: str, default: Any = None) -> Any:
            if key not in state:
                return default
            return json.loads(json.dumps(state[key], allow_nan=False))

        async def api(*args: Any) -> Any:
            return await self.rpc_request("catalog.api", {"args": list(args)})

        async def search_tools(
            query: str, *, limit: int = 8, namespace: str | None = None
        ) -> Any:
            return await self.rpc_request(
                "catalog.search",
                {"query": query, "limit": limit, "namespace": namespace},
            )

        async def describe_tool(name: str) -> Any:
            return await self.rpc_request("catalog.describe_tool", {"name": name})

        async def describe_namespace(name: str) -> Any:
            return await self.rpc_request("catalog.describe_namespace", {"name": name})

        stdout_capture = _BoundedStdout()
        prev_stdout = sys.stdout
        sys.stdout = stdout_capture
        namespace: dict[str, Any] = {"__name__": "__ptc__"}
        try:
            exec(compile_user_code(code), namespace)
            entry = cast("Callable[..., Awaitable[Any]]", namespace["__ptc_run__"])
            value = await entry(
                ToolProxy(self),
                inspect,
                text,
                store,
                load,
                api,
                search_tools,
                describe_tool,
                describe_namespace,
                list(all_tools),
            )
            require_json(value)
            store_updates: Json = {}
            if staged_set:
                store_updates["set"] = staged_set
            if staged_del:
                store_updates["del"] = sorted(staged_del)
            return {
                "status": "ok",
                "value": value,
                "stdout": stdout_capture.getvalue(),
                "stdout_truncated": stdout_capture.truncated,
                "texts": texts,
                "store_updates": store_updates,
            }
        except (Exception, asyncio.CancelledError, SystemExit) as exc:
            error = (
                exc
                if isinstance(exc, PtcError)
                else PtcError(
                    CODE_ERROR,
                    f"{type(exc).__name__}: {exc}",
                    traceback=_user_trace(exc),
                )
            )
            shown = [t if isinstance(t, str) else json.dumps(t) for t in texts]
            error.data.update(
                line=_user_line(exc),
                stdout_tail=_tail(stdout_capture.getvalue()),
                texts_tail=_tail("\n".join(shown)),
            )
            raise error from (None if error is exc else exc)
        finally:
            sys.stdout = prev_stdout

    def _resolve(self, message: dict[str, Any]) -> None:
        rid = message.get("id")
        future = self._pending.pop(rid, None) if isinstance(rid, int) else None
        if future is None or future.done():
            return
        if "error" in message:
            code, _, text = str(message["error"].get("message")).partition(": ")
            future.set_exception(PtcError(code, text or "tool call failed"))
        else:
            future.set_result(message.get("result"))


class ToolProxy:
    """``tools`` object handed to user code; attributes become host tool calls."""

    def __init__(self, link: HostLink) -> None:
        self._link = link

    def __getattr__(self, name: str) -> Callable[..., Awaitable[Json]]:
        if name.startswith("_"):
            raise AttributeError(name)
        return functools.partial(self._link.call_tool, name)


def _start_ppid_watchdog() -> None:
    orig_ppid = os.getppid()

    def _watch() -> None:
        while True:
            time.sleep(1.0)
            if os.getppid() != orig_ppid:
                os._exit(1)

    threading.Thread(target=_watch, daemon=True).start()


def _isolate_rpc_stdout() -> Any:
    """Duplicate fd 1 for JSON-RPC and redirect fd 1 to /dev/null."""
    rpc_fd = os.dup(1)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 1)
    finally:
        os.close(devnull_fd)
    return os.fdopen(rpc_fd, "wb", buffering=0)


async def main() -> None:
    _start_ppid_watchdog()
    rpc_out = _isolate_rpc_stdout()
    loop = asyncio.get_running_loop()
    source = asyncio.StreamReader(limit=MAX_FRAME_BYTES)
    read_protocol = asyncio.StreamReaderProtocol(source)
    await loop.connect_read_pipe(lambda: read_protocol, sys.stdin.buffer)
    sink = asyncio.StreamReader(limit=MAX_FRAME_BYTES)
    write_protocol = asyncio.StreamReaderProtocol(sink)
    transport, _ = await loop.connect_write_pipe(lambda: write_protocol, rpc_out)
    writer = asyncio.StreamWriter(transport, write_protocol, source, loop)
    try:
        await HostLink(source, writer).serve()
    finally:
        writer.close()
        await writer.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
