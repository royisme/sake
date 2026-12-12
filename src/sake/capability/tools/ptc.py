"""``run_code`` tool: persistent isolated Python worker with audited tool callbacks."""

import asyncio
import json
import os
import signal
import sys
import time
from asyncio.subprocess import PIPE, Process
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from pydantic import BaseModel, Field, field_validator

from sake.agent.runtime.spill import SpillStore
from sake.agent.tools import types as tool_types
from sake.agent.tools.types import ToolOutput, ToolResult, ToolTimeoutError
from sake.capability.tools.utils import coerce_input

TOOL_NAME = "run_code"
WORKER_MODULE = "sake.capability.tools.ptc_worker"
DISPATCH_ERROR = "PTC_DISPATCH_ERROR"
DISPATCH_LIMIT = "PTC_DISPATCH_LIMIT"
TOOL_NOT_ALLOWED = "PTC_TOOL_NOT_ALLOWED"
RESULT_UNSERIALIZABLE = "RESULT_UNSERIALIZABLE"
WORKER_DIED = "PTC_WORKER_DIED"
WORKER_TIMEOUT = "PTC_TIMEOUT"


class PtcToolDispatcher(Protocol):
    async def dispatch(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> ToolResult: ...


class PtcCommandWrapper(Protocol):
    def wrap_command(self, argv: Sequence[str]) -> list[str]: ...


class RunCodeInput(BaseModel):
    """Input for ``run_code``: Python executed inside the isolated worker."""

    code: str
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)


class PtcConfig(BaseModel):
    """Dispatch allowlist and context-injection budgets for ``run_code``."""

    allowed_tools: frozenset[str] = frozenset()
    max_dispatches: int = Field(default=50, ge=1)
    max_inspect_bytes: int = Field(default=16_384, ge=1)
    policy_fingerprint: str = "default"

    @field_validator("allowed_tools")
    @classmethod
    def _reject_recursion(cls, value: frozenset[str]) -> frozenset[str]:
        if TOOL_NAME in value:
            raise ValueError("run_code must not dispatch itself")
        return value


class PtcError(tool_types.ToolExecutionError):
    """A ``run_code`` failure whose code is its model-visible identity."""

    def __init__(self, code: str, message: str, **data: Any) -> None:
        super().__init__(f"{code}: {message}", metadata={"error_code": code, **data})
        self.code = code

    def frame(self, call_id: Any) -> dict[str, Any]:
        return {"id": call_id, "error": {"code": -32000, "message": str(self)}}


@dataclass
class _RunState:
    rid: int
    call_id: str
    code: str
    dispatches: int = 0
    inspects: list[dict[str, Any]] = field(default_factory=list)


class _Session(NamedTuple):
    process: Process
    stdin: Any
    stdout: Any
    stderr: Any


class PtcRuntime:
    """Owns one isolated worker process and serves its nested tool calls."""

    def __init__(
        self,
        workspace: Path,
        dispatcher: PtcToolDispatcher,
        config: PtcConfig,
        command_wrapper: PtcCommandWrapper | None = None,
        tape: Any | None = None,
        spill_store: SpillStore | None = None,
    ) -> None:
        self._workspace, self._dispatcher, self._config = workspace, dispatcher, config
        self._wrapper, self._tape = command_wrapper, tape
        self._spill = spill_store or SpillStore()
        self._lock, self._next_id, self._session = asyncio.Lock(), 0, None

    async def set_policy_fingerprint(self, value: str) -> None:
        """Retire the isolated worker whenever the sandbox policy changes."""
        self._config = self._config.model_copy(update={"policy_fingerprint": value})
        await self.aclose()

    async def aclose(self) -> None:
        if self._session is not None:
            await self._terminate(self._session)

    async def run(
        self, input_data: BaseModel, context: tool_types.ToolContext | None = None
    ) -> ToolOutput:
        data = coerce_input(input_data, RunCodeInput)
        call_id = context.tool_call_id if context else f"run_code-{self._next_id}"
        async with self._lock:
            return await self._locked(data, call_id)

    async def _locked(self, data: RunCodeInput, cid: str) -> ToolOutput:
        state = _RunState(self._next_id, cid, data.code)
        self._next_id += 1
        session = await self._ensure_session()
        try:
            talk = asyncio.wait_for(self._talk(session, state), data.timeout_seconds)
            message = await talk
        except (TimeoutError, asyncio.CancelledError, PtcError) as exc:
            await self._terminate(session)
            if not isinstance(exc, TimeoutError):
                raise
            timeout = ToolTimeoutError(
                f"{WORKER_TIMEOUT}: over {data.timeout_seconds:g}s"
            )
            timeout.metadata = {"error_code": WORKER_TIMEOUT}
            raise timeout from exc
        error = message.get("error")
        if error is not None:
            details = dict(error.get("data") or {})
            raise PtcError(str(details.pop("error_code")), error["message"], **details)
        payload = {"return": message["result"].get("value"), "inspect": state.inspects}
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        cap = self._config.max_inspect_bytes
        out, ref = await self._spill.spill(self._workspace, cid, text, max_bytes=cap)
        metadata = {
            "dispatch_count": state.dispatches,
            "inspect_count": len(state.inspects),
            "full_bytes": len(text.encode("utf-8")),
            "spill_ref": ref.model_dump() if ref is not None else None,
        }
        return ToolOutput(content=out, metadata=metadata)

    async def _ensure_session(self) -> _Session:
        current = self._session
        if current is not None and current.process.returncode is None:
            return current
        argv = [sys.executable, "-I", "-m", WORKER_MODULE]
        if self._wrapper is not None:
            argv = self._wrapper.wrap_command(argv)
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=self._workspace,
            stdin=PIPE,
            stdout=PIPE,
            stderr=PIPE,
            start_new_session=True,
            limit=1 << 26,
        )
        self._session = _Session(process, process.stdin, process.stdout, process.stderr)
        return self._session

    async def _talk(self, session: _Session, state: _RunState) -> dict[str, Any]:
        stdin, stdout = session.stdin, session.stdout
        request = {"jsonrpc": "2.0", "id": state.rid, "method": "code.run"}
        _write(stdin, request | {"params": {"code": state.code}})
        while line := await stdout.readline():
            message = json.loads(line)
            if message.get("method") == "tool.call":
                await self._dispatch(session, message, state)
            elif message.get("method") == "inspect":
                params = message.get("params") or {}
                entry = {"label": params.get("label"), "value": params.get("value")}
                state.inspects.append(entry)
            elif message.get("id") == state.rid:
                return message
        await session.process.wait()
        stderr = (await session.stderr.read())[-2000:].decode("utf-8", errors="replace")
        raise PtcError(WORKER_DIED, "worker exited before answering", stderr=stderr)

    async def _dispatch(
        self, session: _Session, message: dict[str, Any], state: _RunState
    ) -> None:
        params = message.get("params") or {}
        name, call_id = str(params.get("name")), message.get("id")
        started = time.monotonic()
        failure: PtcError | None = None
        try:
            reply, status = await self._resolve(
                name, params.get("arguments"), call_id, state
            )
            _write(session.stdin, {"jsonrpc": "2.0", **reply})
        except PtcError as exc:
            failure, status = exc, "error"
            _write(session.stdin, {"jsonrpc": "2.0", **exc.frame(call_id)})
        if self._tape is not None:
            self._tape.append_event(
                "trace.ptc_dispatch",
                {
                    "parent_call_id": state.call_id,
                    "tool_name": name,
                    "status": status,
                    "latency_ms": round((time.monotonic() - started) * 1000, 3),
                },
            )
        if failure is not None and failure.code == DISPATCH_LIMIT:
            raise failure

    async def _resolve(
        self, name: str, arguments: Any, call_id: Any, state: _RunState
    ) -> tuple[dict[str, Any], str]:
        if name not in self._config.allowed_tools:
            raise PtcError(
                TOOL_NOT_ALLOWED, f"tool not allowed inside run_code: {name}"
            )
        if state.dispatches >= self._config.max_dispatches:
            raise PtcError(
                DISPATCH_LIMIT, f"at most {self._config.max_dispatches} calls"
            )
        state.dispatches += 1
        try:
            result = await self._dispatcher.dispatch(name, arguments)
            json.dumps(result.model_dump(), allow_nan=False)
        except Exception as exc:
            unserializable = isinstance(exc, (TypeError, ValueError))
            code = RESULT_UNSERIALIZABLE if unserializable else DISPATCH_ERROR
            raise PtcError(code, f"{type(exc).__name__}: {exc}") from exc
        return {"id": call_id, "result": result.model_dump()}, result.status

    async def _terminate(self, session: _Session) -> None:
        self._session = None
        with suppress(ProcessLookupError):
            os.killpg(session.process.pid, signal.SIGKILL)
        await session.process.wait()


def _write(stdin: Any, message: dict[str, Any]) -> None:
    stdin.write(json.dumps(message, allow_nan=False).encode("utf-8") + b"\n")


def make_ptc_tool(
    workspace: Path,
    dispatcher: PtcToolDispatcher,
    *,
    config: PtcConfig,
    command_wrapper: PtcCommandWrapper | None = None,
    tape: Any | None = None,
    spill_store: SpillStore | None = None,
) -> tool_types.ToolDefinition:
    """Build the ``run_code`` tool; use ``PtcRuntime`` for worker lifecycle."""
    runtime = PtcRuntime(
        workspace, dispatcher, config, command_wrapper, tape, spill_store
    )
    return tool_types.ToolDefinition(
        name=TOOL_NAME,
        description=(
            "Run Python in an isolated worker: `await tools.<name>(...)` calls a tool, "
            "`inspect(value, label)` curates context, `return` yields a JSON value."
        ),
        input_model=RunCodeInput,
        handler=runtime.run,
        side_effect=tool_types.ToolSideEffect.WRITE,
        permission=tool_types.ToolPermission.RUN_SHELL,
    )
