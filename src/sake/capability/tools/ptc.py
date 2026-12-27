"""``run_code`` tool: isolated disposable Python worker with audited tool callbacks."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from sake.agent.runtime.executor_results import (
    PartialOutcome,
    offer_partial_outcome,
)
from sake.agent.runtime.nested import effect_target_updates
from sake.agent.runtime.spill import SpillStore
from sake.agent.tools import types as tool_types
from sake.agent.tools.types import ToolOutput, ToolResult, ToolTimeoutError
from sake.capability.tools.ptc_envelope import CHANNELS_KEY, build_envelope
from sake.capability.tools.ptc_link import (
    WORKER_SCRIPT,
    PtcCommandWrapper,
    RunState,
    WorkerSession,
    request_abort,
    scrubbed_worker_env,
    spawn_worker,
    talk_session,
    terminate_session,
)
from sake.capability.tools.ptc_receipt import (
    EffectDescription,
    attach_receipt,
    failure_body,
    new_effect,
    retarget,
    settle_interrupted,
    settled_state,
)
from sake.capability.tools.ptc_types import (
    TOOL_NAME,
    PtcCatalogHandler,
    PtcConfig,
    PtcStoreBridge,
    PtcToolDispatcher,
    RunCodeInput,
)
from sake.capability.tools.utils import coerce_input

DISPATCH_ERROR = "PTC_DISPATCH_ERROR"
DISPATCH_LIMIT = "PTC_DISPATCH_LIMIT"
TOOL_NOT_ALLOWED = "PTC_TOOL_NOT_ALLOWED"
RESULT_UNSERIALIZABLE = "RESULT_UNSERIALIZABLE"
WORKER_DIED = "PTC_WORKER_DIED"
WORKER_TIMEOUT = "PTC_TIMEOUT"
WORKER_PROTOCOL = "PTC_PROTOCOL_ERROR"
_CANCELLED = "PTC_CANCELLED: run_code was interrupted before completion"
_WALL_MARGIN_SECONDS = 2.0
_EVIDENCE_KEYS = ("line", "stdout_tail", "texts_tail")

_SAFE_RESULT_META_KEYS = (
    "exit_code",
    "truncated",
    "error_code",
    "line_count",
    "total_lines",
)


class PtcError(tool_types.ToolExecutionError):
    """A ``run_code`` failure whose code is its model-visible identity."""

    def __init__(self, code: str, message: str, **data: Any) -> None:
        super().__init__(f"{code}: {message}", metadata={"error_code": code, **data})
        self.code = code

    def frame(self, call_id: Any) -> dict[str, Any]:
        return {"id": call_id, "error": {"code": -32000, "message": str(self)}}


class _NestedTerminalStop(Exception):
    """Internal control exception propagating nested fatal/terminate semantics."""

    def __init__(self, result: ToolResult) -> None:
        super().__init__(result.content)
        self.result = result


def _compact_tool_result(result: ToolResult) -> dict[str, Any]:
    meta = {
        k: result.metadata[k] for k in _SAFE_RESULT_META_KEYS if k in result.metadata
    }
    payload: dict[str, Any] = {
        "status": result.status,
        "content": result.content,
        "metadata": meta,
    }
    if result.images:
        payload["images"] = [img.model_dump() for img in result.images]
    return payload


class PtcRuntime:
    """Owns isolated Python worker execution and serves audited nested calls."""

    def __init__(
        self,
        workspace: Path,
        dispatcher: PtcToolDispatcher,
        config: PtcConfig,
        command_wrapper: PtcCommandWrapper | None = None,
        tape: Any | None = None,
        spill_store: SpillStore | None = None,
        *,
        allow_predicate: Callable[[str], bool] | None = None,
        is_read_only: Callable[[str], bool] | None = None,
        catalog: PtcCatalogHandler | None = None,
        store_bridge: PtcStoreBridge | None = None,
        env_override: dict[str, str] | None = None,
    ) -> None:
        self._workspace, self._dispatcher, self._config = workspace, dispatcher, config
        self._wrapper, self._tape = command_wrapper, tape
        self._spill = spill_store or SpillStore()
        self._allow_predicate = allow_predicate
        self._is_read_only = is_read_only
        self._is_concurrent_safe: Callable[[str], bool] | None = (
            getattr(dispatcher, "is_concurrent_safe", None) or is_read_only
        )
        self._describe_effect: Callable[[str, Any], EffectDescription | None] | None = (
            getattr(dispatcher, "describe_effect", None)
        )
        self._catalog = catalog
        self._store_bridge = store_bridge
        self._env_override = env_override
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._session: WorkerSession | None = None

    async def set_policy_fingerprint(self, value: str) -> None:
        """Retire any active worker whenever the sandbox policy changes."""
        self._config = self._config.model_copy(update={"policy_fingerprint": value})
        await self.aclose()

    async def aclose(self) -> None:
        if self._session is not None:
            session, self._session = self._session, None
            await terminate_session(session)

    async def run(
        self, input_data: BaseModel, context: tool_types.ToolContext | None = None
    ) -> ToolOutput:
        data = coerce_input(input_data, RunCodeInput)
        call_id = context.tool_call_id if context else f"run_code-{self._next_id}"
        # The executor cancels an over-long call and drops its receipt, so the run
        # has to end itself a little earlier.
        wall = context.timeout_seconds if context else None
        deadline = (
            None
            if wall is None
            else asyncio.get_running_loop().time()
            + wall
            - min(_WALL_MARGIN_SECONDS, wall * 0.1)
        )
        async with self._lock:
            state = RunState(self._next_id, call_id, data.code)
            self._next_id += 1
            offer_partial_outcome(
                call_id,
                lambda: PartialOutcome(
                    failure_body(_CANCELLED, state.code, {}, state.effects),
                    state.effects.metadata(),
                    reminder="\n".join(state.effects.summary_lines()),
                ),
            )
            try:
                output = await self._locked(data, state, deadline)
            except tool_types.ToolExecutionError as exc:
                exc.metadata.setdefault("dispatch_count", state.dispatches)
                attach_receipt(exc, exc.metadata, state.code, state.effects)
                raise
        output.metadata.update(state.effects.metadata())
        return output

    async def _locked(
        self, data: RunCodeInput, state: RunState, deadline: float | None
    ) -> ToolOutput:
        session = await self._ensure_session()

        def _set_fatal(exc: Exception) -> None:
            if state.fatal_error is None:
                state.fatal_error = exc

        def _on_inspect(payload: dict[str, Any]) -> None:
            if len(state.inspects) >= self._config.max_inspect_items:
                raise PtcError(
                    WORKER_PROTOCOL,
                    f"exceeded max inspect items ({self._config.max_inspect_items})",
                )
            state.inspects.append(
                {"label": payload.get("label"), "value": payload.get("value")}
            )

        wall = asyncio.timeout_at(deadline)
        try:
            store_snap = self._store_bridge.snapshot() if self._store_bridge else {}
            params: dict[str, Any] = {
                "code": state.code,
                "store_snapshot": store_snap,
                "all_tools": self._catalog.all_tools() if self._catalog else [],
            }
            async with wall:
                message = await talk_session(
                    session,
                    rid=state.rid,
                    params=params,
                    worker_budget=data.timeout_seconds,
                    get_wait_seconds=state.current_wait_seconds,
                    get_fatal=lambda: state.fatal_error,
                    set_fatal=_set_fatal,
                    is_concurrent_safe=self._is_concurrent_safe,
                    on_tool_call=lambda m, s: self._dispatch(m, state, s),
                    on_catalog=self._handle_catalog,
                    on_inspect=_on_inspect,
                    error_factory=PtcError,
                    died_code=WORKER_DIED,
                    protocol_code=WORKER_PROTOCOL,
                    max_concurrent_reads=self._config.max_concurrent_reads,
                )
        except _NestedTerminalStop as stop:
            await self._retire(session)
            child = stop.result
            meta = {
                "dispatch_count": state.dispatches,
                "nested_terminal_tool": child.tool_name,
            }
            if child.fatal:
                raise tool_types.ToolExecutionError(
                    child.content, metadata=meta, fatal=True
                ) from stop
            return ToolOutput(content=child.content, metadata=meta, terminate=True)
        except TimeoutError as exc:
            evidence = await request_abort(session, state.rid)
            await self._retire(session)
            limit = (
                "the run_code wall-clock limit"
                if wall.expired()
                else f"{data.timeout_seconds:g}s"
            )
            raise ToolTimeoutError(
                f"{WORKER_TIMEOUT}: over {limit}",
                metadata={
                    **{k: evidence.get(k) for k in _EVIDENCE_KEYS},
                    "error_code": WORKER_TIMEOUT,
                },
            ) from exc
        except (asyncio.CancelledError, PtcError):
            await self._retire(session)
            raise
        except Exception as exc:
            await self._retire(session)
            raise PtcError(WORKER_PROTOCOL, f"{type(exc).__name__}: {exc}") from exc
        finally:
            if not self._config.reuse_worker and self._session is session:
                await self._retire(session)
        return await self._build_output(message, state, store_snap)

    async def _build_output(
        self,
        message: dict[str, Any],
        state: RunState,
        store_snap: dict[str, Any],
    ) -> ToolOutput:
        error = message.get("error")
        if error is not None:
            details = dict(error.get("data") or {})
            code = str(details.pop("error_code", WORKER_PROTOCOL))
            raise PtcError(code, str(error.get("message", "worker error")), **details)
        result_obj = message.get("result") or {}
        store_meta: dict[str, Any] | None = None
        raw_updates = result_obj.get("store_updates")
        if self._store_bridge and isinstance(raw_updates, dict) and raw_updates:
            store_meta = self._store_bridge.validate_updates(raw_updates, store_snap)
        text, channels = build_envelope(result_obj, state.inspects)
        cap = self._config.max_inspect_bytes
        out, ref = await self._spill.spill(
            self._workspace, state.call_id, text, max_bytes=cap
        )
        metadata: dict[str, Any] = {
            "dispatch_count": state.dispatches,
            "inspect_count": len(state.inspects),
            "full_bytes": len(text.encode("utf-8")),
            "spill_ref": ref.model_dump() if ref is not None else None,
            CHANNELS_KEY: channels,
        }
        if store_meta is not None:
            metadata["codemode_store"] = store_meta
        return ToolOutput(content=out, metadata=metadata)

    async def _ensure_session(self) -> WorkerSession:
        current = self._session
        if (
            self._config.reuse_worker
            and current is not None
            and current.process.returncode is None
        ):
            return current
        if current is not None:
            await self._retire(current)
        session = await spawn_worker(
            self._workspace,
            self._wrapper,
            self._env_override,
            PtcError,
            WORKER_DIED,
            WORKER_PROTOCOL,
        )
        self._session = session
        return session

    async def _retire(self, session: WorkerSession) -> None:
        if self._session is session:
            self._session = None
        await terminate_session(session)

    async def _handle_catalog(
        self,
        message: dict[str, Any],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        call_id = message.get("id")
        method = str(message.get("method", ""))
        params = message.get("params") or {}
        if self._catalog is None:
            await send({"jsonrpc": "2.0", "id": call_id, "result": None})
            return
        try:
            res = self._catalog.handle_rpc(method, params)
            await send({"jsonrpc": "2.0", "id": call_id, "result": res})
        except Exception as exc:
            err = PtcError(DISPATCH_ERROR, f"{type(exc).__name__}: {exc}")
            await send({"jsonrpc": "2.0", **err.frame(call_id)})

    async def _dispatch(
        self,
        message: dict[str, Any],
        state: RunState,
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        params = message.get("params") or {}
        name, call_id = str(params.get("name")), message.get("id")
        arguments, seq = params.get("arguments"), state.dispatches
        describe = self._describe_effect
        effect = new_effect(seq, name, describe(name, arguments) if describe else None)
        started = time.monotonic()
        status = "error"
        failure: Exception | None = None
        state.begin_wait()
        try:
            if seq >= self._config.max_dispatches:
                raise PtcError(
                    DISPATCH_LIMIT,
                    f"at most {self._config.max_dispatches} calls per run_code; "
                    "return what you have and continue in another run",
                )
            state.dispatches += 1
            if self._is_read_only is None or not self._is_read_only(name):
                state.effects.add(effect)
            reply, status = await self._resolve(name, arguments, call_id, effect)
            await send({"jsonrpc": "2.0", **reply})
        except _NestedTerminalStop as stop:
            failure, status = stop, stop.result.status
        except PtcError as exc:
            failure, status = exc, "error"
            await send({"jsonrpc": "2.0", **exc.frame(call_id)})
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            state.end_wait()
            settle_interrupted(effect)
            elapsed = time.monotonic() - started
            if self._tape is not None:
                self._tape.append_event(
                    "trace.ptc_dispatch",
                    {
                        "parent_call_id": state.call_id,
                        "tool_name": name,
                        "status": status,
                        "latency_ms": round(elapsed * 1000, 3),
                        **effect,
                    },
                )
        if isinstance(failure, _NestedTerminalStop):
            raise failure

    def _is_allowed(self, name: str) -> bool:
        if name == TOOL_NAME:
            return False
        if self._allow_predicate is not None:
            return self._allow_predicate(name)
        return name in self._config.allowed_tools

    async def _resolve(
        self, name: str, arguments: Any, call_id: Any, effect: dict[str, Any]
    ) -> tuple[dict[str, Any], str]:
        if not self._is_allowed(name):
            raise PtcError(
                TOOL_NOT_ALLOWED, f"tool not allowed inside run_code: {name}"
            )
        if not isinstance(arguments, dict):
            raise PtcError(DISPATCH_ERROR, "tool arguments must be a JSON object")
        effect["state"] = "started"
        try:
            with effect_target_updates(lambda target: retarget(effect, target)):
                result = await self._dispatcher.dispatch(name, arguments)
            retarget(effect, result.metadata.get("nested_effect_target"))
            effect["state"] = settled_state(result)
            if result.fatal or result.terminate:
                raise _NestedTerminalStop(result)
            json.dumps(result.model_dump(), allow_nan=False)
            compact = _compact_tool_result(result)
            json.dumps(compact, allow_nan=False)
        except _NestedTerminalStop:
            raise
        except Exception as exc:
            unserializable = isinstance(exc, (TypeError, ValueError))
            code = RESULT_UNSERIALIZABLE if unserializable else DISPATCH_ERROR
            raise PtcError(code, f"{type(exc).__name__}: {exc}") from exc
        return {"id": call_id, "result": compact}, result.status


def make_ptc_tool(
    workspace: Path,
    dispatcher: PtcToolDispatcher,
    *,
    config: PtcConfig,
    command_wrapper: PtcCommandWrapper | None = None,
    tape: Any | None = None,
    spill_store: SpillStore | None = None,
    allow_predicate: Callable[[str], bool] | None = None,
    is_read_only: Callable[[str], bool] | None = None,
    catalog: PtcCatalogHandler | None = None,
    store_bridge: PtcStoreBridge | None = None,
) -> tool_types.ToolDefinition:
    """Build the ``run_code`` tool; use ``PtcRuntime`` for worker lifecycle."""
    runtime = PtcRuntime(
        workspace,
        dispatcher,
        config,
        command_wrapper,
        tape,
        spill_store,
        allow_predicate=allow_predicate,
        is_read_only=is_read_only,
        catalog=catalog,
        store_bridge=store_bridge,
    )
    return tool_types.ToolDefinition(
        name=TOOL_NAME,
        description=(
            "Run Python in an isolated sandboxed worker: `await tools.<name>(...)` "
            "calls tools by keyword (reads and network calls run in parallel via "
            "`asyncio.gather`), `print()`/`text()`/"
            "`inspect(value, label)` emit output, `store(k, v)`/`load(k)` persist "
            "branch-scoped state, `await api(...)`/`search_tools(...)` discover APIs, "
            "and `return` yields a JSON value."
        ),
        input_model=RunCodeInput,
        handler=runtime.run,
        side_effect=tool_types.ToolSideEffect.WRITE,
        permission=tool_types.ToolPermission.RUN_SHELL,
        timeout_seconds=600.0,
    )


__all__ = [
    "DISPATCH_ERROR",
    "DISPATCH_LIMIT",
    "RESULT_UNSERIALIZABLE",
    "TOOL_NAME",
    "TOOL_NOT_ALLOWED",
    "WORKER_DIED",
    "WORKER_PROTOCOL",
    "WORKER_SCRIPT",
    "WORKER_TIMEOUT",
    "PtcCatalogHandler",
    "PtcCommandWrapper",
    "PtcConfig",
    "PtcError",
    "PtcRuntime",
    "PtcStoreBridge",
    "PtcToolDispatcher",
    "RunCodeInput",
    "make_ptc_tool",
    "scrubbed_worker_env",
]
