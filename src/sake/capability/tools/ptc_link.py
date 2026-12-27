"""Framed worker transport and concurrent dispatch for ``run_code``."""

from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from sake.capability.tools import ptc_limits
from sake.capability.tools.ptc_limits import IpcLimits
from sake.capability.tools.ptc_process import (
    WORKER_SCRIPT,
    PtcCommandWrapper,
    WorkerSession,
    loads_strict,
    read_stderr_ring,
    request_abort,
    scrubbed_worker_env,
    spawn_worker,
    terminate_session,
)
from sake.capability.tools.ptc_receipt import EffectLedger

_MAX_CONCURRENT_READS = 8
_MAX_FRAMES = 2000
_MAX_TOTAL_FRAME_BYTES = 16 * 1024 * 1024


@dataclass
class RunState:
    """Mutable per-run accounting and union wait timer for one ``code.run``."""

    rid: int
    call_id: str
    code: str
    dispatches: int = 0
    active_dispatches: int = 0
    wait_started: float | None = None
    dispatch_wait_seconds: float = 0.0
    inspects: list[dict[str, Any]] = field(default_factory=list)
    effects: EffectLedger = field(default_factory=EffectLedger)
    fatal_error: Exception | None = None

    def begin_wait(self) -> None:
        if self.active_dispatches == 0:
            self.wait_started = time.monotonic()
        self.active_dispatches += 1

    def end_wait(self) -> None:
        self.active_dispatches = max(0, self.active_dispatches - 1)
        if self.active_dispatches == 0 and self.wait_started is not None:
            self.dispatch_wait_seconds += time.monotonic() - self.wait_started
            self.wait_started = None

    def current_wait_seconds(self) -> float:
        if self.wait_started is not None:
            return self.dispatch_wait_seconds + (time.monotonic() - self.wait_started)
        return self.dispatch_wait_seconds


async def talk_session(
    session: WorkerSession,
    *,
    rid: int,
    params: dict[str, Any],
    worker_budget: float,
    get_wait_seconds: Callable[[], float],
    get_fatal: Callable[[], Exception | None],
    set_fatal: Callable[[Exception], None],
    is_concurrent_safe: Callable[[str], bool] | None,
    on_tool_call: Callable[
        [dict[str, Any], Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[None]
    ],
    on_catalog: Callable[
        [dict[str, Any], Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[None]
    ],
    on_inspect: Callable[[dict[str, Any]], None],
    error_factory: Callable[..., Exception],
    died_code: str,
    protocol_code: str,
    max_concurrent_reads: int = _MAX_CONCURRENT_READS,
    max_frames: int = _MAX_FRAMES,
    max_total_bytes: int = _MAX_TOTAL_FRAME_BYTES,
    ipc_limits: IpcLimits | None = None,
    max_worker_rss_bytes: int = ptc_limits.DEFAULT_WORKER_RSS_BYTES,
) -> dict[str, Any]:
    """Drive one ``code.run`` with concurrent safe calls and a worker-time budget."""
    limits = ptc_limits.resolve_limits(
        ipc_limits,
        max_frames=max_frames,
        max_worker_total_bytes=max_total_bytes,
        max_worker_rss_bytes=max_worker_rss_bytes,
    )
    started = time.monotonic()
    last_rss_poll = started
    talk_task = asyncio.create_task(
        _talk_loop(
            session,
            rid=rid,
            params=params,
            get_fatal=get_fatal,
            set_fatal=set_fatal,
            is_concurrent_safe=is_concurrent_safe,
            on_tool_call=on_tool_call,
            on_catalog=on_catalog,
            on_inspect=on_inspect,
            error_factory=error_factory,
            died_code=died_code,
            protocol_code=protocol_code,
            max_concurrent_reads=max_concurrent_reads,
            max_frames=max_frames,
            max_total_bytes=max_total_bytes,
            ipc_limits=limits,
        )
    )

    def _consume_talk() -> None:
        if talk_task.done() and not talk_task.cancelled():
            talk_task.exception()

    try:
        while not talk_task.done():
            if (fatal := get_fatal()) is not None:
                talk_task.cancel()
                await asyncio.gather(talk_task, return_exceptions=True)
                raise fatal
            if time.monotonic() - last_rss_poll >= limits.rss_poll_seconds:
                last_rss_poll = time.monotonic()
                rss = await ptc_limits.exceeded_rss(session.process.pid, limits)
                if rss is not None:
                    talk_task.cancel()
                    await asyncio.gather(talk_task, return_exceptions=True)
                    if session.process.pid > 1:
                        with suppress(ProcessLookupError, PermissionError):
                            os.killpg(session.process.pid, signal.SIGKILL)
                    raise error_factory(
                        protocol_code,
                        f"worker RSS {rss} B exceeded "
                        f"limit {limits.max_worker_rss_bytes} B",
                    )
            elapsed_worker = (time.monotonic() - started) - get_wait_seconds()
            remaining = worker_budget - elapsed_worker
            if remaining <= 0:
                talk_task.cancel()
                await asyncio.gather(talk_task, return_exceptions=True)
                raise TimeoutError
            done, _ = await asyncio.wait({talk_task}, timeout=min(remaining, 0.25))
            if done:
                break
        if (fatal := get_fatal()) is not None:
            _consume_talk()
            raise fatal
        return talk_task.result()
    except asyncio.CancelledError:
        talk_task.cancel()
        await asyncio.gather(talk_task, return_exceptions=True)
        raise


def _assert_finite_json(
    value: Any, error_factory: Callable[..., Exception], code: str
) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise error_factory(code, f"non-finite float in worker payload: {value!r}")
    if isinstance(value, list):
        for item in value:
            _assert_finite_json(item, error_factory, code)
    elif isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise error_factory(code, "worker JSON object keys must be strings")
            _assert_finite_json(v, error_factory, code)


def _validate_terminal_frame(
    message: dict[str, Any],
    error_factory: Callable[..., Exception],
    protocol_code: str,
) -> None:
    has_result = "result" in message
    has_error = "error" in message
    if has_result == has_error:
        raise error_factory(
            protocol_code,
            "terminal worker frame must contain exactly one of 'result' or 'error'",
        )
    if has_result:
        res = message["result"]
        if not isinstance(res, dict) or res.get("status") != "ok":
            raise error_factory(
                protocol_code,
                "terminal worker 'result' must be an object with status='ok'",
            )
        _assert_finite_json(res, error_factory, protocol_code)
        stdout = res.get("stdout")
        if stdout is not None and not isinstance(stdout, str):
            raise error_factory(protocol_code, "worker 'stdout' must be a string")
        texts = res.get("texts")
        if texts is not None and (
            not isinstance(texts, list)
            or not all(isinstance(t, (str, dict, list)) for t in texts)
        ):
            raise error_factory(
                protocol_code, "worker 'texts' must be a list of text or JSON blocks"
            )
        updates = res.get("store_updates")
        if updates is not None and not isinstance(updates, dict):
            raise error_factory(
                protocol_code, "worker 'store_updates' must be an object"
            )
    if has_error and not isinstance(message["error"], dict):
        raise error_factory(protocol_code, "terminal worker 'error' must be an object")


async def _talk_loop(
    session: WorkerSession,
    *,
    rid: int,
    params: dict[str, Any],
    get_fatal: Callable[[], Exception | None],
    set_fatal: Callable[[Exception], None],
    is_concurrent_safe: Callable[[str], bool] | None,
    on_tool_call: Callable[
        [dict[str, Any], Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[None]
    ],
    on_catalog: Callable[
        [dict[str, Any], Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[None]
    ],
    on_inspect: Callable[[dict[str, Any]], None],
    error_factory: Callable[..., Exception],
    died_code: str,
    protocol_code: str,
    max_concurrent_reads: int = _MAX_CONCURRENT_READS,
    max_frames: int = _MAX_FRAMES,
    max_total_bytes: int = _MAX_TOTAL_FRAME_BYTES,
    ipc_limits: IpcLimits | None = None,
) -> dict[str, Any]:
    limits = ptc_limits.resolve_limits(
        ipc_limits,
        max_frames=max_frames,
        max_worker_total_bytes=max_total_bytes,
    )
    host_budget = ptc_limits.DirectionBudget(limits, "host")
    worker_budget = ptc_limits.DirectionBudget(limits, "worker")
    write_lock = asyncio.Lock()
    read_sem = asyncio.Semaphore(max(1, max_concurrent_reads))
    pending_reads: list[asyncio.Task[None]] = []
    last_write: asyncio.Task[None] | None = None
    inflight_all: set[asyncio.Task[None]] = set()
    seen_call_ids: set[Any] = set()

    def _charge(budget: ptc_limits.DirectionBudget, nbytes: int) -> None:
        try:
            budget.charge(nbytes)
        except ptc_limits.IpcBudgetError as exc:
            raise error_factory(protocol_code, str(exc)) from exc

    async def _send(payload: dict[str, Any]) -> None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8") + b"\n"
        _charge(host_budget, len(data))
        async with write_lock:
            session.stdin.write(data)
            await session.stdin.drain()

    await _send({"jsonrpc": "2.0", "id": rid, "method": "code.run", "params": params})

    def _fail_fast(exc: Exception) -> None:
        set_fatal(exc)
        current = asyncio.current_task()
        for task in list(inflight_all):
            if task is not current and not task.done():
                task.cancel()

    async def _run_read(
        msg: dict[str, Any], wait_for: asyncio.Task[None] | None
    ) -> None:
        try:
            if wait_for is not None:
                await asyncio.gather(wait_for, return_exceptions=True)
            if get_fatal() is not None:
                return
            async with read_sem:
                if get_fatal() is not None:
                    return
                await on_tool_call(msg, _send)
        except Exception as exc:
            _fail_fast(exc)

    async def _run_write(
        msg: dict[str, Any],
        wait_for_write: asyncio.Task[None] | None,
        wait_for_reads: list[asyncio.Task[None]],
    ) -> None:
        try:
            blockers = [
                *(t for t in (wait_for_write,) if t is not None),
                *wait_for_reads,
            ]
            if blockers:
                await asyncio.gather(*blockers, return_exceptions=True)
            if get_fatal() is not None:
                return
            await on_tool_call(msg, _send)
        except Exception as exc:
            _fail_fast(exc)

    try:
        while line := await session.stdout.readline():
            if (fatal := get_fatal()) is not None:
                raise fatal
            _charge(worker_budget, len(line))
            message = loads_strict(line)
            if not isinstance(message, dict):
                raise error_factory(protocol_code, "worker frame must be a JSON object")
            method = message.get("method")
            if method == "tool.call":
                call_id = message.get("id")
                if call_id is None or call_id in seen_call_ids:
                    raise error_factory(
                        protocol_code, f"invalid or duplicate tool.call id: {call_id!r}"
                    )
                seen_call_ids.add(call_id)
                call_params = message.get("params")
                if not isinstance(call_params, dict):
                    raise error_factory(
                        protocol_code, "tool.call params must be a JSON object"
                    )
                name = str(call_params.get("name", ""))
                if is_concurrent_safe is not None and is_concurrent_safe(name):
                    task = asyncio.create_task(_run_read(message, last_write))
                    pending_reads.append(task)
                    task.add_done_callback(
                        lambda t: (
                            pending_reads.remove(t) if t in pending_reads else None
                        )
                    )
                else:
                    prior_reads = list(pending_reads)
                    pending_reads.clear()
                    task = asyncio.create_task(
                        _run_write(message, last_write, prior_reads)
                    )
                    last_write = task
                inflight_all.add(task)
                task.add_done_callback(inflight_all.discard)
            elif isinstance(method, str) and method.startswith("catalog."):
                call_id = message.get("id")
                if call_id is None or call_id in seen_call_ids:
                    raise error_factory(
                        protocol_code, f"invalid or duplicate catalog id: {call_id!r}"
                    )
                seen_call_ids.add(call_id)
                await on_catalog(message, _send)
            elif method == "inspect":
                insp = message.get("params")
                if not isinstance(insp, dict):
                    raise error_factory(
                        protocol_code, "inspect params must be an object"
                    )
                on_inspect(insp)
            elif method is None and message.get("id") == rid:
                _validate_terminal_frame(message, error_factory, protocol_code)
                if inflight_all:
                    await asyncio.gather(*list(inflight_all), return_exceptions=True)
                if (fatal := get_fatal()) is not None:
                    raise fatal
                return message
            else:
                raise error_factory(
                    protocol_code, f"unexpected worker frame method={method!r}"
                )
        if (fatal := get_fatal()) is not None:
            raise fatal
        await session.process.wait()
        stderr = read_stderr_ring(session)
        raise error_factory(died_code, "worker exited before answering", stderr=stderr)
    finally:
        for task in list(inflight_all):
            task.cancel()
        if inflight_all:
            await asyncio.gather(*list(inflight_all), return_exceptions=True)


__all__ = [
    "WORKER_SCRIPT",
    "PtcCommandWrapper",
    "RunState",
    "WorkerSession",
    "request_abort",
    "scrubbed_worker_env",
    "spawn_worker",
    "talk_session",
    "terminate_session",
]
