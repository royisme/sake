"""Stream deadlines, terminal markers and cleanup, from guard to CLI."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import gc
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from sake.agent.loop import AgentLoop, LoopConfig, LoopResult, LoopStatus
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime import RuntimeConfig, RuntimeSession
from sake.agent.runtime.aux_metering import MeteredClient
from sake.provider.client import ProviderClient
from sake.provider.clients.anthropic import AnthropicProvider
from sake.provider.clients.google import GoogleProvider
from sake.provider.clients.openai import OpenAIProvider
from sake.provider.clients.openai_auto import OpenAIAutoClient
from sake.provider.clients.openai_responses import OpenAIResponsesProvider
from sake.provider.exceptions import (
    APIConnectionError,
    APIStatusError,
    ErrorClass,
    LlmError,
    TimeoutError,
)
from sake.provider.fallback import FallbackProviderClient, FallbackTarget
from sake.provider.streaming import close_stream, guard_idle
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamEvent

pytestmark = pytest.mark.asyncio

FIRST = 0.2
IDLE = 0.15


def _chat_ns(finish_reason: str | None = None, **delta: Any) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(delta=SimpleNamespace(**delta), finish_reason=finish_reason)
        ]
    )


class _Scripted:
    """Vendor stream replaying chunks; a float item is a pause in seconds."""

    def __init__(self, *items: Any, hang: bool = False) -> None:
        self._items = items
        self._hang = hang
        self.closed = 0

    async def __aiter__(self) -> AsyncIterator[Any]:
        for item in self._items:
            if isinstance(item, float):
                await asyncio.sleep(item)
            else:
                yield item
        if self._hang:
            await asyncio.Event().wait()

    async def close(self) -> None:
        self.closed += 1


def _opening(field: str, **payload: Any) -> SimpleNamespace:
    kinds = {
        "content_block": "content_block_start",
        "item": "response.output_item.added",
    }
    return SimpleNamespace(type=kinds[field], **{field: SimpleNamespace(**payload)})


def _part(kind: str, **payload: Any) -> SimpleNamespace:
    return SimpleNamespace(
        type=f"response.{kind}.added", part=SimpleNamespace(**payload)
    )


def _guard(stream: Any, *, first: float = FIRST, idle: float = IDLE) -> Any:
    return guard_idle(
        stream,
        first_budget=first,
        first_timeout=first,
        idle_timeout=idle,
    )


@pytest.mark.parametrize("field", ["stream_first_timeout", "stream_idle_timeout"])
@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), None, "x"])
async def test_config_rejects_invalid_stream_timeout(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        ProviderConfig.model_validate({field: value})


@pytest.mark.parametrize(
    "field", ["timeout", "stream_first_timeout", "stream_idle_timeout"]
)
@pytest.mark.parametrize(
    "value",
    [b"0", b"-1", b"NaN", Decimal("Infinity"), Decimal("-2"), Decimal(0)],
)
async def test_config_rejects_timeout_that_coerces_to_invalid(
    field: str, value: Any
) -> None:
    with pytest.raises(ValidationError):
        ProviderConfig.model_validate({field: value})


async def test_config_stream_timeout_defaults() -> None:
    config = ProviderConfig()
    assert (config.stream_first_timeout, config.stream_idle_timeout) == (180.0, 90.0)


@pytest.mark.parametrize(
    "heartbeat",
    [
        SimpleNamespace(choices=[]),
        _chat_ns(),
        _chat_ns(role="assistant", content=""),
        SimpleNamespace(candidates=[]),
        SimpleNamespace(type="ping"),
        SimpleNamespace(type="keepalive"),
        SimpleNamespace(type="response.created"),
        SimpleNamespace(type="response.queued"),
        SimpleNamespace(type="response.in_progress"),
        SimpleNamespace(type="message_start"),
        _opening("content_block", type="text", text=""),
        _opening("content_block", type="thinking", thinking="", signature=""),
        _opening("content_block", type="tool_use", name="read", input={}),
        _opening("item", type="reasoning", summary=[], encrypted_content="gAAAAA"),
        _part("content_part", type="output_text", text="", annotations=[]),
        _part("content_part", type="refusal", refusal=""),
        _part("reasoning_summary_part", type="summary_text", text=""),
        _opening("item", type="message", content=[]),
        _opening("item", type="function_call", name="read", arguments=""),
    ],
)
async def test_guard_heartbeats_do_not_extend_first_deadline(heartbeat: Any) -> None:
    stream = _Scripted(*[heartbeat, 0.03] * 50)

    async with asyncio.timeout(5):
        with pytest.raises(TimeoutError, match="stage=first_chunk") as info:
            async for _ in _guard(stream):
                pass

    assert info.value.error_class is ErrorClass.TRANSIENT
    assert stream.closed == 1


@pytest.mark.parametrize(
    "chunk",
    [
        _opening("content_block", type="redacted_thinking", data="opaque"),
        _opening("content_block", type="text", text="hi"),
        _opening("content_block", type="tool_use", input={"path": "a"}),
        _opening("item", type="function_call", arguments="{}"),
        _opening("item", type="reasoning", summary=["hm"]),
        _part("content_part", type="output_text", text="hi"),
        _part("content_part", type="refusal", refusal="no"),
        _part("reasoning_summary_part", type="summary_text", text="hm"),
        SimpleNamespace(type="response.output_item.done"),
        SimpleNamespace(type="response.reasoning_text.delta", delta="hm"),
    ],
)
async def test_guard_opening_event_with_payload_is_progress(chunk: Any) -> None:
    async with asyncio.timeout(5):
        with pytest.raises(TimeoutError, match="stage=idle"):
            async for _ in _guard(_Scripted(chunk, hang=True)):
                pass


@pytest.mark.parametrize(
    "delta",
    [
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="hm"),
        SimpleNamespace(
            type="content_block_delta",
            delta=SimpleNamespace(type="thinking_delta", thinking="hm"),
        ),
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="hm", thought=True)]
                    ),
                    finish_reason=None,
                )
            ]
        ),
    ],
    ids=["responses-summary", "anthropic-thinking", "google-thought"],
)
async def test_guard_reasoning_deltas_reset_idle_timer(delta: Any) -> None:
    # Each gap stays under the idle timeout; total elapsed exceeds it several
    # times over, so only per-delta resets keep the stream alive.
    stream = _Scripted(*[delta, 0.1] * 6)

    chunks = [chunk async for chunk in _guard(stream, first=5.0)]

    assert len(chunks) == 6


async def test_guard_reports_idle_stage_and_chunk_count() -> None:
    stream = _Scripted(_chat_ns(content="a"), _chat_ns(content="b"), hang=True)

    async with asyncio.timeout(5):
        with pytest.raises(
            TimeoutError, match=r"idle for 0\.15s \(stage=idle, chunks=2\)"
        ):
            async for _ in _guard(stream):
                pass


async def test_guard_slow_consumer_is_not_provider_silence() -> None:
    stream = _Scripted(*[_chat_ns(content="x")] * 3, _chat_ns("stop"))
    count = 0

    async for _ in _guard(stream, first=0.05, idle=0.05):
        count += 1
        await asyncio.sleep(0.1)

    assert count == 4


async def test_guard_empty_finish_reason_is_not_terminal() -> None:
    chunk = _chat_ns("", content="x")
    stream = _Scripted(chunk, 1.2, chunk, _chat_ns("stop"))

    async with asyncio.timeout(5):
        assert len([c async for c in _guard(stream, idle=3.0)]) == 3


async def test_guard_ends_cleanly_when_tail_hangs_after_terminal() -> None:
    stream = _Scripted(_chat_ns("stop", content="x"), hang=True)
    started = asyncio.get_running_loop().time()

    async with asyncio.timeout(5):
        assert len([c async for c in _guard(stream)]) == 1

    assert asyncio.get_running_loop().time() - started < 2
    assert stream.closed == 1


async def test_guard_reraises_timeout_that_is_not_its_own() -> None:
    async def _broken() -> AsyncIterator[Any]:
        raise builtins.TimeoutError("socket")
        yield

    with pytest.raises(builtins.TimeoutError, match="socket"):
        async for _ in _guard(_broken()):
            pass


async def test_close_stream_accepts_sync_close_and_hides_its_errors() -> None:
    closed: list[str] = []
    await close_stream(SimpleNamespace(close=lambda: closed.append("sync")))
    await close_stream(SimpleNamespace(close=lambda: 1 / 0))
    await close_stream(object())
    assert closed == ["sync"]


async def test_relay_closes_vendor_stream_abandoned_before_first_chunk() -> None:
    provider = OpenAIProvider(ProviderConfig(api_key="k", model="m"))
    stream = _Scripted(hang=True)
    relay = provider._relay_stream(stream, "m")

    assert (await anext(relay)).type == "stream_start"
    await relay.aclose()

    assert stream.closed >= 1


async def test_relay_pays_a_hung_close_once() -> None:
    class _HungClose(_Scripted):
        async def close(self) -> None:
            self.closed += 1
            await asyncio.Event().wait()

    provider = OpenAIProvider(ProviderConfig(api_key="k", model="m"))
    stream = _HungClose(_chat_ns("stop", content="x", tool_calls=None))
    started = asyncio.get_running_loop().time()

    events = [event.type async for event in provider._relay_stream(stream, "m")]

    assert events[-1] == "done"
    assert stream.closed == 1
    assert asyncio.get_running_loop().time() - started < 1.7


async def test_create_deadline_reports_open_stage() -> None:
    provider = OpenAIProvider(ProviderConfig(api_key="k", model="m"))
    deadline = asyncio.get_running_loop().time() + 0.05

    with pytest.raises(TimeoutError, match=r"after 0\.05s \(stage=open\)"):
        await provider._create(
            asyncio.Event().wait(), deadline=deadline, timeout_seconds=0.05
        )


async def test_create_propagates_outer_cancellation() -> None:
    provider = OpenAIProvider(ProviderConfig(api_key="k", model="m"))
    deadline = asyncio.get_running_loop().time() + 5
    task = asyncio.create_task(
        provider._create(asyncio.Event().wait(), deadline=deadline)
    )
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


class _Conn:
    """One accepted HTTP request, answered with chunked SSE."""

    def __init__(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._reader = reader
        self._writer = writer

    async def headers(self) -> None:
        self._writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        )
        await self._writer.drain()

    async def raw(self, text: str) -> None:
        data = text.encode()
        self._writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        await self._writer.drain()

    async def send(self, *events: dict[str, Any]) -> None:
        for event in events:
            name = f"event: {event['type']}\n" if "type" in event else ""
            await self.raw(f"{name}data: {json.dumps(event)}\n\n")

    async def end(self) -> None:
        self._writer.write(b"0\r\n\r\n")
        await self._writer.drain()

    async def hang(self) -> None:
        """Stay silent until the client drops the connection."""
        await self._reader.read()


Script = Callable[[_Conn], Awaitable[None]]


class _SseServer:
    def __init__(self) -> None:
        self.port = 0
        self.requests = 0
        self.bodies: list[bytes] = []
        self.active = 0
        self.scripts: list[Script] = []

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.active += 1
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
            length = head.partition("content-length:")[2].split("\r\n")[0]
            self.bodies.append(await reader.readexactly(int(length or 0)))
            script = self.scripts[min(self.requests, len(self.scripts) - 1)]
            self.requests += 1
            await script(_Conn(reader, writer))
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            self.active -= 1
            writer.close()

    async def assert_no_leaks(self) -> None:
        async with asyncio.timeout(2):
            while self.active:
                await asyncio.sleep(0.01)


_warmed_up = False


async def _warm_up_sdks(sse: _SseServer) -> None:
    """Send one untimed request per SDK, once per test process.

    The first request builds the SDK's models, which can take longer than the
    timeouts under test.
    """
    global _warmed_up
    if _warmed_up:
        return
    for vendor in _VENDORS:
        sse.scripts = [_reply(vendor)]
        _, error = await _collect(_provider(vendor, sse, first=30, idle=30))
        assert error is None
    sse.scripts = []
    sse.requests = 0
    sse.bodies.clear()
    _warmed_up = True


@pytest.fixture
async def sse(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_SseServer]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    state = _SseServer()
    server = await asyncio.start_server(state.handle, "127.0.0.1", 0)
    state.port = server.sockets[0].getsockname()[1]
    await _warm_up_sdks(state)
    yield state
    server.close()


def _chat(finish_reason: str | None = None, **delta: Any) -> dict[str, Any]:
    return {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


_CHAT_USAGE = {
    **_chat(),
    "choices": [],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


def _response_event(kind: str, text: str | None = None) -> dict[str, Any]:
    output = [
        {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
    ]
    return {
        "type": f"response.{kind}",
        "sequence_number": 0,
        "response": {
            "id": "r",
            "object": "response",
            "created_at": 0,
            "model": "m",
            "status": "completed" if text else "in_progress",
            "output": output if text else [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        },
    }


def _gemini(text: str, **candidate: Any) -> dict[str, Any]:
    content = {"role": "model", "parts": [{"text": text}]}
    return {"candidates": [{"index": 0, "content": content, **candidate}]}


_PROVIDERS: dict[str, tuple[type[ProviderClient], str]] = {
    "chat": (OpenAIProvider, "/v1"),
    "responses": (OpenAIResponsesProvider, "/v1"),
    "anthropic": (AnthropicProvider, ""),
    "google": (GoogleProvider, ""),
}
_VENDORS = list(_PROVIDERS)
_TEXT: dict[str, list[dict[str, Any]]] = {
    "chat": [_chat(content="hello")],
    "responses": [
        _response_event("created"),
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello",
        },
    ],
    "anthropic": [
        {
            "type": "message_start",
            "message": {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hello"},
        },
    ],
    "google": [_gemini("hello")],
}
_FINISH: dict[str, list[dict[str, Any]]] = {
    "chat": [_chat("stop")],
    "responses": [_response_event("completed", "hello")],
    "anthropic": [
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ],
    "google": [_gemini("", finishReason="STOP")],
}


def _provider(
    vendor: str, sse: _SseServer, *, first: float = 5.0, idle: float = 0.3
) -> ProviderClient:
    cls, path = _PROVIDERS[vendor]
    config = ProviderConfig(
        provider=vendor,
        model="m",
        api_key="test-key",
        base_url=f"http://127.0.0.1:{sse.port}{path}",
        stream_first_timeout=first,
        stream_idle_timeout=idle,
    )
    return cls(config).with_no_sdk_retries()


async def _collect(
    provider: ProviderClient, *, consumer_delay: float = 0.0
) -> tuple[list[StreamEvent], LlmError | None]:
    events: list[StreamEvent] = []
    try:
        async with asyncio.timeout(30):
            async for event in provider.stream_simple("hi"):
                if event.type == "error":
                    assert event.error is not None
                    return events, event.error.to_exception()
                events.append(event)
                await asyncio.sleep(consumer_delay)
    except LlmError as exc:
        return events, exc
    return events, None


def _final_text(events: list[StreamEvent]) -> str | None:
    assert events[-1].type == "done"
    assert events[-1].response is not None
    return events[-1].response.choices[0].message.content


def _reply(vendor: str) -> Script:
    async def script(conn: _Conn) -> None:
        await conn.headers()
        await conn.send(*_TEXT[vendor], *_FINISH[vendor])
        await conn.end()

    return script


def _stall_after(*events: dict[str, Any]) -> Script:
    async def script(conn: _Conn) -> None:
        await conn.headers()
        await conn.send(*events)
        await conn.hang()

    return script


def _assert_timeout(error: LlmError | None, stage: str) -> None:
    assert isinstance(error, TimeoutError)
    assert error.error_class is ErrorClass.TRANSIENT
    assert f"stage={stage}" in str(error)


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_stall_before_headers_expires(vendor: str, sse: _SseServer) -> None:
    sse.scripts = [_Conn.hang]

    _, error = await _collect(_provider(vendor, sse, first=0.3))

    # google-genai sends its request on first iteration, after the open returns.
    _assert_timeout(error, "first_chunk" if vendor == "google" else "open")
    await sse.assert_no_leaks()


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_silence_after_headers_expires(vendor: str, sse: _SseServer) -> None:
    sse.scripts = [_stall_after()]

    _, error = await _collect(_provider(vendor, sse, first=0.3))

    _assert_timeout(error, "first_chunk")
    await sse.assert_no_leaks()


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_stall_after_text_expires_as_idle(
    vendor: str, sse: _SseServer
) -> None:
    sse.scripts = [_stall_after(*_TEXT[vendor])]

    events, error = await _collect(_provider(vendor, sse))

    _assert_timeout(error, "idle")
    assert "hello" in [event.delta for event in events]
    await sse.assert_no_leaks()


@pytest.mark.parametrize(
    ("vendor", "heartbeat"),
    [
        ("chat", ": keep-alive\n\n"),
        ("chat", {**_chat(), "choices": []}),
        ("chat", _chat()),
        ("chat", _chat(role="assistant")),
        ("anthropic", ": keep-alive\n\n"),
        ("anthropic", {"type": "ping"}),
    ],
)
async def test_wire_heartbeats_do_not_keep_stream_alive(
    vendor: str, heartbeat: Any, sse: _SseServer
) -> None:
    async def script(conn: _Conn) -> None:
        await conn.headers()
        while True:
            if isinstance(heartbeat, str):
                await conn.raw(heartbeat)
            else:
                await conn.send(heartbeat)
            await asyncio.sleep(0.03)

    sse.scripts = [script]

    _, error = await _collect(_provider(vendor, sse, first=0.3))

    _assert_timeout(error, "first_chunk")
    await sse.assert_no_leaks()


async def test_wire_headers_and_first_chunk_share_one_budget(sse: _SseServer) -> None:
    async def script(conn: _Conn) -> None:
        await asyncio.sleep(0.25)
        await conn.headers()
        await asyncio.sleep(0.25)
        await conn.send(*_TEXT["chat"], *_FINISH["chat"])

    sse.scripts = [script]

    _, error = await _collect(_provider("chat", sse, first=0.4))

    _assert_timeout(error, "first_chunk")


_OPAQUE_REASONING = _chat(reasoning_details=[{"type": "encrypted", "data": "x"}])
_UNHANDLED_REASONING = {
    "type": "response.reasoning_text.delta",
    "sequence_number": 1,
    "item_id": "rs",
    "output_index": 0,
    "content_index": 0,
    "delta": "hm",
}


@pytest.mark.parametrize(
    ("vendor", "progress"),
    [
        ("chat", _chat(content="x")),
        ("chat", _OPAQUE_REASONING),
        ("responses", _UNHANDLED_REASONING),
    ],
    ids=["text", "opaque-reasoning", "unhandled-reasoning"],
)
async def test_wire_steady_progress_outlives_idle_timeout(
    vendor: str, progress: dict[str, Any], sse: _SseServer
) -> None:
    async def script(conn: _Conn) -> None:
        await conn.headers()
        for _ in range(10):
            await conn.send(progress)
            await asyncio.sleep(0.1)
        await conn.send(*_TEXT[vendor], *_FINISH[vendor])
        await conn.end()

    sse.scripts = [script]

    events, error = await _collect(_provider(vendor, sse))

    assert error is None
    assert (_final_text(events) or "").endswith("hello")


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_slow_consumer_completes(vendor: str, sse: _SseServer) -> None:
    sse.scripts = [_reply(vendor)]

    provider = _provider(vendor, sse, first=5, idle=0.1)
    events, error = await _collect(provider, consumer_delay=0.2)

    assert error is None
    assert _final_text(events) == "hello"
    await sse.assert_no_leaks()


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_hung_tail_after_terminal_keeps_reply(
    vendor: str, sse: _SseServer
) -> None:
    sse.scripts = [_stall_after(*_TEXT[vendor], *_FINISH[vendor])]
    loop = asyncio.get_running_loop()
    started = loop.time()

    events, error = await _collect(_provider(vendor, sse))

    assert error is None
    assert _final_text(events) == "hello"
    assert loop.time() - started < 2
    await sse.assert_no_leaks()


async def test_wire_chat_usage_after_finish_reason_is_kept(sse: _SseServer) -> None:
    async def script(conn: _Conn) -> None:
        await conn.headers()
        await conn.send(*_TEXT["chat"], *_FINISH["chat"])
        await asyncio.sleep(0.3)
        await conn.send(_CHAT_USAGE)
        await conn.hang()

    sse.scripts = [script]

    events, error = await _collect(_provider("chat", sse, idle=0.1))

    assert error is None
    assert events[-1].response is not None
    assert events[-1].response.usage is not None
    assert events[-1].response.usage.total_tokens == 5


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_clean_eof_without_terminal_marker_is_an_error(
    vendor: str, sse: _SseServer
) -> None:
    async def script(conn: _Conn) -> None:
        await conn.headers()
        await conn.send(*_TEXT[vendor])
        await conn.end()

    sse.scripts = [script]

    events, error = await _collect(_provider(vendor, sse))

    assert isinstance(error, APIConnectionError)
    assert error.error_class is ErrorClass.TRANSIENT
    assert "done" not in [event.type for event in events]


async def _run_loop(provider: ProviderClient, runtime: RuntimeSession) -> LoopResult:
    retry = RetryConfig(max_attempts=2, base_delay_seconds=0, jitter_seconds=0)
    config = LoopConfig(stream=True, provider_retry=retry)
    async with asyncio.timeout(5):
        return await AgentLoop(provider, runtime, config, model="m").run()


def _event_data(runtime: RuntimeSession, kind: str) -> list[dict[str, Any]]:
    return [
        entry.payload["data"]
        for entry in runtime.tape.entries
        if entry.payload.get("type") == kind
    ]


@pytest.fixture
async def runtime(tmp_path: Path) -> RuntimeSession:
    session = RuntimeSession(RuntimeConfig(workspace=tmp_path))
    await session.append_user("hi")
    return session


async def test_wire_loop_retries_stalled_attempt(
    sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [_stall_after(), _reply("chat")]

    result = await _run_loop(_provider("chat", sse, first=0.3), runtime)

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text == "hello"
    [retry] = _event_data(runtime, "loop.provider_retry")
    assert "stage=first_chunk" in retry["message"]
    await sse.assert_no_leaks()


async def test_wire_loop_reports_provider_error_when_every_attempt_stalls(
    sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [_stall_after()]

    result = await _run_loop(_provider("chat", sse, first=0.3), runtime)

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.error_type == "TimeoutError"
    assert sse.requests == 2
    await sse.assert_no_leaks()


async def test_wire_loop_cancel_during_stall_records_progress(
    sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [_stall_after(_chat(reasoning_content="hm"))]
    provider = _provider("chat", sse, first=5, idle=5)
    thinking = asyncio.Event()

    async def on_stream(event: StreamEvent) -> None:
        if event.type == "reasoning":
            thinking.set()

    runtime.bus.subscribe(on_stream, event_type=StreamEvent)
    task = asyncio.create_task(_run_loop(provider, runtime))
    async with asyncio.timeout(5):
        await thinking.wait()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert _event_data(runtime, "loop.provider_interrupted") == [
        {"attempt": 1, "visible": True, "committed": False, "events": 4}
    ]
    assert _event_data(runtime, "loop.provider_retry") == []
    assert sse.requests == 1
    await sse.assert_no_leaks()


_TOOL_START = _chat(
    tool_calls=[
        {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "read", "arguments": '{"pa'},
        }
    ]
)


async def test_wire_loop_retries_partial_deltas_without_committing_failed_output(
    sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [
        _stall_after(
            _chat(reasoning_content="hm"), _chat(content="partial"), _TOOL_START
        ),
        _reply("chat"),
    ]
    events: list[StreamEvent] = []
    runtime.bus.subscribe(events.append, event_type=StreamEvent)

    result = await _run_loop(_provider("chat", sse), runtime)

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text == "hello"
    assert sse.requests == 2
    assert sse.bodies[0] == sse.bodies[1]
    assert {event.type for event in events} >= {"reasoning", "text", "tool_call_delta"}
    assert not any(event.type == "error" for event in events)
    [retry] = _event_data(runtime, "loop.provider_retry")
    assert "stage=idle" in retry["message"]
    [assistant] = [e for e in runtime.tape.entries if e.kind_value == "assistant"]
    assert assistant.payload["message"]["content"] == "hello"
    assert not any(e.kind_value == "tool_result" for e in runtime.tape.entries)
    assert [(m.role, m.content) for m in runtime.tape.provider_messages()] == [
        ("user", "hi"),
        ("assistant", "hello"),
    ]
    await sse.assert_no_leaks()


@pytest.mark.parametrize(
    ("chunk", "recovers"),
    [
        (_chat(reasoning_content="hm"), True),
        (_chat(content="partial"), False),
        (_TOOL_START, False),
    ],
    ids=["thinking", "text", "tool_call"],
)
async def test_wire_fallback_switches_only_before_committed_output(
    chunk: dict[str, Any], recovers: bool, sse: _SseServer
) -> None:
    sse.scripts = [_stall_after(chunk), _reply("chat")]
    client = FallbackProviderClient(
        [
            (FallbackTarget(name=name, model="m"), _provider("chat", sse))
            for name in ("a", "b")
        ]
    )

    events, error = await _collect(client)

    if recovers:
        assert error is None
        assert _final_text(events) == "hello"
    else:
        _assert_timeout(error, "idle")
    assert sse.requests == (2 if recovers else 1)
    await sse.assert_no_leaks()


def _script(
    *steps: dict[str, Any] | float, tail: Callable[[_Conn], Awaitable[None]] = _Conn.end
) -> Script:
    async def script(conn: _Conn) -> None:
        await conn.headers()
        for step in steps:
            if isinstance(step, float):
                await asyncio.sleep(step)
            else:
                await conn.send(step)
        await tail(conn)

    return script


async def _drop(conn: _Conn) -> None:
    """Return without the chunked terminator, so the socket closes mid-body."""


_LIFECYCLE: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    "responses": (
        [
            _response_event("created"),
            _response_event("in_progress"),
            {
                "type": "response.output_item.added",
                "sequence_number": 2,
                "output_index": 0,
                "item": {
                    "id": "rs",
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": "gAAAAA",
                },
            },
            {
                "type": "response.reasoning_summary_part.added",
                "sequence_number": 2,
                "item_id": "rs",
                "output_index": 0,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": ""},
            },
            {
                "type": "response.content_part.added",
                "sequence_number": 2,
                "item_id": "msg",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        ],
        {"type": "keepalive", "sequence_number": 3},
    ),
    "anthropic": (_TEXT["anthropic"][:2], {"type": "ping"}),
}


def _silent_reasoning(vendor: str) -> Script:
    opening, heartbeat = _LIFECYCLE[vendor]
    silence: list[Any] = [0.1, heartbeat] * 4
    return _script(*opening, *silence, _TEXT[vendor][-1], *_FINISH[vendor])


@pytest.mark.parametrize("vendor", list(_LIFECYCLE))
async def test_wire_lifecycle_events_leave_first_budget_running(
    vendor: str, sse: _SseServer
) -> None:
    sse.scripts = [_silent_reasoning(vendor)]

    events, error = await _collect(_provider(vendor, sse, first=3.0, idle=0.2))

    assert error is None
    assert _final_text(events) == "hello"


async def test_wire_loop_through_auto_client_survives_silent_reasoning(
    sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [_silent_reasoning("responses")]
    config = _provider("responses", sse, first=3.0, idle=0.2).config

    result = await _run_loop(OpenAIAutoClient(config), runtime)

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text == "hello"
    assert sse.requests == 1


def _stop_delta(reason: str | None, output_tokens: int = 1) -> dict[str, Any]:
    return {
        "type": "message_delta",
        "delta": {"stop_reason": reason, "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    }


async def test_wire_anthropic_empty_stop_reason_rejects_truncated_tool_call(
    sse: _SseServer,
) -> None:
    tool = {"type": "tool_use", "id": "call_1", "name": "read", "input": {}}
    partial = {"type": "input_json_delta", "partial_json": '{"pa'}
    sse.scripts = [
        _script(
            _TEXT["anthropic"][0],
            {"type": "content_block_start", "index": 0, "content_block": tool},
            {"type": "content_block_delta", "index": 0, "delta": partial},
            _stop_delta(""),
        )
    ]

    events, error = await _collect(_provider("anthropic", sse))

    assert isinstance(error, APIConnectionError)
    assert error.error_class is ErrorClass.TRANSIENT
    assert "done" not in [event.type for event in events]


async def test_wire_anthropic_stop_reason_alone_is_terminal(sse: _SseServer) -> None:
    sse.scripts = [_stall_after(*_TEXT["anthropic"], _stop_delta("end_turn"))]

    events, error = await _collect(_provider("anthropic", sse))

    assert error is None
    assert _final_text(events) == "hello"


async def test_wire_anthropic_usage_delta_keeps_earlier_stop_reason(
    sse: _SseServer,
) -> None:
    sse.scripts = [
        _script(*_TEXT["anthropic"], _stop_delta("max_tokens"), _stop_delta(None, 7))
    ]

    events, error = await _collect(_provider("anthropic", sse))

    assert error is None
    response = events[-1].response
    assert response is not None
    assert response.choices[0].finish_reason == "length"
    assert response.usage is not None
    assert response.usage.completion_tokens == 7


@pytest.mark.parametrize(
    ("message", "error_class", "requests"),
    [
        ("insufficient_quota", ErrorClass.QUOTA, 1),
        ("maximum context length exceeded", ErrorClass.CONTEXT, 1),
        ("try again", ErrorClass.TRANSIENT, 2),
    ],
)
async def test_wire_responses_failure_class_controls_retry_after_partial_output(
    message: str,
    error_class: ErrorClass,
    requests: int,
    sse: _SseServer,
    runtime: RuntimeSession,
) -> None:
    failed = _response_event("failed")
    failed["response"] |= {
        "status": "failed",
        "error": {"code": "server_error", "message": message},
    }
    sse.scripts = [_script(*_TEXT["responses"], failed)]
    provider = _provider("responses", sse)

    events, error = await _collect(provider)
    assert any(event.type == "text" for event in events)
    assert error is not None
    assert error.error_class is error_class

    sse.requests = 0
    result = await _run_loop(provider, runtime)
    assert result.status is LoopStatus.PROVIDER_ERROR
    assert sse.requests == requests
    assert len(_event_data(runtime, "loop.provider_retry")) == requests - 1
    assert not any(e.kind_value == "assistant" for e in runtime.tape.entries)


_UNSPECIFIED = [
    _gemini("first ", finishReason="FINISH_REASON_UNSPECIFIED"),
    {"promptFeedback": {"blockReason": "BLOCKED_REASON_UNSPECIFIED"}},
]


@pytest.mark.parametrize("placeholder", _UNSPECIFIED, ids=["finish", "block"])
async def test_wire_google_unspecified_reason_does_not_end_stream(
    placeholder: dict[str, Any], sse: _SseServer
) -> None:
    sse.scripts = [_script(placeholder, 1.3, *_TEXT["google"], *_FINISH["google"])]

    events, error = await _collect(_provider("google", sse, first=3, idle=3))

    assert error is None
    assert (_final_text(events) or "").endswith("hello")


@pytest.mark.filterwarnings("ignore:.*is not a valid FinishReason")
@pytest.mark.parametrize(
    "chunk",
    [*_UNSPECIFIED, _gemini("hi", finishReason="")],
    ids=["finish", "block", "empty"],
)
async def test_wire_google_placeholder_reason_before_eof_is_truncation(
    chunk: dict[str, Any], sse: _SseServer
) -> None:
    sse.scripts = [_script(chunk)]

    _, error = await _collect(_provider("google", sse))

    assert isinstance(error, APIConnectionError)
    assert error.error_class is ErrorClass.TRANSIENT


async def test_wire_google_sse_error_is_a_normalized_transient_status(
    sse: _SseServer,
) -> None:
    body = {"code": 503, "message": "unavailable", "status": "UNAVAILABLE"}
    sse.scripts = [_script({"error": body})]

    _, error = await _collect(_provider("google", sse))

    assert isinstance(error, APIStatusError)
    assert error.status_code == 503
    assert error.error_class is ErrorClass.TRANSIENT


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_connection_drop_after_terminal_keeps_reply(
    vendor: str, sse: _SseServer
) -> None:
    sse.scripts = [_script(*_TEXT[vendor], *_FINISH[vendor], tail=_drop)]

    events, error = await _collect(_provider(vendor, sse))

    assert error is None
    assert _final_text(events) == "hello"


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_connection_drop_before_terminal_is_an_error(
    vendor: str, sse: _SseServer
) -> None:
    sse.scripts = [_script(*_TEXT[vendor], tail=_drop)]

    _, error = await _collect(_provider(vendor, sse))

    assert isinstance(error, APIConnectionError)


@pytest.mark.parametrize(
    ("vendor", "late"),
    [
        ("chat", _chat("length", content=" more")),
        ("google", _gemini(" more", finishReason="MAX_TOKENS")),
        ("anthropic", {**_TEXT["anthropic"][2], "index": 1}),
    ],
)
async def test_wire_reply_is_frozen_after_terminal_marker(
    vendor: str, late: dict[str, Any], sse: _SseServer
) -> None:
    sse.scripts = [_script(*_TEXT[vendor], *_FINISH[vendor], late)]

    events, error = await _collect(_provider(vendor, sse))

    assert error is None
    assert _final_text(events) == "hello"
    assert events[-1].response is not None
    assert events[-1].response.choices[0].finish_reason == "stop"


async def test_wire_text_sharing_the_terminal_chunk_is_kept(sse: _SseServer) -> None:
    sse.scripts = [_script(_chat("stop", content="hello"), _CHAT_USAGE)]

    events, error = await _collect(_provider("chat", sse))

    assert error is None
    assert _final_text(events) == "hello"
    assert events[-1].response is not None
    assert events[-1].response.usage is not None


async def test_wire_google_block_is_not_overwritten_and_keeps_usage(
    sse: _SseServer,
) -> None:
    usage = {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}
    sse.scripts = [
        _script(
            {"promptFeedback": {"blockReason": "SAFETY"}},
            {**_gemini("extra", finishReason="STOP"), "usageMetadata": usage},
        )
    ]

    events, error = await _collect(_provider("google", sse))

    assert error is None
    assert not _final_text(events)
    response = events[-1].response
    assert response is not None
    assert response.choices[0].finish_reason == "content_filter"
    assert response.usage is not None
    assert response.usage.total_tokens == 5


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_consumer_pause_after_start_keeps_first_budget(
    vendor: str, sse: _SseServer
) -> None:
    # google-genai sends its request on the first read, after the pause.
    delay = 0.0 if vendor == "google" else 1.0
    sse.scripts = [_script(delay, *_TEXT[vendor], *_FINISH[vendor])]
    events: list[StreamEvent] = []

    async with asyncio.timeout(5):
        async for event in _provider(vendor, sse, first=0.5).stream_simple("hi"):
            events.append(event)
            if event.type == "stream_start":
                await asyncio.sleep(0.9)

    assert _final_text(events) == "hello"


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_wire_early_close_releases_connection_without_gc(
    vendor: str, sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [_stall_after(*_TEXT[vendor])]
    provider = _provider(vendor, sse, first=5, idle=5)
    fallback = FallbackProviderClient([(FallbackTarget(name="a", model="m"), provider)])
    client = MeteredClient(
        fallback, runtime.tape, source="subagent", caller="test", provider=vendor
    )
    stream = client.stream_chat_completion([{"role": "user", "content": "hi"}])

    gc.disable()
    try:
        async with asyncio.timeout(5):
            async for event in stream:
                if event.type == "text":
                    break
            await stream.aclose()
        await sse.assert_no_leaks()
    finally:
        gc.enable()

    sse.scripts = [_reply(vendor)]
    _, error = await _collect(provider)
    assert error is None


async def test_wire_retry_event_redacts_vendor_message(
    sse: _SseServer, runtime: RuntimeSession
) -> None:
    secret = "Bearer sk-secret-token-12345"
    message = f"busy (stage=idle, chunks=2) {secret} {'x' * 300}"
    body = {"error": {"type": "server_error", "message": message}}
    sse.scripts = [_script(body), _reply("chat")]

    result = await _run_loop(_provider("chat", sse), runtime)

    assert result.status is LoopStatus.COMPLETED
    [retry] = _event_data(runtime, "loop.provider_retry")
    assert "stage=idle, chunks=2" in retry["message"]
    assert "sk-secret" not in retry["message"]
    assert len(retry["message"]) == 200


async def test_wire_cancel_while_delivering_done_is_not_an_interruption(
    sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [_reply("chat")]
    delivering = asyncio.Event()

    async def on_stream(event: StreamEvent) -> None:
        if event.type == "done":
            delivering.set()
            await asyncio.Event().wait()

    runtime.bus.subscribe(on_stream, event_type=StreamEvent)
    task = asyncio.create_task(_run_loop(_provider("chat", sse), runtime))
    async with asyncio.timeout(5):
        await delivering.wait()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        assert (await task).status is LoopStatus.CANCELLED

    assert _event_data(runtime, "loop.provider_interrupted") == []


async def test_guard_consumer_pause_on_heartbeat_keeps_first_budget() -> None:
    opening = _opening("content_block", type="text", text="")
    stream = _Scripted(opening, 0.05, _chat_ns("stop", content="x"))
    count = 0

    async for _ in _guard(stream):
        count += 1
        await asyncio.sleep(FIRST + 0.1)

    assert count == 2


async def test_wire_consumer_pause_on_empty_block_keeps_first_budget(
    sse: _SseServer,
) -> None:
    resumed = asyncio.Event()

    async def script(conn: _Conn) -> None:
        await conn.headers()
        await conn.send(*_TEXT["anthropic"][:2])
        await resumed.wait()
        await asyncio.sleep(0.05)
        await conn.send(_TEXT["anthropic"][2], *_FINISH["anthropic"])
        await conn.end()

    sse.scripts = [script]
    events: list[StreamEvent] = []

    async with asyncio.timeout(5):
        async for event in _provider("anthropic", sse, first=0.3).stream_simple("hi"):
            events.append(event)
            if event.type == "text_start":
                await asyncio.sleep(0.5)
                resumed.set()

    assert _final_text(events) == "hello"


_LATE_TOOL: list[dict[str, Any]] = [
    {**_TEXT["anthropic"][2], "delta": {"type": "text_delta", "text": " LATE"}},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "tool_use", "id": "t", "name": "read", "input": {}},
    },
    {"type": "content_block_stop", "index": 1},
]


@pytest.mark.parametrize(
    "marker", [_stop_delta("end_turn"), {"type": "message_stop"}], ids=["delta", "stop"]
)
async def test_wire_anthropic_freezes_at_first_terminal_marker(
    marker: dict[str, Any], sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [
        _script(
            *_TEXT["anthropic"],
            marker,
            *_LATE_TOOL,
            _stop_delta("max_tokens", 7),
            {"type": "message_stop"},
        )
    ]
    provider = _provider("anthropic", sse)

    events, error = await _collect(provider)

    assert error is None
    assert _final_text(events) == "hello"
    response = events[-1].response
    assert response is not None
    assert response.choices[0].finish_reason == "stop"
    assert not response.choices[0].message.tool_calls
    assert response.usage is not None
    assert response.usage.completion_tokens == 7

    sse.requests = 0
    result = await _run_loop(provider, runtime)
    assert result.status is LoopStatus.COMPLETED
    assert [step.tool_call_count for step in result.steps] == [0]
    assert sse.requests == 1


async def test_wire_cancel_while_delivering_final_error_is_not_an_interruption(
    sse: _SseServer, runtime: RuntimeSession
) -> None:
    sse.scripts = [_script(*_TEXT["chat"])]
    delivering = asyncio.Event()

    async def on_stream(event: StreamEvent) -> None:
        if event.type == "error":
            delivering.set()
            await asyncio.Event().wait()

    runtime.bus.subscribe(on_stream, event_type=StreamEvent)
    task = asyncio.create_task(_run_loop(_provider("chat", sse), runtime))
    async with asyncio.timeout(5):
        await delivering.wait()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        assert (await task).status is LoopStatus.CANCELLED

    assert _event_data(runtime, "loop.provider_interrupted") == []
