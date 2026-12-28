"""Mid-turn compaction, the refill guard, and the summary-request overflow retry."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sake.agent.loop import LoopConfig, LoopStatus
from sake.agent.runtime.compaction.llm import LLMCompactor
from sake.agent.runtime.tape import InMemoryTape, TapeEntry, TapeEntryKind
from sake.agent.runtime.tokens import estimate_text_tokens
from sake.agent.runtime.types import CompactPolicy
from sake.app.build import build_app_runtime
from sake.provider.exceptions import AuthError, ContextLengthError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore

USER_TEXT = "work through the task"


def _usage(prompt_tokens: int | None) -> CompletionUsage | None:
    if prompt_tokens is None:
        return None
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=1,
        total_tokens=prompt_tokens + 1,
    )


def _response(content: str, prompt_tokens: int | None = None) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            )
        ],
        usage=_usage(prompt_tokens),
    )


def _tool_step(
    index: int, pad: int = 800, prompt_tokens: int | None = None
) -> CompletionResponse:
    call = ChatCompletionMessageToolCall(
        id=f"call_{index}",
        type="function",
        function=Function(
            name="read",
            arguments=json.dumps({"path": "f.txt", "start_line": index + 1}),
        ),
    )
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT, content="x" * pad, tool_calls=[call]
                ),
            )
        ],
        usage=_usage(prompt_tokens),
    )


def _read_step(
    index: int, path: str, prompt_tokens: int | None = None
) -> CompletionResponse:
    call = ChatCompletionMessageToolCall(
        id=f"call_{index}",
        type="function",
        function=Function(name="read", arguments=json.dumps({"path": path})),
    )
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(role=Role.ASSISTANT, content="", tool_calls=[call]),
            )
        ],
        usage=_usage(prompt_tokens),
    )


def _write_big_and_small_files(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text(
        "\n".join(f"{i:04d} " + "A" * 95 for i in range(200))
    )
    (tmp_path / "small.txt").write_text(
        "\n".join(f"{i:04d} " + "B" * 95 for i in range(40))
    )


def _is_summary(messages: list[MessageInput]) -> bool:
    return any("compress prior conversation" in str(m.content or "") for m in messages)


class ScriptedProvider:
    """Normal requests pop `script`; summary requests pop `summaries`."""

    def __init__(
        self,
        script: list[CompletionResponse | Exception],
        *,
        summaries: list[str] | None = None,
        summary_error: BaseException | None = None,
        on_call: Callable[[int], None] | None = None,
    ) -> None:
        self.script = list(script)
        self.summaries = list(summaries or [])
        self.summary_error = summary_error
        self.on_call = on_call
        self.normal: list[list[MessageInput]] = []
        self.summary_calls: list[list[MessageInput]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        if _is_summary(messages):
            self.summary_calls.append(list(messages))
            if self.summary_error is not None:
                raise self.summary_error
            return _response(self.summaries.pop(0) if self.summaries else "SUMMARY")
        self.normal.append(list(messages))
        if self.on_call is not None:
            self.on_call(len(self.normal))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    stream_chat_completion = create_chat_completion

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


class Window:
    """Controls the context window the harness sees (threshold = 90% of it)."""

    def __init__(self, runtime: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.runtime = runtime
        self.base = runtime.estimate_context_tokens()
        self.value = 10**9
        monkeypatch.setattr(runtime, "_context_window", lambda: self.value)

    def fit(self, headroom: int, fraction: float = 0.9) -> None:
        self.value = math.ceil((self.base + headroom) / fraction)


def _runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: Any,
) -> Any:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "f.txt").write_text("\n".join(f"line {i}" for i in range(40)))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.loop_config = LoopConfig(stream=False)
    runtime.session.config.compact_policy.reserve_tokens = 0
    return runtime


def _events(runtime: Any, name: str) -> list[dict[str, Any]]:
    return [
        e.payload["data"]
        for e in runtime.session.tape.entries
        if e.kind == TapeEntryKind.EVENT and e.payload.get("type") == name
    ]


def _compactions(runtime: Any) -> list[TapeEntry]:
    return [
        e for e in runtime.session.tape.entries if e.kind == TapeEntryKind.COMPACTION
    ]


def _roles(messages: list[MessageInput]) -> list[Role]:
    return [m.role for m in messages]  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_single_user_turn_compacts_mid_turn_into_one_user_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [*(_tool_step(i) for i in range(5)), _response("done")],
        summaries=["SUMMARY"],
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    Window(runtime, monkeypatch).fit(900)

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text.endswith("done")
    assert len(provider.summary_calls) == 1
    (event,) = _events(runtime, "context.mid_turn_compact")
    assert event["turn"] == 4
    assert set(event) == {"turn", "estimate_tokens", "threshold", "result"}
    request = provider.normal[3]
    assert _roles(request) == [Role.SYSTEM, Role.USER]
    assert USER_TEXT in str(request[1].content)
    assert "SUMMARY" in str(request[1].content)


@pytest.mark.asyncio
async def test_prune_prevents_mid_turn_compaction_despite_the_usage_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [
            _read_step(0, "big.txt", prompt_tokens=3_400),
            _read_step(1, "small.txt", prompt_tokens=8_400),
            _response("done", prompt_tokens=4_500),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    runtime.model = "claude-sonnet-4-5"
    _write_big_and_small_files(tmp_path)
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=500,
        prune_minimum_tokens=500,
        reserve_tokens=0,
    )
    window = Window(runtime, monkeypatch)
    window.value = 10_000

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    (pruned,) = _events(runtime, "tool_output_pruned")
    assert pruned["pruned_tokens"] >= 1_000
    assert _events(runtime, "context.mid_turn_compact") == []
    assert provider.summary_calls == []


@pytest.mark.asyncio
async def test_mid_turn_prune_runs_when_only_the_reserve_crosses_the_trigger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [
            _read_step(0, "big.txt"),
            _read_step(1, "small.txt"),
            _response("done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    _write_big_and_small_files(tmp_path)
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=500,
        prune_minimum_tokens=500,
        reserve_tokens=8_000,
    )
    window = Window(runtime, monkeypatch)
    # 8k reserve, ~7k of file output, and little else above the base prompt.
    window.value = window.base + 15_500

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    (pruned,) = _events(runtime, "tool_output_pruned")
    assert pruned["pruned_tokens"] >= 1_000
    assert _events(runtime, "context.mid_turn_compact") == []
    assert provider.summary_calls == []


@pytest.mark.asyncio
async def test_steering_after_mid_turn_compaction_reaches_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder: dict[str, Any] = {}

    def on_call(count: int) -> None:
        if count == 2:
            holder["window"].fit(300)
            holder["runtime"].steer("also check bar")

    provider = ScriptedProvider(
        [_tool_step(0), _tool_step(1), _response("done")], on_call=on_call
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    holder.update(runtime=runtime, window=Window(runtime, monkeypatch))

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    request = provider.normal[2]
    assert _roles(request) == [Role.SYSTEM, Role.USER, Role.USER]
    assert USER_TEXT in str(request[1].content)
    assert request[2].content == "also check bar"


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[list[TapeEntry], str | None]] = []

    async def summarize(
        self, entries: list[TapeEntry], *, previous_summary: str | None
    ) -> str:
        self.calls.append((entries, previous_summary))
        return f"S{len(self.calls)}"


@pytest.mark.asyncio
async def test_second_compaction_keeps_user_messages_once_and_feeds_bare_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [_tool_step(0), _tool_step(1, pad=2000), _response("done")]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    recorder = _Recorder()
    runtime.compactor = recorder
    Window(runtime, monkeypatch).fit(300)

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    assert len(recorder.calls) == 2
    entries, previous = recorder.calls[1]
    assert previous == "S1"
    assert all(e.kind != TapeEntryKind.COMPACTION for e in entries)
    first, second = _compactions(runtime)
    assert first.payload["summary"] == "S1"
    assert second.payload["summary"] == "S2"
    content = second.payload["content"]
    assert content.count(USER_TEXT) == 1
    assert content.count("[User messages so far") == 1
    request = provider.normal[2]
    assert _roles(request) == [Role.SYSTEM, Role.USER]
    assert str(request[1].content).count(USER_TEXT) == 1


@pytest.mark.asyncio
async def test_turn_based_compaction_hands_carried_user_messages_to_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider([_tool_step(0), *(_response("done") for _ in range(3))])
    runtime = _runtime(tmp_path, monkeypatch, provider)
    recorder = _Recorder()
    runtime.compactor = recorder
    window = Window(runtime, monkeypatch)
    window.fit(150)
    await runtime.submit_user(USER_TEXT)
    window.value = 10**9
    await runtime.submit_user("second")
    await runtime.submit_user("third")

    await runtime.compact(keep_recent=1, force=True)

    assert len(recorder.calls) == 2
    previous = recorder.calls[1][1]
    assert previous is not None
    assert USER_TEXT in previous
    assert "S1" in previous


@pytest.mark.asyncio
async def test_no_mid_turn_compaction_when_triggers_are_off_unless_fraction_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    off = ScriptedProvider([*(_tool_step(i) for i in range(5)), _response("done")])
    runtime = _runtime(tmp_path, monkeypatch, off)
    runtime.session.config.idle_compact_at_tokens = 0
    Window(runtime, monkeypatch).fit(900)

    await runtime.submit_user(USER_TEXT)

    assert off.summary_calls == []
    assert _compactions(runtime) == []

    on = ScriptedProvider(
        [*(_tool_step(i) for i in range(5)), _response("done")], summaries=["SUMMARY"]
    )
    (tmp_path / "second").mkdir()
    runtime = _runtime(tmp_path / "second", monkeypatch, on)
    runtime.session.config.idle_compact_at_tokens = 0
    runtime.session.config.compact_policy.compact_at_context_fraction = 0.5
    Window(runtime, monkeypatch).fit(900, fraction=0.5)

    await runtime.submit_user(USER_TEXT)

    assert len(on.summary_calls) == 1
    assert len(_events(runtime, "context.mid_turn_compact")) == 1


@pytest.mark.asyncio
async def test_summarizer_failure_keeps_the_turn_and_stops_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [*(_tool_step(i) for i in range(6)), _response("done")],
        summary_error=AuthError("403 model is not ticked"),
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    Window(runtime, monkeypatch).fit(300)

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text.endswith("done")
    assert len(provider.summary_calls) == 2
    (failure,) = _events(runtime, "compaction.failed")
    assert failure["trigger"] == "mid_turn"
    assert failure["error_type"] == "AuthError"
    assert _compactions(runtime) == []


@pytest.mark.asyncio
async def test_cancellation_during_mid_turn_summary_still_cancels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [*(_tool_step(i) for i in range(3)), _response("done")],
        summary_error=asyncio.CancelledError(),
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    Window(runtime, monkeypatch).fit(300)

    with pytest.raises(asyncio.CancelledError):
        await runtime.submit_user(USER_TEXT)

    assert _events(runtime, "compaction.failed") == []


@pytest.mark.asyncio
async def test_third_rapid_compaction_records_thrashing_and_stops_until_next_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider([*(_tool_step(i) for i in range(6)), _response("done")])
    runtime = _runtime(tmp_path, monkeypatch, provider)
    Window(runtime, monkeypatch).fit(10)

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    assert len(provider.summary_calls) == 3
    assert len(_events(runtime, "context.mid_turn_compact")) == 3
    (thrash,) = _events(runtime, "compaction.thrashing")
    assert set(thrash) == {"turn", "estimate_tokens", "threshold"}
    assert thrash["turn"] == 4

    provider.script = [*(_tool_step(i) for i in range(5)), _response("again")]
    await runtime.submit_user("one more thing")

    assert len(_events(runtime, "context.mid_turn_compact")) == 6
    assert len(_events(runtime, "compaction.thrashing")) == 2


@pytest.mark.asyncio
async def test_overflow_rerun_does_not_make_a_slow_refill_look_rapid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder: dict[str, Window] = {}

    def on_call(count: int) -> None:
        if count == 3:
            holder["window"].value = 10**9
        if count == 5:
            holder["window"].fit(10)

    provider = ScriptedProvider(
        [
            _tool_step(0),
            _tool_step(1),
            _tool_step(2),
            ContextLengthError("too long", status_code=413),
            _tool_step(3),
            _response("done"),
        ],
        on_call=on_call,
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    holder["window"] = Window(runtime, monkeypatch)
    holder["window"].fit(10)

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    assert _events(runtime, "context.overflow")
    assert len(_events(runtime, "context.mid_turn_compact")) == 3
    assert _events(runtime, "compaction.thrashing") == []


@pytest.mark.asyncio
async def test_thrashing_switch_off_survives_an_overflow_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [
            *(_tool_step(i) for i in range(4)),
            ContextLengthError("too long", status_code=413),
            _tool_step(4),
            _response("done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    Window(runtime, monkeypatch).fit(10)

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    assert _events(runtime, "context.overflow")
    assert len(_events(runtime, "compaction.thrashing")) == 1
    assert len(_events(runtime, "context.mid_turn_compact")) == 3


@pytest.mark.asyncio
async def test_single_user_turn_overflow_recovers_through_within_turn_rung(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [
            _tool_step(0),
            _tool_step(1),
            ContextLengthError("too long", status_code=413),
            _response("done"),
        ],
        summaries=["SUMMARY"],
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    runtime.session.config.idle_compact_at_tokens = 0

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text.endswith("done")
    rungs = [
        (e["step"], e["progressed"])
        for e in _events(runtime, "context.overflow.compaction")
    ]
    assert rungs == [
        ("prune_tool_output", False),
        ("summarize_old_turns", False),
        ("summarize_to_last_turn", False),
        ("summarize_within_turn", True),
    ]
    retry = provider.normal[3]
    assert _roles(retry) == [Role.SYSTEM, Role.USER]
    assert USER_TEXT in str(retry[1].content)


def _entries(count: int) -> list[TapeEntry]:
    return [
        TapeEntry(
            id=index + 1,
            kind=TapeEntryKind.USER,
            payload={"content": f"message-{index:02d} " + "w" * 50},
        )
        for index in range(count)
    ]


class _LimitedSummarizer:
    def __init__(self, limit_chars: int) -> None:
        self.limit = limit_chars
        self.requests: list[str] = []

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        text = "\n".join(str(m.content) for m in messages)
        self.requests.append(text)
        if len(text) > self.limit:
            raise ContextLengthError("too long", status_code=413)
        return _response("SUMMARY")


@pytest.mark.asyncio
async def test_summary_request_drops_the_older_half_until_it_fits() -> None:
    provider = _LimitedSummarizer(limit_chars=400)
    entries = _entries(16)
    compactor = LLMCompactor(provider, None, "SYSTEM PROMPT")  # type: ignore[arg-type]

    summary = await compactor.summarize(entries, previous_summary=None)

    assert summary.startswith("SUMMARY")
    final = provider.requests[-1]
    assert "[Earlier history omitted: it did not fit]" in final
    assert "message-15" in final
    assert "message-00" not in final
    assert len(provider.requests) == 3
    assert provider.requests[0].count("message-") == 16
    assert final.count("message-") == 4


@pytest.mark.asyncio
async def test_summary_request_manifest_still_covers_every_entry() -> None:
    provider = _LimitedSummarizer(limit_chars=300)
    entries = _entries(12)
    entries.insert(
        0,
        TapeEntry(
            id=100,
            kind=TapeEntryKind.ASSISTANT,
            payload={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "edit",
                                "arguments": json.dumps({"path": "old_file.py"}),
                            },
                        }
                    ],
                }
            },
        ),
    )
    compactor = LLMCompactor(provider, None, "SYSTEM PROMPT")  # type: ignore[arg-type]

    summary = await compactor.summarize(entries, previous_summary=None)

    assert "old_file.py" in summary
    assert "old_file.py" not in provider.requests[-1]


@pytest.mark.asyncio
async def test_summary_request_raises_when_one_entry_is_left_and_still_too_big() -> (
    None
):
    provider = _LimitedSummarizer(limit_chars=10)
    compactor = LLMCompactor(provider, None, "SYSTEM PROMPT")  # type: ignore[arg-type]

    with pytest.raises(ContextLengthError):
        await compactor.summarize(_entries(3), previous_summary=None)

    assert len(provider.requests) == 3


@pytest.mark.asyncio
async def test_summary_request_does_not_retry_other_errors() -> None:
    class Failing:
        calls = 0

        async def create_chat_completion(self, *_a: Any, **_k: Any) -> Any:
            self.calls += 1
            raise AuthError("403")

    provider = Failing()
    compactor = LLMCompactor(provider, None, "SYSTEM PROMPT")  # type: ignore[arg-type]

    with pytest.raises(AuthError):
        await compactor.summarize(_entries(4), previous_summary=None)

    assert provider.calls == 1


@pytest.mark.asyncio
async def test_prefix_request_does_not_repeat_the_previous_summary() -> None:
    provider = _LimitedSummarizer(limit_chars=10_000)
    compactor = LLMCompactor(provider, None, "SYSTEM PROMPT")  # type: ignore[arg-type]
    prefix = [Message(role=Role.USER, content="[Summary of 2 earlier entries]\nS1")]

    await compactor.summarize(
        _entries(2), previous_summary="S1", prefix_messages=prefix
    )

    assert provider.requests[0].count("S1") == 1


@pytest.mark.asyncio
async def test_sake_turn_end_and_preflight_work_after_a_mid_turn_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ScriptedProvider(
        [
            *(_tool_step(i) for i in range(4)),
            _response("done"),
            _tool_step(4),
            _response("interlude"),
            _response("again"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider)
    window = Window(runtime, monkeypatch)
    window.fit(900)
    runtime.session.config.idle_compact_at_tokens = window.base + 100

    await runtime.submit_user(USER_TEXT)

    assert len(_events(runtime, "context.mid_turn_compact")) == 1
    assert len(_events(runtime, "idle_compact")) == 1
    _first, second = _compactions(runtime)
    assert USER_TEXT in second.payload["content"]

    runtime.session.config.idle_compact_at_tokens = 0
    window.value = 10**9
    await runtime.submit_user("and then?")

    window.value = 1
    before = len(_compactions(runtime))
    result = await runtime.submit_user("third?")

    assert result.status is LoopStatus.COMPLETED
    assert _events(runtime, "compaction.failed") == []
    (preflight,) = _events(runtime, "context.preflight_compact")
    assert preflight["result"].startswith("Compacted")
    assert len(_compactions(runtime)) == before + 1


@pytest.mark.asyncio
async def test_preflight_compacts_behind_a_compaction_with_one_visible_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, monkeypatch, ScriptedProvider([]))
    recorder = _Recorder()
    runtime.compactor = recorder
    tape = runtime.session.tape
    first = tape.append_user("first request")
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"},
    )
    tape.append_compaction(
        keep_from_id=first.id + 2, summary="[Summary of 2 earlier entries]\nOLD"
    )
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"role": "assistant", "content": "more"}, "finish_reason": "stop"},
    )
    tape.append_user("next request")

    outcome = await runtime.compact(force=True)

    assert outcome.startswith("Compacted")
    assert recorder.calls[0][1] == "[Summary of 2 earlier entries]\nOLD"
    content = _compactions(runtime)[-1].payload["content"]
    assert "first request" in content
    assert "next request" not in content


@pytest.mark.asyncio
async def test_pending_model_switch_is_applied_before_the_threshold_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder: dict[str, Any] = {}

    def switch(count: int) -> None:
        holder["runtime"].switch_provider(
            holder["provider_b"], profile="next", model="model-b"
        )

    provider_b = ScriptedProvider([_response("done")], summaries=["SUMMARY"])
    provider_a = ScriptedProvider([_tool_step(0, pad=2000)], on_call=switch)
    runtime = _runtime(tmp_path, monkeypatch, provider_a)
    runtime.profile = "initial"
    runtime.model = "model-a"
    holder.update(runtime=runtime, provider_b=provider_b)
    base = runtime.estimate_context_tokens()
    windows = {"model-a": 10**9, "model-b": math.ceil((base + 300) / 0.9)}
    monkeypatch.setattr(runtime, "_context_window", lambda: windows[runtime.model])

    result = await runtime.submit_user(USER_TEXT)

    assert result.status is LoopStatus.COMPLETED
    assert provider_a.summary_calls == []
    assert len(provider_b.summary_calls) == 1
    (event,) = _events(runtime, "context.mid_turn_compact")
    assert event["threshold"] == int(windows["model-b"] * 0.9)
    assert _roles(provider_b.normal[0]) == [Role.SYSTEM, Role.USER]


def test_compaction_entry_keeps_the_bare_summary_only_when_given() -> None:
    tape = InMemoryTape()
    user = tape.append_user("hi")

    old = tape.append_compaction(keep_from_id=user.id + 1, summary="content")
    new = tape.append_compaction(
        keep_from_id=user.id + 1, summary="content", bare_summary="bare"
    )

    assert "summary" not in old.payload
    assert new.payload["summary"] == "bare"


def test_estimate_text_tokens_ascii_fast_path_matches_the_formula() -> None:
    assert estimate_text_tokens("", None) == 0
    assert estimate_text_tokens("a", None) == 1
    assert estimate_text_tokens("abcde", None) == 2
    assert estimate_text_tokens("a" * 4000, None) == 1000
    assert estimate_text_tokens("ab" + "漢" * 4, None) == 5
