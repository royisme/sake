"""Behavior tests for auto-compact mode presets (codex and claude)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sake.agent.harness.compact_triggers import (
    mid_turn_threshold,
    restored_files_budget,
)
from sake.agent.loop import LoopConfig, LoopStatus
from sake.agent.runtime.compaction.extract import ExtractCompactor
from sake.agent.runtime.compaction.prompts import compaction_prompt
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.agent.runtime.types import CompactMode
from sake.app.build import build_app_runtime
from sake.app.commands import COMMANDS, SlashCommandRouter
from sake.provider.exceptions import ContextLengthError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


def _response(content: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            )
        ]
    )


def _tool_call_response(
    call_id: str, name: str, args: dict[str, Any], *, pad: int = 800
) -> CompletionResponse:
    call = ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT, content="x" * pad, tool_calls=[call]
                ),
            )
        ]
    )


def _is_summary_request(messages: list[MessageInput]) -> bool:
    for message in messages:
        text = str(message.content or "")
        if (
            "You compress prior conversation history." in text
            or "You are performing a context checkpoint." in text
            or "Summarize this conversation so that work can continue" in text
        ):
            return True
    return False


class ModeFakeProvider:
    """Fake provider recording normal and summarizer calls separately."""

    def __init__(
        self,
        script: list[CompletionResponse | Exception],
        *,
        summaries: list[str] | None = None,
        on_call: Callable[[int], None] | None = None,
    ) -> None:
        self.script = list(script)
        self.summaries = list(summaries or [])
        self.on_call = on_call
        self.normal: list[list[MessageInput]] = []
        self.summary_calls: list[list[MessageInput]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        if _is_summary_request(messages):
            self.summary_calls.append(list(messages))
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


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[list[TapeEntry], str | None]] = []

    async def summarize(
        self, entries: list[TapeEntry], *, previous_summary: str | None
    ) -> str:
        self.calls.append((entries, previous_summary))
        return f"S{len(self.calls)}"


def _runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: Any,
    *,
    mode: CompactMode,
) -> Any:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "f.txt").write_text("\n".join(f"line {i}" for i in range(20)))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    runtime.loop_config = LoopConfig(stream=False)
    runtime.session.config.compact_policy.mode = mode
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


def test_codex_thresholds_use_90pct_window_and_do_not_cap_at_400k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, monkeypatch, ModeFakeProvider([]), mode="codex")
    monkeypatch.setattr(runtime, "_context_window", lambda: 1_000_000)

    assert runtime._raw_compact_threshold() == 900_000
    assert mid_turn_threshold(runtime) == 900_000

    runtime.session.config.compact_policy.compact_at_context_fraction = 0.5
    assert runtime._raw_compact_threshold() == 500_000
    assert mid_turn_threshold(runtime) == 500_000

    runtime.session.config.compact_policy.compact_at_context_fraction = None
    runtime.session.config.idle_compact_at_tokens = 0
    assert runtime._raw_compact_threshold() == 0
    assert mid_turn_threshold(runtime) == 0

    runtime.session.config.compact_policy.compact_at_context_fraction = 0.5
    assert runtime._raw_compact_threshold() == 500_000
    assert mid_turn_threshold(runtime) == 500_000


@pytest.mark.asyncio
async def test_codex_idle_compact_uses_whole_history_users_and_handoff_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ModeFakeProvider(
        [_response("first reply"), _response("second reply"), _response("third")],
        summaries=["HANDOFF"],
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="codex")
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)

    await runtime.submit_user("first task")
    base = runtime.estimate_context_tokens()
    monkeypatch.setattr(runtime, "_context_window", lambda: math.ceil((base + 1) / 0.9))
    await runtime.submit_user("second task")

    assert len(provider.summary_calls) == 1
    assert len(_events(runtime, "idle_compact")) == 1
    summary_text = "\n".join(str(m.content or "") for m in provider.summary_calls[0])
    assert compaction_prompt("codex") in summary_text

    visible = runtime.session.tape.provider_entries()
    assert len(visible) == 1
    assert visible[0].kind == TapeEntryKind.COMPACTION
    assert "first task" in visible[0].payload["content"]
    assert "second task" in visible[0].payload["content"]
    assert visible[0].payload["summary"].startswith("HANDOFF")

    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)
    await runtime.submit_user("third task")
    next_req = provider.normal[-1]
    assert _roles(next_req) == [Role.SYSTEM, Role.USER, Role.USER]
    assert "first task" in str(next_req[1].content)
    assert "second task" in str(next_req[1].content)
    assert "HANDOFF" in str(next_req[1].content)
    assert next_req[2].content == "third task"


@pytest.mark.asyncio
async def test_codex_preflight_keeps_unsent_user_raw_even_with_idle_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ModeFakeProvider(
        [_response("ok"), _response("after preflight")],
        summaries=["PREFLIGHT"],
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="codex")
    runtime.session.config.idle_compact_at_tokens = 0
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)

    await runtime.submit_user("earlier turn")
    monkeypatch.setattr(
        runtime, "_context_window", lambda: runtime.estimate_context_tokens()
    )
    await runtime.submit_user("brand new question")

    assert len(_events(runtime, "context.preflight_compact")) == 1
    assert len(provider.summary_calls) == 1
    summary_text = "\n".join(str(m.content or "") for m in provider.summary_calls[0])
    assert compaction_prompt("codex") in summary_text
    req = provider.normal[-1]
    assert _roles(req) == [Role.SYSTEM, Role.USER, Role.USER]
    assert "earlier turn" in str(req[1].content)
    assert "brand new question" not in str(req[1].content)
    assert req[2].content == "brand new question"


@pytest.mark.asyncio
async def test_codex_repeated_compaction_does_not_duplicate_user_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ModeFakeProvider([_response("r1"), _response("r2"), _response("r3")])
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="codex")
    recorder = _Recorder()
    runtime.compactor = recorder
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)

    await runtime.submit_user("alpha requirement")
    await runtime.compact()
    await runtime.submit_user("beta requirement")
    await runtime.compact()

    assert len(recorder.calls) == 2
    assert recorder.calls[1][1] == "S1"
    second = _compactions(runtime)[-1]
    content = second.payload["content"]
    assert content.count("alpha requirement") == 1
    assert content.count("beta requirement") == 1
    assert content.count("[User messages so far") == 1


@pytest.mark.asyncio
async def test_codex_mid_turn_triggers_at_90pct_and_uses_codex_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ModeFakeProvider(
        [
            _tool_call_response("c1", "read", {"path": "f.txt"}),
            _tool_call_response("c2", "read", {"path": "f.txt"}),
            _response("done"),
        ],
        summaries=["MID"],
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="codex")
    base = runtime.estimate_context_tokens()
    monkeypatch.setattr(
        runtime, "_context_window", lambda: math.ceil((base + 300) / 0.9)
    )

    result = await runtime.submit_user("long turn request")

    assert result.status is LoopStatus.COMPLETED
    assert len(_events(runtime, "context.mid_turn_compact")) == 1
    assert len(provider.summary_calls) == 1
    summary_text = "\n".join(str(m.content or "") for m in provider.summary_calls[0])
    assert compaction_prompt("codex") in summary_text
    retry_req = provider.normal[-1]
    assert _roles(retry_req) == [Role.SYSTEM, Role.USER]
    assert "long turn request" in str(retry_req[1].content)
    assert "MID" in str(retry_req[1].content)


@pytest.mark.asyncio
async def test_codex_overflow_ladder_skips_turn_based_rungs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ModeFakeProvider(
        [
            _response("r1"),
            _tool_call_response("c1", "read", {"path": "f.txt"}),
            ContextLengthError("too long", status_code=413),
            _response("recovered"),
        ],
        summaries=["OVERFLOW"],
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="codex")
    runtime.session.config.idle_compact_at_tokens = 0
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)

    await runtime.submit_user("first turn")
    result = await runtime.submit_user("second turn")

    assert result.status is LoopStatus.COMPLETED
    rungs = [
        (e["step"], e["progressed"])
        for e in _events(runtime, "context.overflow.compaction")
    ]
    assert rungs == [
        ("prune_tool_output", False),
        ("summarize_within_turn", True),
    ]
    summary_text = "\n".join(str(m.content or "") for m in provider.summary_calls[0])
    assert compaction_prompt("codex") in summary_text


def test_claude_thresholds_cap_window_at_400k_and_bound_restore_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, monkeypatch, ModeFakeProvider([]), mode="claude")
    monkeypatch.setattr(runtime, "_context_window", lambda: 1_000_000)

    assert runtime._raw_compact_threshold() == 360_000
    assert mid_turn_threshold(runtime) == 360_000
    assert restored_files_budget(runtime) == 25_000

    runtime.session.config.compact_policy.compact_at_context_fraction = 0.5
    assert runtime._raw_compact_threshold() == 200_000
    assert mid_turn_threshold(runtime) == 200_000

    runtime.session.config.compact_policy.compact_at_context_fraction = None
    monkeypatch.setattr(runtime, "_context_window", lambda: 8_000)
    assert runtime._raw_compact_threshold() == 7_200
    assert restored_files_budget(runtime) == 1_800

    runtime.session.config.idle_compact_at_tokens = 0
    assert runtime._raw_compact_threshold() == 0
    assert mid_turn_threshold(runtime) == 0


@pytest.mark.asyncio
async def test_claude_idle_compact_omits_users_uses_structured_prompt_and_restores_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def on_call(count: int) -> None:
        if count == 2:
            (tmp_path / "src_a.txt").write_text("disk v2\n", encoding="utf-8")

    provider = ModeFakeProvider(
        [
            _tool_call_response(
                "w1", "write", {"path": "src_a.txt", "content": "disk v1\n"}
            ),
            _response("wrote it"),
            _response("done"),
        ],
        summaries=["CLAUDE_SUM"],
        on_call=on_call,
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="claude")
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)

    await runtime.submit_user("first task")
    base = runtime.estimate_context_tokens()
    monkeypatch.setattr(runtime, "_context_window", lambda: math.ceil((base + 1) / 0.9))
    await runtime.submit_user("second task")

    assert len(_events(runtime, "idle_compact")) == 1
    assert len(provider.summary_calls) == 1
    summary_text = "\n".join(str(m.content or "") for m in provider.summary_calls[0])
    assert compaction_prompt("claude") in summary_text

    (compaction,) = _compactions(runtime)
    content = compaction.payload["content"]
    assert "[User messages so far" not in content
    assert "CLAUDE_SUM" in content
    assert "[Recently modified files, re-read from disk after compaction]" in content
    assert '<file path="src_a.txt">\ndisk v2\n</file>' in content
    assert compaction.payload["summary"].startswith("CLAUDE_SUM")
    assert "disk v2" not in compaction.payload["summary"]


@pytest.mark.asyncio
async def test_claude_second_compaction_reads_current_disk_without_old_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "note.txt"
    provider = ModeFakeProvider(
        [
            _tool_call_response("w1", "write", {"path": "note.txt", "content": "old"}),
            _tool_call_response("r1", "read", {"path": "f.txt"}),
            _tool_call_response("r2", "read", {"path": "f.txt"}),
            _response("done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="claude")
    recorder = _Recorder()
    runtime.compactor = recorder
    base = runtime.estimate_context_tokens()
    monkeypatch.setattr(
        runtime, "_context_window", lambda: math.ceil((base + 300) / 0.9)
    )

    await runtime.submit_user("work on note")
    assert len(recorder.calls) >= 1
    first = _compactions(runtime)[0]
    assert '<file path="note.txt">\nold\n</file>' in first.payload["content"]
    assert "old" not in first.payload["summary"]

    target.write_text("disk copy v2\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)
    await runtime.compact()

    last = _compactions(runtime)[-1]
    assert '<file path="note.txt">\ndisk copy v2\n</file>' in last.payload["content"]
    assert '<file path="note.txt">\nold\n</file>' not in last.payload["content"]
    assert last.payload["content"].count("[Recently modified files") == 1
    previous = recorder.calls[-1][1]
    assert previous is not None
    assert '<file path="note.txt">\nold\n</file>' not in previous
    assert "[Recently modified files" not in previous


@pytest.mark.asyncio
async def test_claude_turn_boundary_after_turn_boundary_previous_excludes_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "note.txt"
    provider = ModeFakeProvider(
        [
            _tool_call_response("w1", "write", {"path": "note.txt", "content": "old"}),
            _response("wrote"),
            _tool_call_response("r1", "read", {"path": "f.txt"}),
            _response("read"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="claude")
    recorder = _Recorder()
    runtime.compactor = recorder
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)

    await runtime.submit_user("write the note")
    await runtime.compact()
    first = _compactions(runtime)[0]
    assert "[User messages so far" not in first.payload["content"]
    assert '<file path="note.txt">\nold\n</file>' in first.payload["content"]

    target.write_text("fresh v2\n", encoding="utf-8")
    await runtime.submit_user("check the note")
    await runtime.compact()

    previous = recorder.calls[-1][1]
    assert previous is not None
    assert "<file" not in previous
    assert "[Recently modified files" not in previous
    assert previous.endswith("S1")
    last = _compactions(runtime)[-1]
    assert '<file path="note.txt">\nfresh v2\n</file>' in last.payload["content"]


@pytest.mark.asyncio
async def test_claude_turn_boundary_after_mid_turn_previous_keeps_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "note.txt"
    provider = ModeFakeProvider(
        [
            _tool_call_response("w1", "write", {"path": "note.txt", "content": "old"}),
            _tool_call_response("r1", "read", {"path": "f.txt"}),
            _tool_call_response("r2", "read", {"path": "f.txt"}),
            _response("done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="claude")
    recorder = _Recorder()
    runtime.compactor = recorder
    base = runtime.estimate_context_tokens()
    monkeypatch.setattr(
        runtime, "_context_window", lambda: math.ceil((base + 300) / 0.9)
    )

    await runtime.submit_user("work on note")
    assert _events(runtime, "context.mid_turn_compact")
    latest = _compactions(runtime)[-1]
    assert "[User messages so far" in latest.payload["content"]
    assert "work on note" in latest.payload["content"]
    assert '<file path="note.txt">\nold\n</file>' in latest.payload["content"]
    bare = latest.payload["summary"]

    target.write_text("fresh v2\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)
    await runtime.compact()

    previous = recorder.calls[-1][1]
    assert previous is not None
    assert "work on note" in previous
    assert "<file" not in previous
    assert "[Recently modified files" not in previous
    assert previous.endswith(bare)


@pytest.mark.asyncio
async def test_claude_refill_guard_stops_when_restored_files_exceed_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = "line of restored content\n" * 120
    provider = ModeFakeProvider(
        [
            _tool_call_response("w1", "write", {"path": "big.txt", "content": big}),
            *(
                _tool_call_response(f"r{i}", "read", {"path": "f.txt"})
                for i in range(6)
            ),
            _response("done"),
        ],
        summaries=["S1", "S2", "S3", "S4"],
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="claude")
    runtime.session.config.compact_policy.compact_at_context_fraction = 0.5
    base = runtime.estimate_context_tokens()
    monkeypatch.setattr(
        runtime, "_context_window", lambda: math.ceil((base + 10) / 0.5)
    )

    result = await runtime.submit_user("edit big file")

    assert result.status is LoopStatus.COMPLETED
    assert len(_events(runtime, "context.mid_turn_compact")) == 3
    (thrash,) = _events(runtime, "compaction.thrashing")
    assert set(thrash) == {"turn", "estimate_tokens", "threshold"}
    first_mid = _compactions(runtime)[0]
    assert "[User messages so far" in first_mid.payload["content"]
    assert '<file path="big.txt">' in first_mid.payload["content"]


@pytest.mark.asyncio
async def test_claude_overflow_ladder_drops_turn_based_rungs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = ModeFakeProvider(
        [
            _response("r1"),
            _tool_call_response("w1", "write", {"path": "x.txt", "content": "hi"}),
            ContextLengthError("too long", status_code=413),
            _response("recovered"),
        ],
        summaries=["OVERFLOW"],
    )
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="claude")
    runtime.session.config.idle_compact_at_tokens = 0
    monkeypatch.setattr(runtime, "_context_window", lambda: 10**9)

    await runtime.submit_user("first turn")
    result = await runtime.submit_user("second turn")

    assert result.status is LoopStatus.COMPLETED
    rungs = [
        (e["step"], e["progressed"])
        for e in _events(runtime, "context.overflow.compaction")
    ]
    assert rungs == [
        ("prune_tool_output", False),
        ("summarize_within_turn", True),
    ]
    summary_text = "\n".join(str(m.content or "") for m in provider.summary_calls[0])
    assert compaction_prompt("claude") in summary_text
    assert (
        '<file path="x.txt">\nhi\n</file>'
        in _compactions(runtime)[-1].payload["content"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sake", "codex", "claude"])
async def test_slash_compact_focus_reaches_llm_prompt_and_blank_omits_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: CompactMode
) -> None:
    provider = ModeFakeProvider([], summaries=["FOCUSED", "PLAIN"])
    runtime = _runtime(tmp_path, monkeypatch, provider, mode=mode)
    router = SlashCommandRouter(runtime)
    for i in range(6):
        runtime.session.tape.append_user(f"turn {i}")

    assert "[focus]" in COMMANDS["compact"].signature

    await router.run("/compact auth flow")
    focused_prompt = "\n".join(str(m.content or "") for m in provider.summary_calls[0])
    assert compaction_prompt(mode, "auth flow") in focused_prompt

    runtime.session.tape.append_user("after focus")
    await router.run("/compact")
    plain_prompt = "\n".join(str(m.content or "") for m in provider.summary_calls[1])
    assert compaction_prompt(mode) in plain_prompt
    assert "Focus requested by the user:" not in plain_prompt


@pytest.mark.asyncio
async def test_extract_compactor_ignores_compact_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _MemoryStub:
        async def stats(self) -> Any:
            return None

    provider = ModeFakeProvider([])
    runtime = _runtime(tmp_path, monkeypatch, provider, mode="claude")
    runtime.compactor = ExtractCompactor()
    runtime.memory_provider = _MemoryStub()
    router = SlashCommandRouter(runtime)
    runtime.session.tape.append_user("first task")
    runtime.session.tape.append_user("second task")

    result = await router.run("/compact keep errors")

    assert result.message.startswith("Compacted")
    assert provider.summary_calls == []
    assert "keep errors" not in _compactions(runtime)[-1].payload["content"]
