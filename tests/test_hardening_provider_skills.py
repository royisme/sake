from __future__ import annotations

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator
from datetime import date, timedelta
from importlib import resources
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest
from google.genai import types as gtypes

from sake.agent.runtime.tape import InMemoryTape, TapeEntry
from sake.app.extensions.skills import load_skills, make_skill_tool
from sake.capability.compose_extract import extract_compose_bundle
from sake.provider import model_registry as registry
from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.provider.clients.converter.google_converter import GoogleConverter
from sake.provider.clients.converter.stream_partial import (
    assistant_snapshot,
    tool_calls_from_acc,
)
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    CompletionResponse,
    Function,
    Message,
    ReasoningBlock,
    Role,
    StreamEvent,
)


async def _stream(*chunks: object) -> AsyncIterator[object]:
    for chunk in chunks:
        yield chunk


def _call(call_id: str, name: str, args: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id, type="function", function=Function(name=name, arguments=args)
    )


def _sse_block(idx: int, start: NS, *deltas: NS) -> list[NS]:
    return [
        NS(type="content_block_start", index=idx, content_block=start),
        *(NS(type="content_block_delta", index=idx, delta=d) for d in deltas),
        NS(type="content_block_stop", index=idx),
    ]


def _anthropic_chunks() -> list[NS]:
    return [
        *_sse_block(
            0,
            NS(type="thinking"),
            NS(type="thinking_delta", thinking="one"),
            NS(type="signature_delta", signature="sig1"),
        ),
        *_sse_block(
            1,
            NS(type="text"),
            NS(type="text_delta", text="hel"),
            NS(type="text_delta", text="lo"),
        ),
        *_sse_block(2, NS(type="redacted_thinking", data="opaque")),
        *_sse_block(
            3,
            NS(type="thinking"),
            NS(type="thinking_delta", thinking="tw"),
            NS(type="thinking_delta", thinking="o"),
            NS(type="signature_delta", signature="sig2"),
        ),
        *_sse_block(
            4,
            NS(type="tool_use", id="a", name="lookup"),
            NS(type="input_json_delta", partial_json='{"n":'),
            NS(type="input_json_delta", partial_json=" 3}"),
        ),
        NS(type="message_delta", delta=NS(stop_reason="tool_use")),
    ]


def _assert_signed_tape_replay(response: CompletionResponse) -> None:
    blocks = [
        ReasoningBlock(thinking="one", signature="sig1"),
        ReasoningBlock(redacted_data="opaque"),
        ReasoningBlock(thinking="two", signature="sig2"),
    ]
    msg = response.choices[0].message
    assert msg == Message(
        role=Role.ASSISTANT,
        content="hello",
        reasoning_content="onetwo",
        reasoning_signature="sig2",
        redacted_reasoning="opaque",
        reasoning_blocks=blocks,
        tool_calls=[_call("a", "lookup", '{"n": 3}')],
    )
    tape = InMemoryTape()
    tape.append_assistant_response(response)
    [restored] = InMemoryTape(
        [TapeEntry.model_validate(e.model_dump(mode="json")) for e in tape.entries]
    ).provider_messages()
    assert restored == msg
    converter = AnthropicConverter()
    _, [enabled] = converter.convert_request([restored], include_thinking=True)
    _, [disabled] = converter.convert_request([restored], include_thinking=False)
    public = [
        {"type": "text", "text": "hello"},
        {"type": "tool_use", "name": "lookup", "id": "a", "input": {"n": 3}},
    ]
    assert [
        b for b in enabled["content"] if b["type"] in ("thinking", "redacted_thinking")
    ] == [
        {"type": "thinking", "thinking": "one", "signature": "sig1"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "thinking", "thinking": "two", "signature": "sig2"},
    ]
    assert [
        b
        for b in enabled["content"]
        if b["type"] not in ("thinking", "redacted_thinking")
    ] == public
    assert disabled == {"role": "assistant", "content": public}


@pytest.mark.asyncio
async def test_anthropic_stream_keeps_independent_signed_blocks_through_tape() -> None:
    events = [
        e
        async for e in AnthropicConverter().convert_stream(
            _stream(*_anthropic_chunks())
        )
    ]
    done = events[-1]
    assert done.type == "done" and done.response is not None
    assert done.partial == done.response.choices[0].message
    _assert_signed_tape_replay(done.response)


def test_anthropic_response_keeps_independent_signed_blocks_through_tape() -> None:
    response = NS(
        stop_reason="tool_use",
        usage=NS(input_tokens=8, output_tokens=5),
        content=[
            NS(type="thinking", thinking="one", signature="sig1"),
            NS(type="text", text="hello"),
            NS(type="redacted_thinking", data="opaque"),
            NS(type="thinking", thinking="two", signature="sig2"),
            NS(type="tool_use", id="a", name="lookup", input={"n": 3}),
        ],
    )
    _assert_signed_tape_replay(AnthropicConverter().convert_response(response))


def test_legacy_tape_replays_flat_signed_thinking_only_when_enabled() -> None:
    tape = InMemoryTape()
    tape.append(
        "assistant",
        {
            "message": {
                "role": "assistant",
                "content": "hi",
                "reasoning_content": "why",
                "reasoning_signature": "old",
            }
        },
    )
    [msg] = tape.provider_messages()
    converter = AnthropicConverter()
    assert converter.convert_request([msg], include_thinking=True) == (
        None,
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "why", "signature": "old"},
                    {"type": "text", "text": "hi"},
                ],
            }
        ],
    )
    assert converter.convert_request([msg], include_thinking=False) == (
        None,
        [{"role": "assistant", "content": "hi"}],
    )


def test_snapshot_helpers_preserve_sparse_call_order_raw_args_and_reasoning() -> None:
    calls = tool_calls_from_acc(
        {
            8: {"id": "y", "name": "second", "args": '{"b":'},
            3: {"id": "x", "name": "first", "args": "{}"},
        }
    )
    expected = [_call("x", "first", "{}"), _call("y", "second", '{"b":')]
    assert calls == expected
    blocks = [
        ReasoningBlock(thinking="why", signature="s"),
        ReasoningBlock(redacted_data="r"),
    ]
    assert assistant_snapshot(
        text="yes",
        tool_calls=calls,
        reasoning_content="why",
        reasoning_signature="s",
        redacted_reasoning="r",
        reasoning_blocks=blocks,
    ) == Message(
        role=Role.ASSISTANT,
        content="yes",
        tool_calls=expected,
        reasoning_content="why",
        reasoning_signature="s",
        redacted_reasoning="r",
        reasoning_blocks=blocks,
    )
    assert tool_calls_from_acc({}) == []
    assert assistant_snapshot() == Message(role=Role.ASSISTANT)


@pytest.mark.asyncio
async def test_anthropic_partial_keeps_prior_blocks_and_unfinished_arguments() -> None:
    events = [
        e
        async for e in AnthropicConverter().convert_stream(
            _stream(*_anthropic_chunks())
        )
    ]
    first = ReasoningBlock(thinking="one", signature="sig1")
    opaque = ReasoningBlock(redacted_data="opaque")
    pairs = [
        (e, e.partial)
        for e in events
        if e.type in ("text_delta", "thinking_delta", "tool_call_delta")
    ]
    assert [(e.content_index, e.delta) for e, _ in pairs] == [
        (0, "one"),
        (1, "hel"),
        (1, "lo"),
        (3, "tw"),
        (3, "o"),
        (4, '{"n":'),
        (4, " 3}"),
    ]
    for (_, partial), (text, reasoning, signature, blocks, args) in zip(
        pairs,
        [
            (None, "one", None, [ReasoningBlock(thinking="one")], None),
            ("hel", "one", "sig1", [first], None),
            ("hello", "one", "sig1", [first], None),
            (
                "hello",
                "onetw",
                "sig1",
                [first, opaque, ReasoningBlock(thinking="tw")],
                None,
            ),
            (
                "hello",
                "onetwo",
                "sig1",
                [first, opaque, ReasoningBlock(thinking="two")],
                None,
            ),
            (
                "hello",
                "onetwo",
                "sig2",
                [first, opaque, ReasoningBlock(thinking="two", signature="sig2")],
                '{"n":',
            ),
            (
                "hello",
                "onetwo",
                "sig2",
                [first, opaque, ReasoningBlock(thinking="two", signature="sig2")],
                '{"n": 3}',
            ),
        ],
        strict=True,
    ):
        assert partial == Message(
            role=Role.ASSISTANT,
            content=text,
            reasoning_content=reasoning,
            reasoning_signature=signature,
            reasoning_blocks=blocks,
            redacted_reasoning="opaque" if opaque in blocks else None,
            tool_calls=[_call("a", "lookup", args)] if args is not None else None,
        )


async def _google_events(*parts: gtypes.Part) -> list[StreamEvent]:
    chunks = [
        gtypes.GenerateContentResponse(
            candidates=[gtypes.Candidate(content=gtypes.Content(parts=[part]))]
        )
        for part in parts
    ]
    chunks.append(
        gtypes.GenerateContentResponse(
            candidates=[gtypes.Candidate(finish_reason=gtypes.FinishReason.STOP)]
        )
    )
    return [e async for e in GoogleConverter().convert_stream(_stream(*chunks))]


@pytest.mark.asyncio
async def test_google_stream_keeps_text_args_and_call_id_through_done() -> None:
    events = await _google_events(
        gtypes.Part(text="hel"),
        gtypes.Part(text="lo"),
        gtypes.Part.from_function_call(name="lookup", args={"n": 3}),
        gtypes.Part(text="!"),
    )
    deltas = [e for e in events if e.type == "text_delta"]
    assert [(e.content_index, e.delta) for e in deltas] == [
        (0, "hel"),
        (0, "lo"),
        (2, "!"),
    ]
    start, delta, end = [e for e in events if e.type.startswith("tool_call_")]
    assert [e.type for e in (start, delta, end)] == [
        "tool_call_start",
        "tool_call_delta",
        "tool_call_end",
    ]
    assert start.tool_call_id
    call = _call(start.tool_call_id, "lookup", '{"n": 3}')
    for e in (start, delta, end):
        assert (e.content_index, e.tool_call_index, e.tool_call_id) == (1, 0, call.id)
        assert e.partial == Message(
            role=Role.ASSISTANT, content="hello", tool_calls=[call]
        )
    assert [e.partial for e in deltas] == [
        Message(role=Role.ASSISTANT, content="hel"),
        Message(role=Role.ASSISTANT, content="hello"),
        Message(role=Role.ASSISTANT, content="hello!", tool_calls=[call]),
    ]
    done = events[-1]
    assert done.type == "done" and done.response is not None
    assert done.response.choices[0].message == done.partial == deltas[-1].partial


@pytest.mark.asyncio
async def test_google_partial_keeps_thought_separate_from_visible_answer() -> None:
    events = await _google_events(
        gtypes.Part(text="answer"),
        gtypes.Part.from_function_call(name="lookup", args={"n": 3}),
        gtypes.Part(thought=True, text="verify"),
    )
    [end] = [e for e in events if e.type == "tool_call_end"]
    assert end.tool_call_id
    expected = Message(
        role=Role.ASSISTANT,
        content="answer",
        reasoning_content="verify",
        tool_calls=[_call(end.tool_call_id, "lookup", '{"n": 3}')],
    )
    assert [(e.delta, e.partial) for e in events if e.type == "reasoning"] == [
        ("verify", expected)
    ]
    assert events[-1].partial == expected


def test_snapshot_age_boundary_uses_capture_date_not_wall_clock() -> None:
    captured = registry.snapshot_date()
    assert isinstance(captured, date)
    for days, stale in [(9, False), (10, False), (11, True)]:
        assert (
            registry.is_snapshot_stale(
                max_age_days=10, today=captured + timedelta(days=days)
            )
            is stale
        )


def test_registry_cache_reloads_complete_model_from_changed_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(resources, "files", lambda package: tmp_path)
    source = tmp_path / "models_dev.json"
    entry = {
        "context": 750,
        "output": 90,
        "provider_kind": "google",
        "supports_reasoning": True,
        "output_cost_per_token": 0.25,
        "vision": True,
    }
    source.write_text(json.dumps({"qa": entry}))
    registry.clear_model_registry_cache()
    try:
        before = registry.ModelInfo(
            context_window=750,
            max_tokens=90,
            provider_kind="google",
            supports_reasoning=True,
            supports_vision=True,
            output_cost_per_token=0.25,
        )
        assert registry.lookup("qa") == before
        source.write_text(json.dumps({"qa": {**entry, "context": 900}}))
        assert registry.lookup("qa") == before
        registry.clear_model_registry_cache()
        assert registry.lookup("qa") == registry.ModelInfo(
            context_window=900,
            max_tokens=90,
            provider_kind="google",
            supports_reasoning=True,
            supports_vision=True,
            output_cost_per_token=0.25,
        )
    finally:
        registry.clear_model_registry_cache()


@pytest.mark.asyncio
@pytest.mark.parametrize("seam", ["X", "猫"], ids=["ascii", "utf8"])
async def test_global_skill_hint_resumes_without_direct_read_or_content_loss(
    tmp_path: Path, seam: str
) -> None:
    manifest = tmp_path / "global" / "large" / "SKILL.md"
    manifest.parent.mkdir(parents=True)
    body = "A" * 19_999 + seam + "end"
    manifest.write_text(body, encoding="utf-8")
    tool = make_skill_tool(load_skills(manifest.parent.parent))
    first = await tool.handler(tool.input_model(name="large"))
    prefix, hint = first.content.rsplit("\n\n", 1)
    assert (
        "read " not in hint.lower()
        and str(manifest.parent) not in hint
        and "SKILL.md" not in hint
    )
    offset = re.search(r"\boffset=(\d+)\b", hint)
    assert offset is not None
    tail = await tool.handler(tool.input_model(name="large", offset=int(offset[1])))
    open_tag = f'<skill name="large" base_dir="{manifest.parent.resolve()}">\n'
    assert (
        prefix.removeprefix(open_tag) + tail.content.removesuffix("\n</skill>") == body
    )


def test_compose_marker_tracks_source_content_not_version_or_local_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    source = bundle / "abc" / "SKILL.md"
    source.parent.mkdir(parents=True)
    source.write_text("first")
    home = tmp_path / "home"
    monkeypatch.setenv("SAKE_HOME", str(home))
    monkeypatch.setattr(resources, "files", lambda package: bundle)
    root = extract_compose_bundle(version="test")
    assert root == home / "compose" / "test"
    marker, target = root / ".extracted", root / "abc" / "SKILL.md"
    fingerprint = marker.read_text().strip()
    assert re.fullmatch("[0-9a-f]{64}", fingerprint)
    assert target.read_text() == "first"
    target.write_text("local edit")
    os.utime(marker, (1, 1))
    assert extract_compose_bundle(version="test") == root
    assert marker.stat().st_mtime == 1 and target.read_text() == "local edit"
    marker.write_text("")
    assert extract_compose_bundle(version="test") == root
    assert marker.read_text().strip() == fingerprint and target.read_text() == "first"
    source.write_text("other")
    assert extract_compose_bundle(version="test") == root
    assert target.read_text() == "other"
    assert re.fullmatch("[0-9a-f]{64}", marker.read_text().strip())
    assert marker.read_text().strip() != fingerprint


def test_changelog_invokes_agy_with_current_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "update-changelog"
    monkeypatch.setattr(sys, "argv", [str(script), "--retries", "0"])
    monkeypatch.setattr(shutil, "which", lambda name: name)
    (tmp_path / ".git").mkdir()
    models: list[str] = []

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if args == ["git", "rev-parse", "--show-toplevel"]:
            stdout = str(tmp_path)
        elif args == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            stdout = "feat/test"
        elif args == ["git", "rev-parse", "--git-dir"]:
            stdout = str(tmp_path / ".git")
        elif args[:2] == ["git", "diff"]:
            stdout = "+changed"
        else:
            assert args[0] == "agy"
            models.append(args[args.index("--model") + 1])
            stdout = ""
        return subprocess.CompletedProcess(args, 0, stdout=stdout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exc_info.value.code == 1
    assert "no markdown bullets" in capsys.readouterr().err
    assert models == ["Gemini Hydrogen (Low)"]


def test_one_off_rename_script_is_absent() -> None:
    assert not (Path(__file__).resolve().parents[1] / "rename_sweep.py").exists()
