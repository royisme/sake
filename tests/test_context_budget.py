"""Tests for budgeted context injection (ContextBuilder per-section caps).

See docs/design/mimo-context-tasks-subagents.md §1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sake.agent.harness.context_budget import (
    context_breakdown,
    context_token_breakdown,
)
from sake.agent.runtime.context import ContextBuilder
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.tokens import estimate_text_tokens
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolRegistry


def _config(**overrides: object) -> RuntimeConfig:
    base: dict[str, object] = {"workspace": Path(".")}
    base.update(overrides)
    return RuntimeConfig(**base)  # type: ignore[arg-type]


def _system_text(config: RuntimeConfig) -> str:
    """Build and return the assembled system-message content (or "" if none)."""
    builder = ContextBuilder(config, InMemoryTape(), ToolRegistry())
    return builder._system_content()


def test_under_cap_passes_through_unchanged() -> None:
    goal = "Finish the feature."
    out = _system_text(_config(goal_context=goal, goal_context_token_cap=4_000))
    assert goal in out
    assert "truncated" not in out


def test_cap_truncates_preserving_tail() -> None:
    # ~6000 tokens of text (24000 chars), cap at 1000 tokens.
    body = "line of goal context\n" * 1200  # 23 chars/line → ~27600 chars ≈ 6900 tokens
    out = _system_text(_config(goal_context=body, goal_context_token_cap=1_000))
    # Tail is preserved: the final lines survive intact.
    assert "line of goal context" in out
    # A truncation marker is present.
    assert "truncated" in out
    # The tail-preserving cap means the END of the text is kept, so the marker
    # precedes the kept content.
    assert out.rstrip().endswith("line of goal context")


def test_system_prompt_goal_task_each_capped_independently() -> None:
    big = "x " * 10_000  # ~5000 tokens
    out = _system_text(
        _config(
            system_prompt=big,
            goal_context=big,
            task_ledger_context=big,
            system_prompt_token_cap=500,
            goal_context_token_cap=500,
            task_ledger_token_cap=500,
        )
    )
    # Each section was over its own cap → each carries a truncation marker.
    assert out.count("truncated") == 3


def test_memory_attachments_accounted_under_memory_not_user() -> None:
    tape = InMemoryTape()
    user_entry = tape.append_user("user question")
    attachment = "<memory-context>\nremembered lesson\n</memory-context>"
    context_builder = ContextBuilder(
        _config(system_prompt="sys"),
        tape,
        ToolRegistry(),
        memory_attachment_resolver=lambda entries: {
            e.id: attachment for e in entries if e.id == user_entry.id
        },
    )

    class Runtime:
        pass

    runtime = Runtime()
    runtime.config = context_builder.config
    runtime.tools = context_builder.tools
    runtime.context_builder = context_builder
    runtime.tape = tape

    chars = context_breakdown(runtime)
    tokens = context_token_breakdown(runtime, _FALLBACK_MODEL)

    assert context_builder.static_sections() == ("sys", "", "")
    assert chars["memory"] == len(attachment)
    assert chars["user"] == len("user question")
    assert tokens["memory"] == estimate_text_tokens(attachment, _FALLBACK_MODEL)
    assert tokens["user"] == estimate_text_tokens("user question", _FALLBACK_MODEL)


def test_truncated_and_pruned_tool_results_count_visible_payload() -> None:
    tape = InMemoryTape()
    content = "x" * 100
    tape.append(
        TapeEntryKind.TOOL_RESULT,
        {
            "content": content,
            "metadata": {"truncated": True, "full_bytes": 10_000},
        },
    )
    tape.append(
        TapeEntryKind.TOOL_RESULT,
        {"content": "y" * 80},
    )
    tape.mark_pruned(2)

    class Runtime:
        config = _config()
        tools = ToolRegistry()
        context_builder = ContextBuilder(config, tape, tools)

    runtime = Runtime()
    runtime.tape = tape
    visible = tape.provider_entries()
    assert visible[0].payload["content"] != content
    assert visible[1].payload["content"] == "y" * 80
    assert context_token_breakdown(runtime, _FALLBACK_MODEL)["tool"] == sum(
        estimate_text_tokens(entry.payload["content"], _FALLBACK_MODEL)
        for entry in visible
    )


def test_section_caps_change_context_estimation() -> None:
    tape = InMemoryTape()
    config = _config(system_prompt="x" * 40_000, system_prompt_token_cap=100)
    context_builder = ContextBuilder(config, tape, ToolRegistry())

    class Runtime:
        pass

    runtime = Runtime()
    runtime.config = config
    runtime.tools = context_builder.tools
    runtime.context_builder = context_builder
    runtime.tape = tape
    uncapped_config = config.model_copy(update={"system_prompt_token_cap": 10_000})
    runtime.config = uncapped_config
    runtime.context_builder.config = uncapped_config
    uncapped = context_token_breakdown(runtime, _FALLBACK_MODEL)
    runtime.config = config
    runtime.context_builder.config = config
    capped = context_token_breakdown(runtime, _FALLBACK_MODEL)

    assert capped["system"] < uncapped["system"]
    assert capped["system"] == estimate_text_tokens(
        context_builder._system_content(), _FALLBACK_MODEL
    )


def test_empty_sections_produce_no_system_message() -> None:
    assert _system_text(_config()) == ""


@pytest.mark.asyncio
async def test_build_includes_system_when_goal_set() -> None:
    config = _config(goal_context="do the thing")
    builder = ContextBuilder(config, InMemoryTape(), ToolRegistry())
    ctx = await builder.build()
    assert ctx.messages
    assert ctx.messages[0].content == "do the thing"


# ---------------------------------------------------------------------------
# CJK-aware fallback estimation (Task F)
#
# A non-OpenAI model name forces the estimate_text_tokens fallback path
# (tiktoken is only consulted for models that look like OpenAI).
# ---------------------------------------------------------------------------

_FALLBACK_MODEL = "non-openai-model"


def test_fallback_pure_ascii_40_chars() -> None:
    """40 ASCII chars → 10 tokens (4 chars/token heuristic)."""
    assert estimate_text_tokens("a" * 40, _FALLBACK_MODEL) == 10


def test_fallback_40_cjk_chars() -> None:
    """40 CJK chars → 40 tokens (1 token/char heuristic)."""
    from sake.agent.runtime.tokens import estimate_text_tokens

    assert estimate_text_tokens("试" * 40, _FALLBACK_MODEL) == 40


def test_fallback_mixed_ascii_and_cjk() -> None:
    """20 ASCII + 20 CJK → 25 tokens."""
    from sake.agent.runtime.tokens import estimate_text_tokens

    text = "a" * 20 + "试" * 20
    assert estimate_text_tokens(text, _FALLBACK_MODEL) == 25


def test_fallback_empty_string_is_zero() -> None:
    """Empty string → 0 tokens."""
    from sake.agent.runtime.tokens import estimate_text_tokens

    assert estimate_text_tokens("", _FALLBACK_MODEL) == 0


def test_fallback_single_char_at_least_one() -> None:
    """Single char → at least 1 token."""
    from sake.agent.runtime.tokens import estimate_text_tokens

    assert estimate_text_tokens("x", _FALLBACK_MODEL) >= 1


@pytest.mark.asyncio
async def test_context_anchor_invalidated_by_model_change() -> None:
    tape = InMemoryTape()
    config = _config(system_prompt="x" * 8_000)
    context_builder = ContextBuilder(config, tape, ToolRegistry())

    class Runtime:
        pass

    runtime = Runtime()
    runtime.config = config
    runtime.tools = context_builder.tools
    runtime.context_builder = context_builder
    runtime.tape = tape
    await context_builder.build()
    usage = tape.append(
        TapeEntryKind.USAGE, {"usage": {"prompt_tokens": 777}, "model": "model-a"}
    )
    context_builder.record_usage_attachments(usage.id)

    assert sum(context_token_breakdown(runtime, "model-a").values()) == 777
    assert sum(context_token_breakdown(runtime, "model-b").values()) > 777


@pytest.mark.asyncio
async def test_anchor_without_prior_entry_keeps_tail_out_of_sent_half() -> None:
    tape = InMemoryTape()
    config = _config()
    context_builder = ContextBuilder(config, tape, ToolRegistry())

    class Runtime:
        pass

    runtime = Runtime()
    runtime.config = config
    runtime.tools = context_builder.tools
    runtime.context_builder = context_builder
    runtime.tape = tape
    await context_builder.build()
    usage = tape.append(
        TapeEntryKind.USAGE,
        {"usage": {"prompt_tokens": 50}, "model": _FALLBACK_MODEL},
    )
    context_builder.record_usage_attachments(usage.id)
    tail = "x" * 400
    tape.append_user(tail)

    breakdown = context_token_breakdown(runtime, _FALLBACK_MODEL)

    # The user message was appended after the anchored usage, so it is the
    # unsent tail: it must not also be folded into the scaled "sent" half.
    assert breakdown["user"] == estimate_text_tokens(tail, _FALLBACK_MODEL)
    assert breakdown["system"] == 50
    assert sum(breakdown.values()) == 50 + breakdown["user"]


async def _anchored_tape() -> tuple[Any, InMemoryTape, Any]:
    tape = InMemoryTape()
    config = _config()
    context_builder = ContextBuilder(config, tape, ToolRegistry())

    class Runtime:
        pass

    runtime = Runtime()
    runtime.config = config
    runtime.tools = context_builder.tools
    runtime.context_builder = context_builder
    runtime.tape = tape
    await context_builder.build()
    tape.append_user("sent prompt")
    tool = tape.append(
        TapeEntryKind.TOOL_RESULT,
        {"content": "x" * 4_000, "tool_name": "bash", "tool_call_id": "tc1"},
    )
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"role": "assistant", "content": "reply"}},
    )
    usage = tape.append(
        TapeEntryKind.USAGE,
        {"usage": {"prompt_tokens": 777}, "model": _FALLBACK_MODEL},
    )
    context_builder.record_usage_attachments(usage.id)
    return runtime, tape, tool


@pytest.mark.asyncio
async def test_anchor_predating_a_prune_falls_back_to_the_estimate() -> None:
    runtime, tape, tool = await _anchored_tape()
    assert sum(context_token_breakdown(runtime, _FALLBACK_MODEL).values()) > 777

    tape.mark_pruned(tool.id + 1)
    breakdown = context_token_breakdown(runtime, _FALLBACK_MODEL)

    visible_tool = next(
        e for e in tape.provider_entries() if e.kind == TapeEntryKind.TOOL_RESULT
    )
    assert breakdown["tool"] == estimate_text_tokens(
        str(visible_tool.payload["content"]), _FALLBACK_MODEL
    )
    assert sum(breakdown.values()) < 777


@pytest.mark.asyncio
async def test_anchor_predating_a_compaction_falls_back_to_the_estimate() -> None:
    runtime, tape, tool = await _anchored_tape()

    tape.append_compaction(keep_from_id=tool.id - 1, summary="short")

    breakdown = context_token_breakdown(runtime, _FALLBACK_MODEL)
    assert breakdown["user"] == estimate_text_tokens("sent prompt", _FALLBACK_MODEL)


@pytest.mark.asyncio
async def test_anchor_newer_than_a_prune_is_still_used() -> None:
    runtime, tape, tool = await _anchored_tape()
    tape.mark_pruned(tool.id + 1)
    tape.append_user("next prompt")
    message = {"role": "assistant", "content": "second reply"}
    tape.append(TapeEntryKind.ASSISTANT, {"message": message})
    usage = tape.append(
        TapeEntryKind.USAGE,
        {"usage": {"prompt_tokens": 555}, "model": _FALLBACK_MODEL},
    )
    runtime.context_builder.record_usage_attachments(usage.id)

    breakdown = context_token_breakdown(runtime, _FALLBACK_MODEL)

    tail = estimate_text_tokens(
        json.dumps(message, sort_keys=True, default=str), _FALLBACK_MODEL
    )
    assert sum(breakdown.values()) == 555 + tail
