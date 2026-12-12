"""Tests for differential runtime-state projection and token-accurate tail caps."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from sake.agent.runtime.context import ContextBuilder, _count_tokens
from sake.agent.runtime.context_projection import (
    ContextDelta,
    RuntimeContextProjection,
    RuntimeContextState,
)
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.tokens import _tiktoken_encoding
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolRegistry
from sake.provider.types import Message, Role

_FALLBACK_MODEL = "non-openai-model"
_STATIC = "You are a coding agent.\nAlways verify before finishing."


def _builder(
    tape: InMemoryTape | None = None,
    state: RuntimeContextState | None = None,
    **projection: RuntimeContextProjection | None,
) -> ContextBuilder:
    return ContextBuilder(
        RuntimeConfig(workspace=Path("."), system_prompt=_STATIC),
        tape or InMemoryTape(),
        ToolRegistry(),
        context_projection=projection.get("context_projection"),
        runtime_state=state,
    )


def _reminders(messages: list[Message]) -> list[str]:
    return [
        m.content or "" for m in messages if "<system-reminder>" in (m.content or "")
    ]


def _assistant(tape: InMemoryTape, content: str) -> None:
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"role": "assistant", "content": content}},
    )


def test_first_commit_renders_initial_reminder_with_set_fields_only() -> None:
    projection = RuntimeContextProjection()
    delta = projection.diff_and_commit(
        RuntimeContextState(cwd="/repo", git_branch="main")
    )
    assert delta.changed_fields == {
        "cwd": (None, "/repo"),
        "git_branch": (None, "main"),
    }
    assert delta.rendered_reminder == (
        "<system-reminder>\n"
        "Runtime environment:\n"
        "- cwd: /repo\n"
        "- git_branch: main\n"
        "</system-reminder>"
    )
    assert projection.is_anchored


def test_first_commit_of_default_state_renders_no_reminder() -> None:
    projection = RuntimeContextProjection()
    assert projection.diff_and_commit(RuntimeContextState()) == ContextDelta()
    assert projection.is_anchored
    assert projection.diff_and_commit(RuntimeContextState()) == ContextDelta()
    delta = projection.diff_and_commit(RuntimeContextState(cwd="/repo"))
    assert delta.changed_fields == {"cwd": (None, "/repo")}
    assert delta.rendered_reminder == (
        "<system-reminder>\n"
        "Runtime environment changed:\n"
        "- cwd: (unset) → /repo\n"
        "</system-reminder>"
    )


def test_reset_is_the_only_revision_bump() -> None:
    projection = RuntimeContextProjection()
    state = RuntimeContextState(cwd="/repo")
    projection.diff_and_commit(state)
    projection.diff_and_commit(state.model_copy(update={"cwd": "/other"}))
    assert projection.revision == 0
    projection.reset()
    projection.diff_and_commit(state)
    assert projection.revision == 1


def test_unchanged_state_yields_no_reminder() -> None:
    projection = RuntimeContextProjection()
    state = RuntimeContextState(cwd="/repo", git_branch="main", active_goal="ship")
    projection.diff_and_commit(state)
    for _ in range(3):
        delta = projection.diff_and_commit(state.model_copy())
        assert delta == ContextDelta()
        assert delta.rendered_reminder is None


def test_branch_change_emits_only_that_field() -> None:
    projection = RuntimeContextProjection()
    projection.diff_and_commit(RuntimeContextState(cwd="/repo", git_branch="main"))
    delta = projection.diff_and_commit(
        RuntimeContextState(cwd="/repo", git_branch="feat/x")
    )
    assert delta.changed_fields == {"git_branch": ("main", "feat/x")}
    assert delta.rendered_reminder == (
        "<system-reminder>\n"
        "Runtime environment changed:\n"
        "- git_branch: main → feat/x\n"
        "</system-reminder>"
    )


def test_goal_and_mode_changes_emit_minimal_delta() -> None:
    projection = RuntimeContextProjection()
    projection.diff_and_commit(RuntimeContextState(cwd="/repo"))
    delta = projection.diff_and_commit(
        RuntimeContextState(
            cwd="/repo",
            active_goal="ship",
            plan_mode=True,
            sandbox_mode="seatbelt",
            extra={"ticket": "SAKE-1"},
        )
    )
    assert list(delta.changed_fields) == [
        "active_goal",
        "plan_mode",
        "sandbox_mode",
        "extra:ticket",
    ]
    assert delta.changed_fields["plan_mode"] == (None, "on")
    rendered = delta.rendered_reminder or ""
    assert "cwd" not in rendered
    assert rendered.count("\n- ") == 4


def test_field_reverting_to_unset_is_reported() -> None:
    projection = RuntimeContextProjection()
    projection.diff_and_commit(RuntimeContextState(active_goal="ship", plan_mode=True))
    delta = projection.diff_and_commit(RuntimeContextState())
    assert delta.changed_fields == {
        "active_goal": ("ship", None),
        "plan_mode": ("on", None),
    }
    assert "- active_goal: ship → (unset)" in (delta.rendered_reminder or "")


def test_reset_reanchors_full_state() -> None:
    projection = RuntimeContextProjection()
    state = RuntimeContextState(cwd="/repo", git_branch="main", active_goal="ship")
    initial = projection.diff_and_commit(state).rendered_reminder
    projection.diff_and_commit(state.model_copy(update={"git_branch": "feat/x"}))
    projection.reset()
    assert not projection.is_anchored
    delta = projection.diff_and_commit(state)
    assert delta.changed_fields == {
        "cwd": (None, "/repo"),
        "git_branch": (None, "main"),
        "active_goal": (None, "ship"),
    }
    assert delta.rendered_reminder == initial


def test_extra_keys_are_tracked_and_sorted() -> None:
    projection = RuntimeContextProjection()
    projection.diff_and_commit(RuntimeContextState(extra={"b": "2", "a": "1"}))
    delta = projection.diff_and_commit(RuntimeContextState(extra={"b": "3", "a": "1"}))
    assert delta.changed_fields == {"extra:b": ("2", "3")}
    projection.reset()
    initial = projection.diff_and_commit(
        RuntimeContextState(extra={"b": "2", "a": "1"})
    ).rendered_reminder
    assert initial is not None
    assert initial.index("extra:a") < initial.index("extra:b")


def test_build_stable_system_prompt_is_deterministic_and_separates_tail() -> None:
    build = RuntimeContextProjection.build_stable_system_prompt
    assert build(["a", "b"]) == build(["a", "b"]) == "a\n\nb"
    assert build(["a", "", "b"], dynamic_append=["tail"]) == "a\n\nb\n\ntail"
    assert build([], dynamic_append=["tail"]) == "tail"
    assert build([]) == ""
    assert build(["a"], dynamic_append=[""]) == "a"


@pytest.mark.asyncio
async def test_system_prompt_stays_byte_identical_across_state_changes() -> None:
    tape = InMemoryTape()
    tape.append_user("start")
    projection = RuntimeContextProjection()
    builder = _builder(tape, RuntimeContextState(cwd="/repo", git_branch="main"))
    builder.context_projection = projection
    reference = await _builder(tape).build()

    first = await builder.build()
    assert first.messages[0].content == _STATIC == reference.messages[0].content
    assert _reminders(first.messages) == [
        "<system-reminder>\nRuntime environment:\n- cwd: /repo\n"
        "- git_branch: main\n</system-reminder>"
    ]
    assert [m.role for m in first.messages] == [Role.SYSTEM, Role.USER, Role.USER]

    unchanged = await builder.build()
    assert unchanged.messages == first.messages
    previous = unchanged.messages

    for step, state in enumerate(
        [
            RuntimeContextState(cwd="/repo", git_branch="feat/x"),
            RuntimeContextState(cwd="/repo", git_branch="feat/x", active_goal="ship"),
            RuntimeContextState(
                cwd="/repo", git_branch="feat/x", active_goal="ship", plan_mode=True
            ),
        ]
    ):
        _assistant(tape, f"step {step}")
        builder.runtime_state = state
        context = await builder.build()
        assert context.messages[0].content == _STATIC
        reminders = _reminders(context.messages)
        assert len(reminders) == step + 2
        assert context.messages[: len(previous)] == previous
        previous = context.messages

    last = context.messages
    assert [m.content for m in last[1:4]] == [
        "start",
        _reminders(first.messages)[0],
        "step 0",
    ]
    assert "plan_mode: (unset) → on" in (last[-1].content or "")


@pytest.mark.asyncio
async def test_build_without_projection_matches_legacy_messages() -> None:
    tape = InMemoryTape()
    tape.append_user("hi")
    legacy = await _builder(tape).build()
    projection_only = await _builder(
        tape, context_projection=RuntimeContextProjection()
    ).build()
    state_only = await _builder(tape, RuntimeContextState(cwd="/repo")).build()
    assert legacy.messages == projection_only.messages == state_only.messages
    assert legacy.messages[1].content == "hi"


@pytest.mark.asyncio
async def test_build_with_default_runtime_state_injects_no_reminder() -> None:
    tape = InMemoryTape()
    tape.append_user("hi")
    legacy = await _builder(tape).build()
    builder = _builder(tape, RuntimeContextState())
    builder.context_projection = RuntimeContextProjection()
    assert (await builder.build()).messages == legacy.messages
    assert builder.reminders == []


@pytest.mark.asyncio
async def test_builder_drops_anchors_from_before_projection_reset() -> None:
    tape = InMemoryTape()
    tape.append_user("start")
    projection = RuntimeContextProjection()
    builder = _builder(
        tape, RuntimeContextState(cwd="/repo"), context_projection=projection
    )
    first = await builder.build()
    (initial,) = _reminders(first.messages)
    assert builder.reminders == [(1, initial)]

    _assistant(tape, "step 0")
    projection.reset()

    reanchored = await builder.build()
    assert builder.reminders == [(2, initial)]
    assert [m.content for m in reanchored.messages] == [
        _STATIC,
        "start",
        "step 0",
        initial,
    ]
    assert (await builder.build()).messages == reanchored.messages


@pytest.mark.asyncio
async def test_builder_reanchors_after_compaction_shortens_history() -> None:
    tape = InMemoryTape()
    tape.append_user("start")
    _assistant(tape, "step 0")
    tape.append_user("continue")
    projection = RuntimeContextProjection()
    builder = _builder(
        tape,
        RuntimeContextState(cwd="/repo", git_branch="main"),
        context_projection=projection,
    )
    first = await builder.build()
    (initial,) = _reminders(first.messages)

    _assistant(tape, "step 1")
    builder.runtime_state = RuntimeContextState(cwd="/repo", git_branch="feat/x")
    grown = await builder.build()
    assert len(_reminders(grown.messages)) == 2
    assert initial in _reminders(grown.messages)

    tape.compact_before(keep_from_id=tape.lineage()[-1].id, summary="earlier work")
    compacted = await builder.build()
    visible = tape.provider_messages()
    assert len(visible) == 2
    (reanchored,) = _reminders(compacted.messages)
    assert reanchored == (
        "<system-reminder>\nRuntime environment:\n- cwd: /repo\n"
        "- git_branch: feat/x\n</system-reminder>"
    )
    assert builder.reminders == [(2, reanchored)]
    assert projection.revision == 1
    assert [m.content for m in compacted.messages[1:]] == [
        visible[0].content,
        "step 1",
        reanchored,
    ]
    assert (await builder.build()).messages == compacted.messages


def test_tail_cap_counts_cjk_and_code_exactly_with_fallback() -> None:
    code = "def f():\n    return 1\n" * 400
    assert _count_tokens(code, _FALLBACK_MODEL) == len(code) // 4
    cjk = "你好世界\n" * 400
    assert _count_tokens(cjk, _FALLBACK_MODEL) == 1_700
    mixed = "a" * 20 + "试" * 20
    assert _count_tokens(mixed, _FALLBACK_MODEL) == 25

    capped = ContextBuilder._tail_cap(cjk, 1_000, _FALLBACK_MODEL)
    marker, _, kept = capped.partition("\n")
    kept_tokens = _count_tokens(kept, _FALLBACK_MODEL)
    assert marker == f"…[{1_700 - kept_tokens:,} earlier tokens truncated]"
    assert kept_tokens <= 1_000
    assert kept == cjk[len(cjk) - len(kept) :]
    assert ContextBuilder._tail_cap(code, 1_000, _FALLBACK_MODEL).endswith(
        "    return 1\n"
    )


def test_tail_cap_snaps_to_line_start_and_is_noop_under_cap() -> None:
    lines = "".join(f"line {i:03d} " + "x" * 40 + "\n" for i in range(200))
    capped = ContextBuilder._tail_cap(lines, 100, _FALLBACK_MODEL)
    _, _, kept = capped.partition("\n")
    assert kept.startswith("line ")
    assert kept.endswith("\n")
    assert _count_tokens(kept, _FALLBACK_MODEL) <= 100
    assert ContextBuilder._tail_cap(lines, 10_000, _FALLBACK_MODEL) == lines
    assert ContextBuilder._tail_cap("", 10, _FALLBACK_MODEL) == ""


def test_tail_cap_without_trailing_newline_keeps_exact_token_tail() -> None:
    text = "word " * 1_000
    capped = ContextBuilder._tail_cap(text, 100, _FALLBACK_MODEL)
    marker, _, kept = capped.partition("\n")
    assert marker == "…[1,150 earlier tokens truncated]"
    assert kept == text[-400:]


class _WordEncoding:
    """One token per whitespace-separated word, like a coarse BPE."""

    def encode(self, text: str, **_: object) -> list[int]:
        return [len(word) for word in text.split()]


@pytest.fixture
def fake_tiktoken(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("tiktoken")
    module.get_encoding = lambda _name: _WordEncoding()
    module.encoding_for_model = lambda _model: _WordEncoding()
    monkeypatch.setitem(sys.modules, "tiktoken", module)
    _tiktoken_encoding.cache_clear()
    _count_tokens.cache_clear()
    yield
    _tiktoken_encoding.cache_clear()
    _count_tokens.cache_clear()


def test_tail_cap_uses_tiktoken_when_available(
    fake_tiktoken: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "sake.agent.runtime.tokens._looks_like_openai_model", lambda _model: True
    )
    text = "\n".join(f"token{i} w w w" for i in range(400))
    assert _count_tokens(text, "gpt-4o") == 1_600
    capped = ContextBuilder._tail_cap(text, 401, "gpt-4o")
    marker, _, kept = capped.partition("\n")
    assert marker == "…[1,200 earlier tokens truncated]"
    assert _count_tokens(kept, "gpt-4o") == 400
    assert kept.startswith("token300 ")
