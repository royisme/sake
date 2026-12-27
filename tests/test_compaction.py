"""Tests for compaction features.

Covers:
  - Pure extract/tape unit tests (no provider needed): tests 1-14
  - Harness integration tests (build_app_runtime + FakeProvider): tests 15-25
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake.agent.runtime.compaction.extract import (
    ExtractCompactor,
    Sections,
    extract_commits,
    extract_files,
    extract_goal,
    extract_manifest,
    merge_sections,
    parse_sections,
    render_sections,
)
from sake.agent.runtime.compaction.llm import LLMCompactor
from sake.agent.runtime.tape import (
    _PRUNE_PLACEHOLDER,
    InMemoryTape,
    TapeEntry,
    TapeEntryKind,
)
from sake.agent.runtime.types import CompactPolicy
from sake.agent.tools import ToolResult
from sake.app.build import build_app_runtime
from sake.provider.client import ProviderClient
from sake.provider.exceptions import LlmError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore

# ---------------------------------------------------------------------------
# Local helpers (mirrors test_app_runtime.py convention)
# ---------------------------------------------------------------------------


class FakeProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        from sake.provider.types.provider_config import ProviderConfig

        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        return self.responses.pop(0)

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        yield StreamEvent(type="text", delta="done")
        yield StreamEvent(type="done", response=self.responses.pop(0))

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _response(content: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            ),
        ],
    )


def _tool_call(
    call_id: str,
    name: str,
    arguments: str,
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def _assistant_entry_with_tool_calls(
    entry_id: int,
    tool_calls: list[ChatCompletionMessageToolCall],
    *,
    parent_id: int | None = None,
) -> TapeEntry:
    """Build an ASSISTANT TapeEntry containing the given tool calls."""
    return TapeEntry(
        id=entry_id,
        kind=TapeEntryKind.ASSISTANT,
        payload={
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            },
            "finish_reason": "tool_calls",
        },
        parent_id=parent_id,
    )


def _user_entry(
    entry_id: int, content: str, *, parent_id: int | None = None
) -> TapeEntry:
    return TapeEntry(
        id=entry_id,
        kind=TapeEntryKind.USER,
        payload={"content": content},
        parent_id=parent_id,
    )


# ---------------------------------------------------------------------------
# PURE extract/tape unit tests (no provider needed)
# ---------------------------------------------------------------------------


# 1. edit → Modified, write → Created, read → Read
def test_extract_files_from_write_edit_tool_calls() -> None:
    entries = [
        _assistant_entry_with_tool_calls(
            1,
            [
                _tool_call("c1", "edit", json.dumps({"path": "a.py"})),
                _tool_call("c2", "write", json.dumps({"path": "b.py"})),
                _tool_call("c3", "read", json.dumps({"path": "c.py"})),
            ],
        ),
    ]
    modified, created, read = extract_files(entries)
    assert "a.py" in modified
    assert "b.py" in created
    assert "c.py" in read
    # categories must be disjoint
    assert "a.py" not in created and "a.py" not in read
    assert "b.py" not in modified and "b.py" not in read
    assert "c.py" not in modified and "c.py" not in created


# 2. Same path written then edited → Modified wins over Created
def test_extract_modified_wins_over_created_for_same_path() -> None:
    entries = [
        _assistant_entry_with_tool_calls(
            1,
            [
                _tool_call("c1", "write", json.dumps({"path": "x.py"})),
                _tool_call("c2", "edit", json.dumps({"path": "x.py"})),
            ],
        ),
    ]
    modified, created, read = extract_files(entries)
    assert "x.py" in modified
    assert "x.py" not in created
    assert "x.py" not in read


# 3. git commit -m "msg" → captured; git commit -F file → NOT captured
def test_extract_commits_from_bash_git_commands() -> None:
    entries = [
        _assistant_entry_with_tool_calls(
            1,
            [
                _tool_call(
                    "c1",
                    "bash",
                    json.dumps({"cmd": 'git commit -m "initial setup"'}),
                ),
                _tool_call(
                    "c2",
                    "bash",
                    json.dumps({"cmd": "git commit -F /tmp/message.txt"}),
                ),
            ],
        ),
    ]
    commits = extract_commits(entries)
    assert "initial setup" in commits
    # -F form should NOT be captured
    assert not any("message.txt" in c for c in commits)
    assert len(commits) == 1


# 4. First USER entry lines → goal, capped at 8
def test_extract_session_goal_from_first_user_turn() -> None:
    # 10 lines — only first 8 should be returned
    content = "\n".join(f"line {i}" for i in range(10))
    entries = [_user_entry(1, content)]
    goal = extract_goal(entries)
    assert len(goal) == 8
    assert goal[0] == "line 0"
    assert goal[7] == "line 7"


# 5. No tool calls → extract_manifest returns ""
def test_extract_manifest_empty_when_no_tool_calls() -> None:
    entries = [_user_entry(1, "just a user message")]
    assert extract_manifest(entries) == ""


# 6. extract_manifest with files and commits
def test_extract_manifest_includes_files_and_commits() -> None:
    entries = [
        _assistant_entry_with_tool_calls(
            1,
            [
                _tool_call("c1", "edit", json.dumps({"path": "src/main.py"})),
                _tool_call(
                    "c2",
                    "bash",
                    json.dumps({"cmd": 'git commit -m "add main module"'}),
                ),
            ],
        ),
    ]
    manifest = extract_manifest(entries)
    assert "[Files And Changes]" in manifest
    assert "[Commits]" in manifest
    assert "src/main.py" in manifest
    assert "add main module" in manifest


# 7. merge_sections unions + dedups paths per category
def test_merge_dedups_file_paths_across_compactions() -> None:
    prev = Sections(
        modified=["a.py", "b.py"],
        created=["c.py"],
        read=["d.py"],
    )
    fresh = Sections(
        modified=["b.py", "e.py"],  # b.py already in prev.modified
        created=["f.py"],
        read=["d.py", "g.py"],  # d.py already in prev.read
    )
    merged = merge_sections(prev, fresh)
    assert merged.modified == ["a.py", "b.py", "e.py"]
    assert "b.py" in merged.modified
    assert merged.modified.count("b.py") == 1  # no dup
    # created: f.py from fresh, c.py from prev; both disjoint from modified
    assert "c.py" in merged.created
    assert "f.py" in merged.created
    # read: deduped d.py, g.py; not in modified/created
    assert "d.py" in merged.read
    assert merged.read.count("d.py") == 1


# 8. merge_sections caps goal at 8, keeping newest
def test_merge_caps_goal_lines_dropping_oldest() -> None:
    prev_goals = [f"old goal {i}" for i in range(8)]
    fresh_goals = ["new goal A", "new goal B"]
    prev = Sections(goal=prev_goals)
    fresh = Sections(goal=fresh_goals)
    merged = merge_sections(prev, fresh)
    assert len(merged.goal) == 8
    # newest lines kept: fresh goals should be present
    assert "new goal A" in merged.goal
    assert "new goal B" in merged.goal
    # oldest old goals dropped
    assert "old goal 0" not in merged.goal
    assert "old goal 1" not in merged.goal


# 9. outstanding is fresh-only (merge drops previous.outstanding)
def test_outstanding_context_is_fresh_only() -> None:
    prev = Sections(outstanding=["old blocker: broken build"])
    fresh = Sections(outstanding=["new error: test failing"])
    merged = merge_sections(prev, fresh)
    assert "new error: test failing" in merged.outstanding
    assert "old blocker: broken build" not in merged.outstanding


# 10. render_sections → parse_sections roundtrip preserves files, goal, commits
def test_parse_sections_roundtrip() -> None:
    original = Sections(
        goal=["implement feature X", "write tests for it"],
        modified=["src/feat.py"],
        created=["tests/test_feat.py"],
        read=["docs/spec.md"],
        commits=["feat: implement X"],
        outstanding=[],
    )
    text = render_sections(original)
    restored = parse_sections(text)
    assert restored.goal == original.goal
    assert "src/feat.py" in restored.modified
    assert "tests/test_feat.py" in restored.created
    assert "docs/spec.md" in restored.read
    assert "feat: implement X" in restored.commits


# 11. ExtractCompactor.summarize is deterministic
@pytest.mark.asyncio
async def test_extract_summary_is_deterministic() -> None:
    entries = [
        _user_entry(1, "build a feature"),
        _assistant_entry_with_tool_calls(
            2,
            [_tool_call("c1", "edit", json.dumps({"path": "src/feat.py"}))],
            parent_id=1,
        ),
    ]
    compactor = ExtractCompactor()
    result1 = await compactor.summarize(entries, previous_summary=None)
    result2 = await compactor.summarize(entries, previous_summary=None)
    assert result1 == result2


# 12. Malformed tool calls (missing name, non-JSON args) don't crash extract_files
def test_iter_tool_calls_skips_malformed() -> None:
    entries = [
        TapeEntry(
            id=1,
            kind=TapeEntryKind.ASSISTANT,
            payload={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        # missing "name"
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"arguments": '{"path": "a.py"}'},
                        },
                        # non-JSON arguments
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "edit",
                                "arguments": "NOT JSON {{{",
                            },
                        },
                        # valid call to ensure the function still processes it
                        {
                            "id": "c3",
                            "type": "function",
                            "function": {
                                "name": "edit",
                                "arguments": '{"path": "b.py"}',
                            },
                        },
                    ],
                },
                "finish_reason": "tool_calls",
            },
        ),
    ]
    # Should not raise; only the valid call should produce a path
    modified, _created, _read = extract_files(entries)
    assert "b.py" in modified
    # malformed ones should be silently skipped
    assert len(modified) == 1


# 13. mark_pruned replaces old tool result body; recent stays intact; id preserved
def test_mark_pruned_replaces_old_tool_result_body() -> None:
    tape = InMemoryTape()
    tape.append_user("user question")
    old_result = ToolResult(
        tool_call_id="tc-old",
        tool_name="bash",
        status="ok",
        content="old large output",
    )
    tape.append_tool_result(old_result)
    boundary_entry = tape.entries[-1]
    boundary_id = boundary_entry.id + 1  # mark everything before next entry

    tape.append_user("another turn")
    new_result = ToolResult(
        tool_call_id="tc-new",
        tool_name="bash",
        status="ok",
        content="recent output",
    )
    tape.append_tool_result(new_result)

    tape.mark_pruned(boundary_id)

    provider_entries = tape.provider_entries()
    tool_results = [e for e in provider_entries if e.kind == TapeEntryKind.TOOL_RESULT]

    # find old vs new
    old_pe = next(e for e in tool_results if e.payload.get("tool_call_id") == "tc-old")
    new_pe = next(e for e in tool_results if e.payload.get("tool_call_id") == "tc-new")

    assert old_pe.payload["content"] == _PRUNE_PLACEHOLDER
    assert old_pe.payload["tool_call_id"] == "tc-old"  # preserved
    assert new_pe.payload["content"] == "recent output"  # not pruned


# 14. mark_pruned never mutates raw tape — only provider_entries shows placeholder
def test_prune_never_mutates_raw_tape() -> None:
    tape = InMemoryTape()
    tape.append_user("turn one")
    result = ToolResult(
        tool_call_id="tc1",
        tool_name="bash",
        status="ok",
        content="original content",
    )
    entry = tape.append_tool_result(result)
    raw_id = entry.id

    tape.mark_pruned(raw_id + 1)

    # raw tape entry is untouched
    raw_entry = next(e for e in tape.entries if e.id == raw_id)
    assert raw_entry.payload["content"] == "original content"

    # provider_entries shows placeholder
    pe = next(
        e
        for e in tape.provider_entries()
        if e.kind == TapeEntryKind.TOOL_RESULT and e.id == raw_id
    )
    assert pe.payload["content"] == _PRUNE_PLACEHOLDER


# ---------------------------------------------------------------------------
# HARNESS integration tests (use build_app_runtime + FakeProvider)
# ---------------------------------------------------------------------------


# 15. Default compactor (no injected compactor) calls provider
@pytest.mark.asyncio
async def test_default_compactor_is_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("SUMMARY")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    for i in range(6):
        runtime.session.tape.append_user(f"turn {i}")

    result = await runtime.compact()

    assert provider.calls, "LLM compactor should have called the provider"
    assert "Compacted" in result


# 16. Injected RecordingCompactor is used instead of provider
@pytest.mark.asyncio
async def test_compact_uses_injected_compactor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class RecordingCompactor:
        def __init__(self) -> None:
            self.call_count = 0

        async def summarize(
            self,
            entries: list[TapeEntry],
            *,
            previous_summary: str | None,
        ) -> str:
            self.call_count += 1
            return "FAKE"

    provider = FakeProvider([])  # no responses needed
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    compactor = RecordingCompactor()
    runtime.compactor = compactor
    for i in range(6):
        runtime.session.tape.append_user(f"turn {i}")

    await runtime.compact()

    assert provider.calls == [], "Injected compactor should bypass provider"
    assert compactor.call_count == 1
    # The compaction entry content should contain "FAKE"
    compaction_entries = [
        e for e in runtime.session.tape.entries if e.kind == TapeEntryKind.COMPACTION
    ]
    assert compaction_entries, "A compaction entry should be appended"
    assert "FAKE" in compaction_entries[0].payload["content"]


# 17. Second compaction passes previous summary in messages (preserve-and-extend)
@pytest.mark.asyncio
async def test_llm_compactor_uses_previous_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("S1"), _response("S2")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    # Append enough turns so first compaction folds some, leaving keep_recent=4
    for i in range(6):
        runtime.session.tape.append_user(f"turn {i}")

    # First compaction
    await runtime.compact()
    assert provider.calls, "First compact should call provider"

    # Add more turns so a second compaction has something to fold
    for i in range(6, 12):
        runtime.session.tape.append_user(f"turn {i}")

    # Second compaction
    await runtime.compact(force=True)

    # The second provider call's messages should include <previous-summary>
    second_messages = provider.calls[1]["messages"]
    all_content = " ".join(str(m.content or "") for m in second_messages)
    assert "<previous-summary>" in all_content, (
        "Second compaction should pass previous summary wrapped in <previous-summary>"
    )


# 18. LLM summary appends file manifest when edit tool calls exist
@pytest.mark.asyncio
async def test_llm_summary_appends_file_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("SUMMARY")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    # Build a realistic sequence: early user + assistant edit (will be in old),
    # then enough trailing user turns so keep_recent=4 leaves the edit in old.
    runtime.session.tape.append_user("task: refactor a.py")

    edit_response = CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="c1",
                            type="function",
                            function=Function(
                                name="edit",
                                arguments='{"path": "a.py"}',
                            ),
                        )
                    ],
                ),
            )
        ]
    )
    runtime.session.tape.append_assistant_response(edit_response)

    # Add 6 more user turns so the early entries fall before the split point
    for i in range(6):
        runtime.session.tape.append_user(f"follow-up {i}")

    result = await runtime.compact()

    assert "Compacted" in result
    compaction_entries = [
        e for e in runtime.session.tape.entries if e.kind == TapeEntryKind.COMPACTION
    ]
    assert compaction_entries
    content = compaction_entries[0].payload["content"]
    assert "[Files And Changes]" in content
    assert "a.py" in content


# 19. compact_at_context_fraction scales with model window
def test_fraction_trigger_scales_with_model_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
    )
    runtime.session.config.compact_policy = CompactPolicy(
        compact_at_context_fraction=0.5,
    )

    runtime.model = "claude-opus-4-8"
    assert runtime._raw_compact_threshold() == 500_000  # 1_000_000 * 0.5

    runtime.model = "gemini-2.5-pro"
    assert runtime._raw_compact_threshold() == 524_288  # 1_048_576 * 0.5


# 20. fraction=None, idle_compact_at_tokens set → uses fixed threshold
def test_fraction_none_uses_fixed_idle_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
    )
    runtime.session.config.compact_policy = CompactPolicy(
        compact_at_context_fraction=None,
    )
    runtime.session.config.idle_compact_at_tokens = 12345

    assert runtime._raw_compact_threshold() == 12345


# 21. Unknown model falls back to _DEFAULT_CONTEXT_WINDOW (200_000)
def test_unknown_model_falls_back_to_default_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
    )
    runtime.session.config.compact_policy = CompactPolicy(
        compact_at_context_fraction=0.5,
    )
    runtime.model = "no-such-model"

    assert runtime._raw_compact_threshold() == 100_000  # 200_000 * 0.5


# 22. prune_tool_output reclaims tokens, records event; shows placeholder
@pytest.mark.asyncio
async def test_prune_tool_output_reclaims_and_records_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
    )
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=10,  # protect only the most recent ~10 tokens
        prune_minimum_tokens=1,  # any prunable volume above 0 is enough
    )

    # Append several large tool results
    for i in range(5):
        runtime.session.tape.append_user(f"turn {i}")
        result = ToolResult(
            tool_call_id=f"tc{i}",
            tool_name="bash",
            status="ok",
            content="x" * 400,  # ~100 tokens each
        )
        runtime.session.tape.append_tool_result(result)

    stats = runtime.prune_tool_output()

    assert stats["pruned_results"] > 0, "Should have pruned some results"

    event_types = [
        e.payload.get("type")
        for e in runtime.session.tape.entries
        if e.kind == TapeEntryKind.EVENT
    ]
    assert "tool_output_pruned" in event_types

    # provider_entries should show placeholder for pruned entries
    provider_entries = runtime.session.tape.provider_entries()
    pruned_pe = [
        e
        for e in provider_entries
        if e.kind == TapeEntryKind.TOOL_RESULT
        and e.payload.get("content") == _PRUNE_PLACEHOLDER
    ]
    assert pruned_pe, "At least one pruned tool result should show placeholder"


# 22b. sticky allowlist survives the blanket id threshold: an old skill result
# stays intact while a newer bash result (past the protect budget) is pruned.
def test_prune_tool_output_preserves_sticky_skill_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
    )
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=0,
        prune_minimum_tokens=1,
    )
    tape = runtime.session.tape
    tape.append_user("load the skill first")
    skill_body = "SKILL BODY: " + "s" * 400
    tape.append_tool_result(
        ToolResult(
            tool_call_id="tc-skill",
            tool_name="skill",
            status="ok",
            content=skill_body,
        )
    )
    tape.append_user("now run something verbose")
    tape.append_tool_result(
        ToolResult(
            tool_call_id="tc-bash",
            tool_name="bash",
            status="ok",
            content="b" * 400,
        )
    )

    stats = runtime.prune_tool_output()

    assert stats["pruned_results"] >= 1
    by_call = {
        entry.payload.get("tool_call_id"): entry
        for entry in tape.provider_entries()
        if entry.kind == TapeEntryKind.TOOL_RESULT
    }
    assert by_call["tc-skill"].payload["content"] == skill_body
    assert by_call["tc-bash"].payload["content"] == _PRUNE_PLACEHOLDER


# 23. prune skipped when prunable volume is below prune_minimum_tokens
def test_prune_skipped_below_minimum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
    )
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=0,
        prune_minimum_tokens=1_000_000,  # huge threshold → no prune
    )
    for i in range(3):
        runtime.session.tape.append_user(f"turn {i}")
        result = ToolResult(
            tool_call_id=f"tc{i}",
            tool_name="bash",
            status="ok",
            content="small output",
        )
        runtime.session.tape.append_tool_result(result)

    stats = runtime.prune_tool_output()

    assert stats == {"pruned_results": 0, "pruned_tokens": 0}
    event_types = [
        e.payload.get("type")
        for e in runtime.session.tape.entries
        if e.kind == TapeEntryKind.EVENT
    ]
    assert "tool_output_pruned" not in event_types


@pytest.mark.asyncio
async def test_idle_compact_prunes_when_only_the_reserve_crosses_the_prune_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=500,
        prune_minimum_tokens=500,
        reserve_tokens=8_000,
    )
    tape = runtime.session.tape
    tape.append_user("turn")
    tape.append_tool_result(
        ToolResult(
            tool_call_id="tc-big",
            tool_name="bash",
            status="ok",
            content="x" * 20_000,
        )
    )
    tape.append_tool_result(
        ToolResult(
            tool_call_id="tc-small",
            tool_name="bash",
            status="ok",
            content="y" * 4_000,
        )
    )
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"},
    )
    estimate = runtime.estimate_context_tokens()
    runtime.session.config.idle_compact_at_tokens = estimate + 8_000 - 500

    await runtime._maybe_idle_compact()

    event_types = [
        e.payload.get("type")
        for e in runtime.session.tape.entries
        if e.kind == TapeEntryKind.EVENT
    ]
    assert "tool_output_pruned" in event_types
    assert "idle_compact" not in event_types
    assert "compaction.failed" not in event_types
    assert not any(e.kind == TapeEntryKind.COMPACTION for e in tape.entries)
    assert provider.calls == []


# 24. ExtractCompactor end-to-end: no provider call; content has structure
@pytest.mark.asyncio
async def test_extract_compactor_end_to_end_no_provider_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])  # no responses — must not be called
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.compactor = ExtractCompactor()

    # Append user goal
    runtime.session.tape.append_user("implement the authentication module")

    # Append assistant response with an edit tool call
    edit_response = CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="c1",
                            type="function",
                            function=Function(
                                name="edit",
                                arguments='{"path": "auth.py"}',
                            ),
                        )
                    ],
                ),
            )
        ]
    )
    runtime.session.tape.append_assistant_response(edit_response)

    # Add more user turns so there's enough to compact
    for i in range(5):
        runtime.session.tape.append_user(f"follow up turn {i}")

    result = await runtime.compact()

    assert "Compacted" in result
    assert provider.calls == [], "ExtractCompactor must not call the provider"

    compaction_entries = [
        e for e in runtime.session.tape.entries if e.kind == TapeEntryKind.COMPACTION
    ]
    assert compaction_entries
    content = compaction_entries[0].payload["content"]
    assert "[Files And Changes]" in content or "[Session Goal]" in content


# A-P4: resolve_compactor honours the THINKING role slot
def test_resolve_compactor_uses_thinking_slot_when_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the thinking slot is assigned, resolve_compactor builds an
    LLMCompactor with the thinking client+model, not the session's own."""
    from sake.agent.harness.compaction_flow import resolve_compactor
    from sake.agent.runtime.compaction import LLMCompactor

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    session_provider = FakeProvider([])
    thinking_provider = FakeProvider([])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=session_provider,
    )
    runtime.profile = "anthropic"
    runtime.model = "claude-opus-4-8"
    runtime.role_models = {"thinking": "google@gemini-2.5-pro"}

    seen: list[tuple[str, str | None]] = []

    def fake_factory(name: str, model: str | None = None) -> object:
        seen.append((name, model))
        return thinking_provider

    runtime.client_for_profile_fn = fake_factory
    compactor = resolve_compactor(runtime)
    assert isinstance(compactor, LLMCompactor)
    assert compactor._provider is thinking_provider
    assert compactor._model == "gemini-2.5-pro"


def test_resolve_compactor_unset_thinking_uses_session_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the thinking slot is unset, resolve_compactor falls back to the
    session's own provider+model (zero behaviour change)."""
    from sake.agent.harness.compaction_flow import resolve_compactor
    from sake.agent.runtime.compaction import LLMCompactor

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.profile = "anthropic"
    runtime.model = "claude-opus-4-8"
    # role_models empty → thinking unassigned
    compactor = resolve_compactor(runtime)
    assert isinstance(compactor, LLMCompactor)
    assert compactor._provider is provider
    assert compactor._model == "claude-opus-4-8"


# 25. compaction event records compactor and merged_previous keys
@pytest.mark.asyncio
async def test_compaction_event_records_compactor_and_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("SUMMARY")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    for i in range(6):
        runtime.session.tape.append_user(f"turn {i}")

    await runtime.compact()

    compaction_events = [
        e
        for e in runtime.session.tape.entries
        if e.kind == TapeEntryKind.EVENT and e.payload.get("type") == "compaction"
    ]
    assert compaction_events, "A 'compaction' event must be appended"
    data = compaction_events[0].payload.get("data", {})
    assert "compactor" in data, "Event data must include 'compactor' key"
    assert "merged_previous" in data, "Event data must include 'merged_previous' key"


# the real memory tool names are sticky, so their old results survive prune.
def test_prune_tool_output_preserves_memory_tool_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
    )
    runtime.session.config.compact_policy = CompactPolicy(prune_protect_tokens=0)
    tape = runtime.session.tape
    names = ["memory_search", "memory_save", "memory_forget", "bash"]
    for name in names:
        tape.append_user(f"run {name}")
        tape.append_tool_result(
            ToolResult(
                tool_call_id=name, tool_name=name, status="ok", content="m" * 400
            )
        )

    runtime.prune_tool_output(force=True)

    contents = {
        entry.payload.get("tool_call_id"): entry.payload.get("content")
        for entry in tape.provider_entries()
        if entry.kind == TapeEntryKind.TOOL_RESULT
    }
    for name in ("memory_search", "memory_save", "memory_forget"):
        assert contents[name] == "m" * 400
    assert contents["bash"] == _PRUNE_PLACEHOLDER


# the trailing unread tool-call batch survives normal prune even over budget.
def test_prune_tool_output_protects_latest_parallel_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
    )
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=150,
        prune_minimum_tokens=0,
    )
    tape = runtime.session.tape
    for turn, call_ids in (("old", ["o1", "o2"]), ("new", ["n1", "n2", "n3", "n4"])):
        tape.append_user(turn)
        calls = [_tool_call(call_id, "bash", "{}") for call_id in call_ids]
        tape.append_assistant_response(
            CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.TOOL_CALLS,
                        message=Message(role=Role.ASSISTANT, tool_calls=calls),
                    )
                ]
            )
        )
        for call_id in call_ids:
            tape.append_tool_result(
                ToolResult(
                    tool_call_id=call_id,
                    tool_name="bash",
                    status="ok",
                    content="x" * 400,
                )
            )

    stats = runtime.prune_tool_output()

    contents = {
        entry.payload["tool_call_id"]: entry.payload["content"]
        for entry in tape.provider_entries()
        if entry.kind == TapeEntryKind.TOOL_RESULT
    }
    assert stats["pruned_results"] == 2
    assert [contents[i] for i in ("n1", "n2", "n3", "n4")] == ["x" * 400] * 4
    assert [contents[i] for i in ("o1", "o2")] == [_PRUNE_PLACEHOLDER] * 2


# overflow recovery (force=True) can still prune inside an oversized latest batch.
def test_prune_tool_output_force_can_shrink_oversized_latest_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
    )
    runtime.session.config.compact_policy = CompactPolicy(prune_protect_tokens=150)
    tape = runtime.session.tape
    tape.append_user("read big files")
    calls = [_tool_call(cid, "read", "{}") for cid in ("b1", "b2", "b3")]
    tape.append_assistant_response(
        CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.TOOL_CALLS,
                    message=Message(role=Role.ASSISTANT, tool_calls=calls),
                )
            ]
        )
    )
    for cid in ("b1", "b2", "b3"):
        tape.append_tool_result(
            ToolResult(
                tool_call_id=cid, tool_name="read", status="ok", content="z" * 800
            )
        )

    stats = runtime.prune_tool_output(force=True)

    contents = {
        entry.payload["tool_call_id"]: entry.payload["content"]
        for entry in tape.provider_entries()
        if entry.kind == TapeEntryKind.TOOL_RESULT
    }
    assert stats["pruned_results"] == 2
    assert contents["b3"] == "z" * 800
    assert contents["b1"] == _PRUNE_PLACEHOLDER
    assert contents["b2"] == _PRUNE_PLACEHOLDER


# once the assistant has replied, an earlier tool batch is no longer protected.
def test_prune_tool_output_releases_batch_after_assistant_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
    )
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=0,
        prune_minimum_tokens=0,
    )
    tape = runtime.session.tape
    tape.append_user("inspect")
    calls = [_tool_call("c1", "bash", "{}"), _tool_call("c2", "bash", "{}")]
    tape.append_assistant_response(
        CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.TOOL_CALLS,
                    message=Message(role=Role.ASSISTANT, tool_calls=calls),
                )
            ]
        )
    )
    for cid in ("c1", "c2"):
        tape.append_tool_result(
            ToolResult(
                tool_call_id=cid, tool_name="bash", status="ok", content="y" * 400
            )
        )
    tape.append_assistant_response(
        CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.STOP,
                    message=Message(role=Role.ASSISTANT, content="Done reading."),
                )
            ]
        )
    )

    stats = runtime.prune_tool_output()

    assert stats["pruned_results"] == 2


# auto_10x routing between the cached-prefix and incremental prompts.
class _ScriptedClient(ProviderClient):
    def __init__(self, *outcomes: CompletionResponse | LlmError) -> None:
        super().__init__(ProviderConfig())
        self.outcomes = list(outcomes)
        self.calls: list[list[MessageInput]] = []

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append(messages)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, LlmError):
            raise outcome
        return outcome

    def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        raise NotImplementedError


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("previous_summary", "prefix_chars", "delta_chars", "mode"),
    [
        (None, 400_000, 40, "prefix"),
        ("earlier facts", 400, 40_000, "prefix"),
        ("earlier facts", 400_000, 40, "incremental"),
        ("earlier facts", 400, 0, "incremental"),
        (None, 0, 40, "incremental"),
    ],
)
async def test_llm_compactor_auto_10x_routing(
    previous_summary: str | None,
    prefix_chars: int,
    delta_chars: int,
    mode: str,
) -> None:
    client = _ScriptedClient(_response("SUMMARY"))
    compactor = LLMCompactor(client, "m", "sys")
    prefix = [Message(role=Role.USER, content="p" * prefix_chars)]

    out = await compactor.summarize(
        [_user_entry(1, "d" * delta_chars)] if delta_chars else [],
        previous_summary=previous_summary,
        prefix_messages=prefix if prefix_chars else None,
    )

    assert out.startswith("SUMMARY")
    assert compactor.last_mode == mode
    assert compactor.last_prefix_fallback is None
    assert len(client.calls) == 1
    first = client.calls[0][0]
    assert isinstance(first, Message)
    assert first.role == (Role.USER if mode == "prefix" else Role.SYSTEM)


@pytest.mark.asyncio
@pytest.mark.parametrize("previous_summary", [None, "earlier facts"])
async def test_llm_compactor_prefix_error_falls_back(
    previous_summary: str | None,
) -> None:
    client = _ScriptedClient(LlmError("boom"), _response("SUMMARY"))
    compactor = LLMCompactor(client, "m", "sys")

    await compactor.summarize(
        [_user_entry(1, "d" * 4_000)],
        previous_summary=previous_summary,
        prefix_messages=[Message(role=Role.USER, content="p")],
    )

    assert compactor.last_mode == "prefix_fallback"
    assert compactor.last_prefix_fallback == "LlmError: boom"
    assert len(client.calls) == 2
