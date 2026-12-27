"""Integration tests for tape-anchored memory projection and cache stability."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake import config
from sake.agent.runtime import TapeEntryKind
from sake.agent.runtime.compaction.extract import ExtractCompactor
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.provider.clients.anthropic import AnthropicProvider
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    ProviderConfig,
    Role,
    StreamEvent,
)
from sake.provider.types.tool import normalize_tool_specs
from sake.session import FileTapeStore


class RecordingProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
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
        resp = self.responses.pop(0)
        text = resp.choices[0].message.content or ""
        if text:
            yield StreamEvent(type="text", delta=text)
        yield StreamEvent(type="done", response=resp)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _resp(
    content: str = "",
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=(
                    FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
                ),
                message=Message(
                    role=Role.ASSISTANT,
                    content=content,
                    tool_calls=tool_calls,
                ),
            )
        ]
    )


def _tool_call(
    call_id: str, name: str, args: dict[str, Any]
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


def _anthropic_wire(
    provider: AnthropicProvider, call: dict[str, Any]
) -> dict[str, Any]:
    tools = call["kwargs"].get("tools", [])
    prepared = provider._prepare_kwargs(
        {"tools": tools}, model=provider.resolve_model(), stream=True
    )
    system_msg, converted = provider.converter.convert_request(call["messages"])
    marked = provider._mark_message_cache_breakpoint(converted)
    return {
        "system": provider._cached_system(system_msg) if system_msg else [],
        "tools": prepared.get("tools", []),
        "messages": marked,
    }


def _openai_wire(
    converter: OpenAICompliantMessageConverter, call: dict[str, Any]
) -> dict[str, Any]:
    return {
        "tools": normalize_tool_specs(call["kwargs"].get("tools", [])),
        "messages": converter.convert_request(call["messages"]),
    }


@pytest.mark.asyncio
async def test_wire_prefix_stable_across_turns_and_midrun_task_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    provider = RecordingProvider(
        [
            _resp(
                "Creating task.",
                tool_calls=[
                    _tool_call(
                        "tc_1", "task", {"action": "create", "summary": "Verify wire"}
                    )
                ],
            ),
            _resp(
                "Completing task.",
                tool_calls=[
                    _tool_call("tc_2", "task", {"action": "complete", "id": "T1"})
                ],
            ),
            _resp("Pytest answer."),
            _resp("Ruff answer."),
        ]
    )
    config.record_trust(tmp_path, trusted=True)
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    assert runtime.memory_store is not None
    assert runtime.memory_provider is not None
    await runtime.memory_store.promote(
        "pytest-uv", "pytest suite", "Use `uv run pytest` for tests.", ["pytest"]
    )
    await runtime.memory_store.promote(
        "ruff-lint",
        "ruff lint formatter",
        "Apply `uv tool ruff check --fix` for formatting.",
        ["lint"],
    )
    await runtime.memory_provider.reconcile()

    await runtime.submit_user("pytest suite")
    await runtime.submit_user("ruff lint formatter")

    assert len(provider.calls) == 4

    anthropic = AnthropicProvider(
        ProviderConfig(
            provider="anthropic", api_key="test-key", model="claude-sonnet-4-6"
        )
    )
    openai = OpenAICompliantMessageConverter()

    a0 = _anthropic_wire(anthropic, provider.calls[0])
    a1 = _anthropic_wire(anthropic, provider.calls[1])
    a2 = _anthropic_wire(anthropic, provider.calls[2])
    a3 = _anthropic_wire(anthropic, provider.calls[3])

    assert (
        json.dumps(a0["system"])
        == json.dumps(a1["system"])
        == json.dumps(a2["system"])
        == json.dumps(a3["system"])
    )
    assert (
        json.dumps(a0["tools"])
        == json.dumps(a1["tools"])
        == json.dumps(a2["tools"])
        == json.dumps(a3["tools"])
    )
    assert a0["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert a0["tools"][-1]["cache_control"] == {"type": "ephemeral"}

    # Turn 1 USER attachment stays anchored byte-for-byte in Turn 2.
    assert a1["messages"][0]["content"] == a3["messages"][0]["content"]
    assert "Durable project memory lessons" in a3["messages"][0]["content"]
    assert "Use `uv run pytest` for tests." in a3["messages"][0]["content"]
    turn2_user_text = a3["messages"][-1]["content"]
    if isinstance(turn2_user_text, list):
        turn2_user_text = turn2_user_text[0]["text"]
    assert "Durable project memory lessons" not in turn2_user_text
    assert "Use `uv run pytest` for tests." not in turn2_user_text
    assert "Apply `uv tool ruff check --fix` for formatting." in turn2_user_text

    o0 = _openai_wire(openai, provider.calls[0])
    o1 = _openai_wire(openai, provider.calls[1])
    o2 = _openai_wire(openai, provider.calls[2])
    o3 = _openai_wire(openai, provider.calls[3])
    assert (
        json.dumps(o0["tools"])
        == json.dumps(o1["tools"])
        == json.dumps(o2["tools"])
        == json.dumps(o3["tools"])
    )
    assert (
        o0["messages"][0] == o1["messages"][0] == o2["messages"][0] == o3["messages"][0]
    )
    assert (
        o0["messages"][1] == o1["messages"][1] == o2["messages"][1] == o3["messages"][1]
    )


@pytest.mark.asyncio
async def test_invalidation_on_delete_hash_change_and_trust_revocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    config.record_trust(tmp_path, trusted=True)
    provider = RecordingProvider([_resp("Turn 1 ok."), _resp("Turn 2 ok.")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    assert runtime.memory_store is not None
    assert runtime.memory_provider is not None
    await runtime.memory_store.promote(
        "alpha-rule", "alpha topic", "Alpha v1 rule.", ["alpha"]
    )
    await runtime.memory_store.promote(
        "beta-rule", "beta topic", "Beta persistent rule.", ["beta"]
    )
    await runtime.memory_provider.reconcile()

    await runtime.submit_user("tell me alpha topic and beta topic")
    ctx_initial = await runtime.session.build_context()
    assert "Alpha v1 rule." in (ctx_initial.messages[1].content or "")
    assert "Beta persistent rule." in (ctx_initial.messages[1].content or "")

    # Edit alpha -> content_hash changes -> Turn 1 no longer projects stale Alpha v1.
    await runtime.memory_store.upsert(
        "alpha-rule", "alpha topic", "Alpha v2 rule.", ["alpha"]
    )
    ctx_edited = await runtime.session.build_context()
    assert "Alpha v1 rule." not in (ctx_edited.messages[1].content or "")
    assert "Alpha v2 rule." not in (ctx_edited.messages[1].content or "")
    assert "Beta persistent rule." in (ctx_edited.messages[1].content or "")

    # Because Turn 1's alpha-rule ref is now invalid, Turn 2 can re-recall Alpha v2.
    await runtime.memory_provider.reconcile()
    await runtime.submit_user("what is the latest alpha topic")
    turn2_user = provider.calls[1]["messages"][-1].content or ""
    assert "Alpha v2 rule." in turn2_user

    # Delete beta -> immediately stops projecting on next build().
    assert await runtime.memory_store.forget("beta-rule")
    ctx_deleted = await runtime.session.build_context()
    assert "Beta persistent rule." not in (ctx_deleted.messages[1].content or "")

    # Revoke trust on disk: stops projection immediately and across /reload.
    config.record_trust(tmp_path, trusted=False)
    ctx_revoked = await runtime.session.build_context()
    assert "<memory-context>" not in (ctx_revoked.messages[1].content or "")
    assert "<memory-context>" not in (ctx_revoked.messages[-1].content or "")

    runtime.reload_extensions()
    ctx_reloaded = await runtime.session.build_context()
    assert "<memory-context>" not in (ctx_reloaded.messages[1].content or "")

    # Runtime attribute revocation also stops projection immediately.
    config.record_trust(tmp_path, trusted=True)
    runtime.trusted = False
    ctx_attr_revoked = await runtime.session.build_context()
    assert "<memory-context>" not in (ctx_attr_revoked.messages[1].content or "")


@pytest.mark.asyncio
async def test_untrusted_unknown_and_internal_sessions_disable_auto_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    store = FileTapeStore(tmp_path / "sessions")

    # Seed one long-term lesson via trusted session first.
    config.record_trust(tmp_path, trusted=True)
    seed = build_app_runtime(tmp_path, store=store, trusted=True)
    assert seed.memory_store is not None
    assert seed.memory_provider is not None
    await seed.memory_store.promote("seed", "testing", "Use pytest.", ["testing"])
    await seed.memory_provider.reconcile()
    (config.project_dir(tmp_path) / "trust.json").unlink()

    for label, trusted_arg, is_internal in (
        ("untrusted", False, False),
        ("unknown", None, False),
        ("internal", True, True),
    ):
        ws = tmp_path if label != "unknown" else tmp_path / "unseen"
        ws.mkdir(parents=True, exist_ok=True)
        local_store = FileTapeStore(tmp_path / f"sessions-{label}")
        record = local_store.create(cwd=ws, internal=is_internal)
        prov = RecordingProvider([_resp("ok")])
        rt = build_coding_runtime(
            CodingRuntimeSpec(
                workspace=ws,
                config_root=tmp_path,
                store=local_store,
                record=record,
                provider=prov,
                trusted=trusted_arg,
                enable_memory=True,
            )
        )
        await rt.submit_user("how do I run testing")

        user_entries = [
            e for e in rt.session.tape.entries if e.kind == TapeEntryKind.USER
        ]
        assert len(user_entries) == 1
        assert "memory_refs" not in user_entries[0].payload
        assert "memory_directory" not in user_entries[0].payload
        assert "<memory-context>" not in (prov.calls[0]["messages"][-1].content or "")

        run_file = (
            config.project_dir(tmp_path)
            / "memory"
            / "runs"
            / f"{rt.record.meta.id}.jsonl"
        )
        assert not run_file.exists()

        # Explicit user /memory maintenance remains available.
        view = await SlashCommandRouter(rt).run("/memory")
        assert "[project]" in view.message

    # replace_record to an internal record also suppresses projection immediately.
    config.record_trust(tmp_path, trusted=True)
    trusted_rt = build_app_runtime(
        tmp_path, store=store, provider=RecordingProvider([_resp("ok")]), trusted=True
    )
    await trusted_rt.submit_user("testing")
    assert "<memory-context>" in (
        (await trusted_rt.session.build_context()).messages[1].content or ""
    )
    internal_rec = store.create(
        cwd=tmp_path, internal=True, entries=list(trusted_rt.session.tape.entries)
    )
    trusted_rt.replace_record(internal_rec)
    assert "<memory-context>" not in (
        (await trusted_rt.session.build_context()).messages[1].content or ""
    )


@pytest.mark.asyncio
async def test_compaction_excludes_memory_attachments_and_reattaches_after_compact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    provider = RecordingProvider(
        [
            _resp("answer 1"),
            _resp("answer 2"),
            _resp("answer 3"),
            _resp("summary without memory"),
            _resp("answer 4"),
        ]
    )
    config.record_trust(tmp_path, trusted=True)
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    assert runtime.memory_store is not None
    assert runtime.memory_provider is not None
    await runtime.memory_store.promote(
        "pytest-uv", "testing policy", "UNIQUE_RECALL_MARKER_UV", ["testing"]
    )
    await runtime.memory_provider.reconcile()

    await runtime.submit_user("testing policy turn 1")
    await runtime.submit_user("follow up turn 2")
    await runtime.submit_user("follow up turn 3")

    # ExtractCompactor must also exclude recalled attachments.
    extracted = await ExtractCompactor().summarize(
        [
            e
            for e in runtime.session.tape.provider_entries()
            if e.kind != TapeEntryKind.COMPACTION
        ],
        previous_summary=None,
    )
    assert "UNIQUE_RECALL_MARKER_UV" not in extracted
    assert "<memory-context>" not in extracted

    # LLMCompactor prefix_messages and fallback inputs must exclude attachments.
    result = await runtime.compact(keep_recent=1, force=True)
    assert result.startswith("Compacted")
    compaction_call = provider.calls[3]
    compaction_dump = json.dumps(
        [m.model_dump(mode="json") for m in compaction_call["messages"]]
    )
    assert "UNIQUE_RECALL_MARKER_UV" not in compaction_dump
    assert "<memory-context>" not in compaction_dump

    # Compaction dropped Turn 1's USER entry, so the snapshot rides on the new
    # COMPACTION entry and Turn 4 can still re-recall pytest-uv.
    await runtime.submit_user("testing policy turn 4")
    turn4_entry = [
        e for e in runtime.session.tape.entries if e.kind == TapeEntryKind.USER
    ][-1]
    assert "memory_directory" not in turn4_entry.payload
    assert any(
        ref.get("slug") == "pytest-uv"
        for ref in turn4_entry.payload.get("memory_refs", [])
    )
    assert "UNIQUE_RECALL_MARKER_UV" in (
        provider.calls[4]["messages"][-1].content or ""
    )
    assert "Durable project memory lessons" in "\n".join(
        str(m.content) for m in provider.calls[4]["messages"]
    )


@pytest.mark.asyncio
async def test_budget_accounts_resolved_memory_attachments_consistently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    provider = RecordingProvider([_resp("ok")])
    config.record_trust(tmp_path, trusted=True)
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    assert runtime.memory_store is not None
    assert runtime.memory_provider is not None
    await runtime.memory_store.promote(
        "budget-rule", "budget tracking", "Budget lesson body text.", ["budget"]
    )
    await runtime.memory_provider.reconcile()

    await runtime.submit_user("budget tracking question")
    built = await runtime.session.build_context()
    chars = runtime.context_breakdown()
    tokens = runtime.context_token_breakdown()

    user_msg = built.messages[1].content or ""
    assert "Budget lesson body text." in user_msg
    assert chars["user"] == len("budget tracking question")
    assert chars["memory"] > len("Budget lesson body text.")
    assert tokens["memory"] > 0
    assert sum(tokens.values()) == runtime.estimate_context_tokens()
