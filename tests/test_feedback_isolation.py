"""Tests for context-isolated human feedback and /feedback, /stats commands."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from sake.agent.memory import FileMemoryContextProvider, FileMemoryStore
from sake.agent.runtime.context import ContextBuilder
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolRegistry
from sake.app.build import build_app_runtime
from sake.app.commands import COMMANDS, SlashCommandRouter
from sake.eval.feedback import REDACTED, FeedbackRecord, FileFeedbackStore
from sake.provider.types import (
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


class _CapturingProvider:
    def __init__(self) -> None:
        self.config = ProviderConfig()
        self.seen_messages: list[list[dict[str, str]]] = []

    async def create_chat_completion(
        self, messages: list[Any], *, model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        serialized = [
            {
                "role": str(getattr(m, "role", "")),
                "content": str(getattr(m, "content", "")),
            }
            for m in messages
        ]
        self.seen_messages.append(serialized)
        return CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.STOP,
                    message=Message(role=Role.ASSISTANT, content="ok"),
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=40, completion_tokens=10, total_tokens=50
            ),
        )

    async def stream_chat_completion(
        self, messages: list[Any], *, model: str | None = None, **kwargs: Any
    ):
        resp = await self.create_chat_completion(messages, model=model, **kwargs)
        yield StreamEvent(type="done", response=resp)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def test_feedback_imports_only_stdlib_pydantic() -> None:
    tree = ast.parse(Path("src/sake/eval/feedback.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        else:
            continue
        for mod in mods:
            assert not mod.startswith("sake.")


@pytest.mark.asyncio
async def test_feedback_store_roundtrip_filtering_and_redaction(tmp_path: Path) -> None:
    store = FileFeedbackStore(tmp_path / "feedback")
    r1 = await store.append(
        FeedbackRecord(
            session_id="s1",
            entry_id=4,
            rating="bad",
            note=(
                "failed with api_key=secret123 sk-1234567890abcd "
                "Authorization: Bearer tok999"
            ),
            taxonomy_hint="repeat_tool_stall",
        )
    )
    r2 = await store.append(
        FeedbackRecord(session_id="s2", rating="good", note="clean")
    )
    assert "secret123" not in r1.note
    assert "sk-1234567890abcd" not in r1.note
    assert "tok999" not in r1.note
    assert REDACTED in r1.note
    assert r2.rating == "good"

    # Corrupt line should be skipped gracefully.
    with store.path.open("a", encoding="utf-8") as handle:
        handle.write("{not-valid-json\n")

    all_recs = await store.list()
    assert len(all_recs) == 2
    assert len(await store.list(session_id="s1")) == 1
    assert len(await store.list(rating="bad")) == 1
    assert json.loads(json.dumps(r1.model_dump(mode="json")))["rating"] == "bad"


@pytest.mark.asyncio
async def test_context_builder_never_injects_feedback_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    sentinel = "SENTINEL_FEEDBACK_ISOLATION_TOKEN_DO_NOT_INJECT"
    sessions_dir = tmp_path / "sessions"
    feedback_dir = tmp_path / "feedback"
    fb_store = FileFeedbackStore(feedback_dir)
    await fb_store.append(
        FeedbackRecord(
            session_id="sess-iso",
            rating="bad",
            note=sentinel,
            taxonomy_hint="tool_schema_fight",
        )
    )
    assert sentinel in fb_store.path.read_text(encoding="utf-8")

    # Direct ContextBuilder check
    tape = InMemoryTape()
    tape.append_user("please inspect README")
    ctx_builder = ContextBuilder(
        RuntimeConfig(workspace=tmp_path, system_prompt="Base prompt"),
        tape,
        ToolRegistry(),
    )
    built = await ctx_builder.build()
    assert sentinel not in json.dumps(
        [m.model_dump(mode="json") for m in built.messages]
    )

    # End-to-end AgentSession + Memory check
    mem_store = FileMemoryStore(tmp_path / "memory")
    mem_provider = FileMemoryContextProvider(tmp_path / "memory")
    assert mem_store and mem_provider

    provider = _CapturingProvider()
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(sessions_dir),
        provider=provider,
    )
    await runtime.submit_user("hello world")
    assert provider.seen_messages
    assert sentinel not in json.dumps(provider.seen_messages)


@pytest.mark.asyncio
async def test_feedback_and_stats_commands_end_to_end_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    provider = _CapturingProvider()
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    await runtime.submit_user("test stats turn")
    router = SlashCommandRouter(runtime)

    assert "feedback" in COMMANDS
    assert "stats" in COMMANDS
    help_out = (await router.run("/help all")).message
    assert "/feedback" in help_out
    assert "/stats" in help_out

    bad_usage = (await router.run("/feedback")).message
    assert bad_usage.startswith("Usage: /feedback")
    bad_rating = (await router.run("/feedback meh")).message
    assert bad_rating.startswith("Usage: /feedback")

    res = await router.run(
        "/feedback bad --hint tool_schema_fight --entry 2 "
        "broke with api_key=my_secret_123 x-api-key: xkey999 sk-secret999999"
    )
    assert "Feedback recorded [bad]" in res.message
    for raw in ("my_secret_123", "xkey999", "sk-secret999999"):
        assert raw not in res.message

    fb_file = tmp_path / "feedback" / "feedback.jsonl"
    assert fb_file.exists()
    content = fb_file.read_text(encoding="utf-8")
    for raw in ("my_secret_123", "xkey999", "sk-secret999999"):
        assert raw not in content
    assert REDACTED in content
    saved = FeedbackRecord.model_validate_json(content.splitlines()[-1])
    assert saved.entry_id == 2
    assert saved.taxonomy_hint == "tool_schema_fight"

    stats_cur = (await router.run("/stats")).message
    assert runtime.record.meta.id in stats_cur
    assert "LLM calls: 1" in stats_cur
    assert "Tokens: prompt=40" in stats_cur

    stats_all = (await router.run("/stats --all")).message
    assert "all (1 sessions)" in stats_all
