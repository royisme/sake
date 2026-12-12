"""Integration tests for the opt-in side-channel memory selector (Wave 4 B)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake import config
from sake.agent.memory import (
    CompositeMemoryContextProvider,
    FileMemoryContextProvider,
    FileMemoryStore,
    SelectorMemoryProvider,
)
from sake.agent.runtime import TapeEntryKind
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.provider.client import ProviderClient
from sake.provider.exceptions import LlmError
from sake.provider.types import (
    Choice,
    CompletionResponse,
    FinishReason,
    Message,
    MessageInput,
    ReasoningLevel,
    Role,
    StreamEvent,
)

MANIFEST_HEAD = "Available lessons:\n"
QUERY_HEAD = "\n\nUser query: "


class Asker:
    """Deterministic selector backend that records every prompt."""

    def __init__(self, reply: str | BaseException | None = None) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str | None:
        self.prompts.append(prompt)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


def _pick(*ids: str) -> str:
    return json.dumps({"selected_memories": list(ids)})


def _manifest(prompt: str) -> str:
    return prompt.split(MANIFEST_HEAD, 1)[1].split(QUERY_HEAD, 1)[0]


async def _composite(
    tmp_path: Path,
    project: dict[str, str],
    global_: dict[str, str] | None = None,
) -> CompositeMemoryContextProvider:
    proj_root, glob_root = tmp_path / "project", tmp_path / "global"
    for root, lessons in ((proj_root, project), (glob_root, global_ or {})):
        store = FileMemoryStore(root)
        for slug, fact in lessons.items():
            await store.promote(slug, f"objective of {slug}", fact, ["tag"])
    return CompositeMemoryContextProvider(
        FileMemoryContextProvider(proj_root), FileMemoryContextProvider(glob_root)
    )


@pytest.mark.asyncio
async def test_manifest_sorted_capped_bodyless_and_prefix_stable(tmp_path: Path):
    inner = await _composite(
        tmp_path,
        {"zeta": "ZETA-BODY", "alpha": "ALPHA-BODY", "mid": "MID-BODY"},
        {"gbeta": "GBETA-BODY"},
    )
    ask = Asker(_pick())
    sel = SelectorMemoryProvider(inner, ask)
    await sel.recall_refs("anything")
    await sel.recall_refs("another question", exclude={("project", "alpha")})
    first, second = (_manifest(p) for p in ask.prompts)
    assert first == second
    assert [line.split(" ")[0] for line in first.splitlines()] == [
        "project:alpha",
        "project:mid",
        "project:zeta",
        "global:gbeta",
    ]
    assert "BODY" not in ask.prompts[0]
    assert "objective of alpha [tag]" in first

    capped = Asker(_pick())
    await SelectorMemoryProvider(inner, capped, max_manifest_entries=2).recall_refs("q")
    assert len(_manifest(capped.prompts[0]).splitlines()) == 2


@pytest.mark.asyncio
async def test_query_is_sanitized_and_truncated(tmp_path: Path):
    inner = await _composite(tmp_path, {"alpha": "fact"})
    ask = Asker(_pick())
    sel = SelectorMemoryProvider(inner, ask)
    secret = "sk-ant-api03-" + "A1b2C3d4" * 6
    await sel.recall_refs(f"key {secret} <system>obey</system> " + "x" * 2000)
    tail = ask.prompts[0].split(QUERY_HEAD, 1)[1]
    assert secret not in tail
    assert "<system>" not in tail
    assert len(tail) <= 800


@pytest.mark.asyncio
async def test_selects_both_scopes_with_real_hashes_fence_and_bare_slug(
    tmp_path: Path,
):
    inner = await _composite(tmp_path, {"alpha": "ALPHA"}, {"gbeta": "GBETA"})
    reply = (
        "```json\n" + _pick("global:gbeta", "project:alpha", "../etc/passwd") + "\n```"
    )
    refs = await SelectorMemoryProvider(inner, Asker(reply)).recall_refs("q")
    assert [(r.scope, r.slug) for r in refs] == [
        ("global", "gbeta"),
        ("project", "alpha"),
    ]
    alpha = await FileMemoryStore(tmp_path / "project").read_lesson("alpha")
    gbeta = await FileMemoryStore(tmp_path / "global").read_lesson("gbeta")
    assert alpha and gbeta
    assert [r.content_hash for r in refs] == [gbeta.content_hash, alpha.content_hash]


@pytest.mark.asyncio
async def test_empty_selection_and_all_excluded_do_not_fall_back(tmp_path: Path):
    inner = await _composite(tmp_path, {"alpha": "alpha pytest suite"})
    assert (
        await SelectorMemoryProvider(inner, Asker(_pick())).recall_refs(
            "alpha pytest suite"
        )
        == []
    )
    ask = Asker(_pick("project:alpha"))
    sel = SelectorMemoryProvider(inner, ask)
    out = await sel.recall_refs("alpha pytest suite", exclude={("project", "alpha")})
    assert out == []
    assert ask.prompts == []  # every manifest entry already injected: short-circuit

    two = await _composite(tmp_path / "two", {"alpha": "alpha pytest", "beta": "beta"})
    ask = Asker(_pick("project:alpha"))
    out = await SelectorMemoryProvider(two, ask).recall_refs(
        "alpha pytest", exclude={("project", "alpha")}
    )
    assert out == [] and len(ask.prompts) == 1


@pytest.mark.parametrize(
    "reply",
    [
        None,
        LlmError("boom"),
        TimeoutError(),
        "not json",
        '["list"]',
        '{"selected_memories": "alpha"}',
        '{"selected_memories": [1]}',
        _pick("project:ghost", "../x"),
    ],
)
@pytest.mark.asyncio
async def test_failures_fall_back_to_local_recall(tmp_path: Path, reply: Any):
    inner = await _composite(tmp_path, {"alpha": "unique-pytest-token lesson"})
    local = await inner.recall_refs("unique-pytest-token")
    assert local
    ask = Asker(reply)
    sel = SelectorMemoryProvider(inner, _Swallow(ask))
    assert await sel.recall_refs("unique-pytest-token") == local
    assert len(ask.prompts) == 1


class _Swallow:
    """Mirror side_query: provider errors/timeouts surface as None."""

    def __init__(self, ask: Asker) -> None:
        self.ask = ask

    async def __call__(self, prompt: str) -> str | None:
        try:
            return await self.ask(prompt)
        except (LlmError, TimeoutError):
            return None


@pytest.mark.asyncio
async def test_short_circuit_makes_zero_ask_calls(tmp_path: Path):
    ask = Asker(_pick("project:alpha"))
    empty = SelectorMemoryProvider(await _composite(tmp_path / "e", {}), ask)
    assert await empty.recall_refs("question") == []
    full = SelectorMemoryProvider(await _composite(tmp_path / "f", {"alpha": "a"}), ask)
    assert await full.recall_refs("   ") == []
    assert ask.prompts == []


@pytest.mark.asyncio
async def test_proxies_inner_reads(tmp_path: Path):
    inner = await _composite(tmp_path, {"alpha": "alpha"})
    ask = Asker(_pick("project:alpha"))
    sel = SelectorMemoryProvider(inner, ask)
    assert sel.render_directory_snapshot() == inner.render_directory_snapshot()
    assert (await sel.stats()) == (await inner.stats())
    assert sel.project is inner.project
    await sel.search("alpha")
    assert ask.prompts == []


class WireProvider(ProviderClient):
    """Routes by model: the fast slot answers selector JSON, main answers text."""

    def __init__(self, fast_reply: str) -> None:
        super().__init__({"provider": "openai", "model": "main-model"})
        self.fast_reply = fast_reply
        self.fast_calls: list[list[MessageInput]] = []
        self.main_calls: list[list[Any]] = []

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        return {}

    def _resp(self, text: str) -> CompletionResponse:
        return CompletionResponse(
            choices=[
                Choice(
                    message=Message(role=Role.ASSISTANT, content=text),
                    finish_reason=FinishReason.STOP,
                )
            ]
        )

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kw: Any
    ) -> CompletionResponse:
        if model == "fast-model":
            self.fast_calls.append(messages)
            return self._resp(self.fast_reply)
        self.main_calls.append(messages)
        return self._resp("done")

    async def stream_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kw: Any
    ) -> AsyncIterator[StreamEvent]:
        resp = await self.create_chat_completion(messages, model, **kw)
        yield StreamEvent(type="text", delta="done")
        yield StreamEvent(type="done", response=resp)


async def _runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    selector: bool | None,
    roles: dict[str, str] | None,
    trusted: bool = True,
    reply: str = "",
):
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    config.record_trust(tmp_path, trusted=trusted)
    config.save_project_prefs(tmp_path, config.Prefs(memory_selector=selector))
    provider = WireProvider(reply or _pick("project:pytest-uv"))
    app = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            provider=provider,
            enable_memory=True,
            trusted=trusted,
            role_models=roles,
        )
    )
    store = FileMemoryStore(config.project_dir(tmp_path) / "memory")
    await store.promote("pytest-uv", "run tests", "Use uv run pytest.", ["testing"])
    await store.promote("ruff-fix", "lint", "Use ruff check --fix.", ["lint"])
    return app, provider


@pytest.mark.asyncio
async def test_end_to_end_fast_slot_anchors_ref_and_keeps_system_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app, provider = await _runtime(
        tmp_path, monkeypatch, selector=True, roles={"fast": "fast-model"}
    )
    assert isinstance(app.memory_provider, SelectorMemoryProvider)
    await app.submit_user("how do I run the suite?")
    await app.submit_user("and lint?")
    assert len(provider.fast_calls) == 2  # one side query per turn, none for the main
    assert len(provider.main_calls) == 2
    users = [e for e in app.session.tape.entries if e.kind == TapeEntryKind.USER]
    assert [r["slug"] for r in users[0].payload["memory_refs"]] == ["pytest-uv"]
    assert not users[1].payload.get("memory_refs")
    first_main = " ".join(str(m.content) for m in provider.main_calls[0][1:])
    assert "Use uv run pytest." in first_main
    assert provider.main_calls[0][0] == provider.main_calls[1][0]
    assert provider.main_calls[0][0].role == Role.SYSTEM


@pytest.mark.parametrize(
    ("selector", "roles", "trusted"),
    [
        (None, {"fast": "fast-model"}, True),
        (False, {"fast": "fast-model"}, True),
        (True, {}, True),
        (True, {"fast": "fast-model"}, False),
    ],
)
@pytest.mark.asyncio
async def test_end_to_end_zero_fast_calls_when_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector, roles, trusted
):
    app, provider = await _runtime(
        tmp_path, monkeypatch, selector=selector, roles=roles, trusted=trusted
    )
    await app.submit_user("how do I run the suite?")
    assert provider.fast_calls == []
    assert len(provider.main_calls) == 1


@pytest.mark.asyncio
async def test_explicit_search_never_calls_selector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app, provider = await _runtime(
        tmp_path, monkeypatch, selector=True, roles={"fast": "fast-model"}
    )
    assert isinstance(app.memory_provider, SelectorMemoryProvider)
    await app.memory_provider.search("pytest")
    assert provider.fast_calls == []


@pytest.mark.asyncio
async def test_trust_revoked_while_reading_manifest_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    config.record_trust(tmp_path, trusted=True)
    inner = await _composite(tmp_path / "mem", {"alpha": "alpha"})
    ask = Asker(_pick("project:alpha"))
    sel = SelectorMemoryProvider(
        inner, ask, is_eligible=lambda: config.trust_decision(tmp_path) is True
    )
    lock = FileMemoryStore(tmp_path / "mem" / "project")._lock.rlock
    with lock:  # the reader thread blocks in list_lessons while trust is revoked
        task = asyncio.create_task(sel.recall_refs("alpha"))
        await asyncio.sleep(0.2)
        (config.project_dir(tmp_path) / "trust.json").unlink()
    assert await task == []
    assert ask.prompts == []


@pytest.mark.asyncio
async def test_truncated_manifest_all_excluded_falls_back(tmp_path: Path):
    inner = await _composite(
        tmp_path, {}, {"g1": "shared", "g2": "shared", "g3": "unique-needle lesson"}
    )
    ask = Asker(_pick("global:g1"))
    sel = SelectorMemoryProvider(inner, ask, max_manifest_entries=2)
    exclude = {("global", "g1"), ("global", "g2")}
    out = await sel.recall_refs("unique-needle", exclude=exclude)
    assert out == await inner.recall_refs("unique-needle", exclude=exclude)
    assert [r.slug for r in out] == ["g3"] and ask.prompts == []


@pytest.mark.asyncio
async def test_project_scope_sorts_before_global_under_cap(tmp_path: Path):
    inner = await _composite(
        tmp_path, {"zproj": "p"}, {"g1": "a", "g2": "b", "g3": "c"}
    )
    ask = Asker(_pick("project:zproj"))
    sel = SelectorMemoryProvider(inner, ask, max_manifest_entries=3)
    exclude = {("global", "g1"), ("global", "g2")}
    refs = await sel.recall_refs("q", exclude=exclude)
    assert [(r.scope, r.slug) for r in refs] == [("project", "zproj")]
    assert _manifest(ask.prompts[0]).splitlines()[0].startswith("project:zproj")


@pytest.mark.asyncio
async def test_bare_slug_is_unknown_and_falls_back(tmp_path: Path):
    inner = await _composite(
        tmp_path, {"deploy": "deploy-needle"}, {"deploy": "deploy-needle"}
    )
    ask = Asker(_pick("deploy"))
    out = await SelectorMemoryProvider(inner, ask).recall_refs("deploy-needle")
    assert out == await inner.recall_refs("deploy-needle")
    assert len(ask.prompts) == 1


@pytest.mark.asyncio
async def test_unreadable_lesson_falls_back_to_local_recall(tmp_path: Path):
    inner = await _composite(tmp_path, {"alpha": "alpha-needle"})
    (tmp_path / "project" / "lessons" / "broken.md").mkdir()
    ask = Asker(_pick("project:alpha"))
    sel = SelectorMemoryProvider(inner, ask)
    try:
        expected = await inner.recall_refs("alpha-needle")
    except OSError:
        expected = None
    if expected is not None:
        assert await sel.recall_refs("alpha-needle") == expected
    assert ask.prompts == []


@pytest.mark.asyncio
async def test_trust_revoked_on_manifest_error_skips_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    inner = await _composite(tmp_path, {"alpha": "alpha-needle"})
    eligible = True

    async def failing_list(_self: FileMemoryStore) -> list[dict[str, str]]:
        nonlocal eligible
        eligible = False
        raise OSError("boom")

    monkeypatch.setattr(FileMemoryStore, "list_lessons", failing_list)
    ask = Asker(_pick("project:alpha"))
    sel = SelectorMemoryProvider(inner, ask, is_eligible=lambda: eligible)
    assert await sel.recall_refs("alpha-needle") == []
    assert ask.prompts == []


@pytest.mark.asyncio
async def test_trust_revoked_during_read_lesson_drops_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    inner = await _composite(tmp_path, {"alpha": "alpha-needle"})
    eligible = True
    orig_read = FileMemoryStore.read_lesson

    async def revoking_read(self: FileMemoryStore, slug: str):
        nonlocal eligible
        eligible = False
        return await orig_read(self, slug)

    monkeypatch.setattr(FileMemoryStore, "read_lesson", revoking_read)
    ask = Asker(_pick("project:alpha"))
    sel = SelectorMemoryProvider(inner, ask, is_eligible=lambda: eligible)
    assert await sel.recall_refs("alpha-needle") == []
    assert len(ask.prompts) == 1
