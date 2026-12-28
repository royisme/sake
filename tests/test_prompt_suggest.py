import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake import config
from sake.agent.runtime import PromptSuggestion, RuntimeEvent, TapeEntryKind
from sake.app.build import build_app_runtime
from sake.app.extensions import BUILTIN_EXTENSIONS, ExtensionManager
from sake.app.extensions.builtins.prompt_suggest import _build_prompt, clean_suggestion
from sake.provider.client import ProviderClient
from sake.provider.types import (
    Choice,
    CompletionResponse,
    FinishReason,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.session import FileTapeStore


class _FailOnCallProvider(ProviderClient):
    """Guard stub that fails immediately if any provider call is attempted."""

    def __init__(self) -> None:
        super().__init__({"provider": "openai", "model": "stub-default"})

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        raise AssertionError(f"unexpected provider call (model={model!r})")

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        raise AssertionError(f"unexpected stream call (model={model!r})")
        if False:
            yield None


class _RecordingProvider(ProviderClient):
    def __init__(
        self,
        reply: str = "Run pytest",
        *,
        delay: float = 0.0,
    ) -> None:
        super().__init__({"provider": "openai", "model": "stub-default"})
        self.reply = reply
        self.delay = delay
        self.calls: list[tuple[str | None, str]] = []
        self.started = asyncio.Event()
        self.cancelled = False

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        first = messages[0]
        content = (
            first.content if isinstance(first, Message) else first.get("content", "")
        )
        self.calls.append((model, str(content)))
        self.started.set()
        if self.delay > 0:
            try:
                await asyncio.sleep(self.delay)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return CompletionResponse(
            choices=[
                Choice(
                    message=Message(role=Role.ASSISTANT, content=self.reply),
                    finish_reason=FinishReason.STOP,
                )
            ]
        )

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        if False:
            yield None


def _seed_turn(
    runtime: Any, user_text: str = "Fix the bug", assistant_text: str = "Done."
) -> int:
    tape = runtime.record.tape
    user_entry = tape.append_user(user_text)
    tape.append(
        TapeEntryKind.ASSISTANT,
        {
            "message": Message(role=Role.ASSISTANT, content=assistant_text).model_dump(
                mode="json", exclude_none=True
            ),
            "finish_reason": FinishReason.STOP.value,
        },
    )
    return int(user_entry.id)


async def _wait_tasks(runtime: Any) -> None:
    assert runtime.extension_manager is not None
    tasks = [
        task
        for ctx in runtime.extension_manager.contexts
        for task in list(ctx._tasks.values())
    ]
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   \n  \t ", None),
        ("NONE", None),
        ("none", None),
        ('  "NONE"  ', None),
        ("/help", None),
        ("  /commit  ", None),
        ('"/compact"', None),
        ('  "Run pytest now"  ', "Run pytest now"),
        ("  'Check git status'\nMore explanation", "Check git status"),
        ("\n\n  `Fix the failing test`  \nsecond line", "Fix the failing test"),
        ("“Verify build output”", "Verify build output"),
        ("\u2018Inspect logs\u2019", "Inspect logs"),
        ('""\nRun ruff check', "Run ruff check"),
    ],
)
def test_clean_suggestion_normalizes_and_filters(
    raw: str | None, expected: str | None
) -> None:
    assert clean_suggestion(raw) == expected


def test_prompt_suggest_disabled_registers_nothing(tmp_path: Path) -> None:
    config.save_prefs(config.Prefs(prompt_suggestions=False))
    manager = ExtensionManager(
        tmp_path / ".sake" / "extensions",
        workspace=tmp_path,
        runtime_getter=lambda: None,
        session_id_getter=lambda: "sess-1",
        trusted=False,
        builtins=BUILTIN_EXTENSIONS,
    )

    result = manager.reload()

    assert result.diagnostics == []
    # prompt_suggest disabled itself; only cache_efficiency registers a handler.
    assert len(result.event_handlers) == 1
    assert [ctx.name for ctx in result.contexts] == [
        "prompt_suggest",
        "memory_extractor",
        "cache_efficiency",
        "speech_services",
        "web",
    ]


@pytest.mark.asyncio
async def test_prompt_suggest_none_without_fast_makes_zero_provider_calls(
    tmp_path: Path,
) -> None:
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=_FailOnCallProvider(),
        trusted=False,
    )
    _seed_turn(runtime)
    seen: list[PromptSuggestion] = []
    runtime.session.bus.subscribe(seen.append, event_type=PromptSuggestion)

    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": "completed"})
    )
    await _wait_tasks(runtime)

    assert seen == []


@pytest.mark.asyncio
async def test_prompt_suggest_none_with_fast_emits_without_taping(
    tmp_path: Path,
) -> None:
    config.save_prefs(config.Prefs(role_models={"fast": "stub-fast"}))
    provider = _RecordingProvider(reply='  "Run ruff check"  \nextra line')
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=False,
    )
    anchor = _seed_turn(runtime, "Check lint", "All files look clean.")
    seen: list[PromptSuggestion] = []
    runtime.session.bus.subscribe(seen.append, event_type=PromptSuggestion)

    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": "completed"})
    )
    entries_after_loop_finish = len(runtime.record.tape.entries)
    await _wait_tasks(runtime)

    assert len(provider.calls) == 1
    assert provider.calls[0][0] == "stub-fast"
    assert seen == [
        PromptSuggestion(
            session_id=runtime.record.meta.id,
            anchor=anchor,
            text="Run ruff check",
        )
    ]
    added = runtime.record.tape.entries[entries_after_loop_finish:]
    assert [e.payload.get("type") for e in added] == ["trace.aux_llm_call"]


@pytest.mark.asyncio
async def test_prompt_suggest_true_falls_back_to_default_model(
    tmp_path: Path,
) -> None:
    config.save_prefs(config.Prefs(prompt_suggestions=True))
    provider = _RecordingProvider(reply="Review git diff")
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=False,
    )
    anchor = _seed_turn(runtime)
    seen: list[PromptSuggestion] = []
    runtime.session.bus.subscribe(seen.append, event_type=PromptSuggestion)

    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": "completed"})
    )
    await _wait_tasks(runtime)

    assert len(provider.calls) == 1
    assert seen == [
        PromptSuggestion(
            session_id=runtime.record.meta.id,
            anchor=anchor,
            text="Review git diff",
        )
    ]


@pytest.mark.asyncio
async def test_prompt_suggest_skips_when_no_typed_listener(tmp_path: Path) -> None:
    config.save_prefs(
        config.Prefs(prompt_suggestions=True, role_models={"fast": "stub-fast"})
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=_FailOnCallProvider(),
        trusted=False,
    )
    _seed_turn(runtime)
    runtime.session.bus.subscribe(lambda _ev: None)  # wildcard only

    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": "completed"})
    )
    await _wait_tasks(runtime)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "interrupted"])
async def test_prompt_suggest_ignores_non_completed_loop_finish(
    tmp_path: Path, status: str
) -> None:
    config.save_prefs(
        config.Prefs(prompt_suggestions=True, role_models={"fast": "stub-fast"})
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=_FailOnCallProvider(),
        trusted=False,
    )
    _seed_turn(runtime)
    runtime.session.bus.subscribe(lambda _ev: None, event_type=PromptSuggestion)

    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": status})
    )
    await _wait_tasks(runtime)


@pytest.mark.asyncio
async def test_prompt_suggest_loop_start_cancels_inflight_task(
    tmp_path: Path,
) -> None:
    config.save_prefs(
        config.Prefs(prompt_suggestions=True, role_models={"fast": "stub-fast"})
    )
    provider = _RecordingProvider(reply="Run tests", delay=5.0)
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=False,
    )
    _seed_turn(runtime)
    seen: list[PromptSuggestion] = []
    runtime.session.bus.subscribe(seen.append, event_type=PromptSuggestion)

    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": "completed"})
    )
    await asyncio.wait_for(provider.started.wait(), timeout=2.0)
    assert runtime.extension_manager is not None
    inflight = [
        task
        for ctx in runtime.extension_manager.contexts
        for task in list(ctx._tasks.values())
    ]

    await runtime.session.bus.emit(RuntimeEvent(type="loop.start", data={}))
    await asyncio.gather(*inflight, return_exceptions=True)

    assert provider.cancelled is True
    assert seen == []


@pytest.mark.asyncio
async def test_prompt_suggest_deactivate_cancels_inflight_task(
    tmp_path: Path,
) -> None:
    config.save_prefs(
        config.Prefs(prompt_suggestions=True, role_models={"fast": "stub-fast"})
    )
    provider = _RecordingProvider(reply="Run tests", delay=5.0)
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=False,
    )
    _seed_turn(runtime)
    seen: list[PromptSuggestion] = []
    runtime.session.bus.subscribe(seen.append, event_type=PromptSuggestion)

    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": "completed"})
    )
    await asyncio.wait_for(provider.started.wait(), timeout=2.0)

    assert runtime.extension_manager is not None
    contexts = runtime.extension_manager.contexts
    for ctx in contexts:
        ctx.deactivate()
    await asyncio.sleep(0)

    assert provider.cancelled is True
    assert seen == []


def test_build_prompt_ignores_auto_nudges_and_truncates(tmp_path: Path) -> None:
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
    )
    tape = runtime.record.tape
    assert _build_prompt(tape) is None

    long_user = "U" * 2000
    long_assistant = "A_HEAD_" + ("X" * 2600) + "_TAIL"
    tape.append_user(long_user)
    tape.append(
        TapeEntryKind.ASSISTANT,
        {
            "message": Message(role=Role.ASSISTANT, content="intermediate").model_dump(
                mode="json", exclude_none=True
            ),
            "finish_reason": FinishReason.STOP.value,
        },
    )
    tape.append_user("Continue working on the remaining items.")
    tape.append(
        TapeEntryKind.EVENT,
        {
            "type": "steering.injected",
            "data": {"count": 1, "source": "pre_stop"},
        },
    )
    tape.append(
        TapeEntryKind.ASSISTANT,
        {
            "message": Message(role=Role.ASSISTANT, content=long_assistant).model_dump(
                mode="json", exclude_none=True
            ),
            "finish_reason": FinishReason.STOP.value,
        },
    )

    prompt = _build_prompt(tape)
    assert prompt is not None
    assert "Continue working" not in prompt
    assert "U" * 1500 in prompt
    assert "U" * 1501 not in prompt
    assert "A_HEAD_" not in prompt
    assert "_TAIL" in prompt
    assert "NONE" in prompt


def test_build_app_runtime_loads_builtin_when_untrusted_without_workspace_dir(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "clean-repo"
    workspace.mkdir()

    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
    )

    assert runtime.extension_manager is not None
    assert [ctx.name for ctx in runtime.extension_manager.contexts] == [
        "prompt_suggest",
        "memory_extractor",
        "cache_efficiency",
        "speech_services",
        "web",
    ]
    assert runtime.extension_manager.diagnostics == []
    assert len(runtime.extension_manager.event_handlers) == 2
    assert not (workspace / ".sake").exists()

    isolated = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions-isolated"),
        trusted=False,
        builtins=(),
    )
    assert isolated.extension_manager is not None
    assert isolated.extension_manager.contexts == []
    assert isolated.extension_manager.event_handlers == []
