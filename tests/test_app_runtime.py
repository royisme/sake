import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake import config
from sake.agent.harness import Question
from sake.agent.loop import LoopConfig, LoopStatus
from sake.agent.runtime import ApprovalOption, ApprovalRequest, ToolPolicyRequest
from sake.agent.runtime.compaction import ExtractCompactor
from sake.agent.runtime.tape import TapeEntryKind
from sake.agent.tools import (
    ToolPermission,
    ToolResult,
    ToolSideEffect,
    ToolTimeoutError,
)
from sake.agent.tools.policy import PolicyDecision
from sake.app.build import PromptBundle, build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.app.commands.dispatch import COMMANDS
from sake.app.policy import approval_event_handler, approval_policy, interactive_policy
from sake.provider.exceptions import ContextLengthError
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
    StreamEvent,
)
from sake.session import FileTapeStore


@pytest.mark.asyncio
async def test_app_runtime_launches_without_selected_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    result = await runtime.submit_user("hello")

    assert result.status == LoopStatus.PROVIDER_ERROR
    assert result.error_type == "MissingProvider"


def test_build_app_runtime_applies_session_step_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The composition root passes prefs/env-resolved max_steps to LoopConfig."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SAKE_MAX_STEPS", raising=False)
    ws = tmp_path / "proj"
    ws.mkdir()
    store = FileTapeStore(tmp_path / "sessions")

    runtime = build_app_runtime(ws, store=store)
    assert runtime.loop_config.max_steps == config.DEFAULT_SESSION_MAX_STEPS == 60

    config.save_prefs(config.Prefs(max_steps=40))
    runtime = build_app_runtime(ws, store=store)
    assert runtime.loop_config.max_steps == 40  # global prefs

    config.save_project_prefs(ws, config.Prefs(max_steps=80))
    runtime = build_app_runtime(ws, store=store)
    assert runtime.loop_config.max_steps == 80  # project wins

    monkeypatch.setenv("SAKE_MAX_STEPS", "25")
    runtime = build_app_runtime(ws, store=store)
    assert runtime.loop_config.max_steps == 25  # env wins

    monkeypatch.setenv("SAKE_MAX_STEPS", "abc")
    runtime = build_app_runtime(ws, store=store)
    assert runtime.loop_config.max_steps == 80  # invalid env falls back


def test_build_app_runtime_interactive_defaults_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SAKE_MAX_STEPS", raising=False)
    ws = tmp_path / "proj"
    ws.mkdir()
    store = FileTapeStore(tmp_path / "sessions")

    assert (
        build_app_runtime(ws, store=store, interactive=True).loop_config.max_steps
        is None
    )
    assert build_app_runtime(ws, store=store).loop_config.max_steps == 60

    config.save_prefs(config.Prefs(max_steps=40))
    assert (
        build_app_runtime(ws, store=store, interactive=True).loop_config.max_steps == 40
    )

    monkeypatch.setenv("SAKE_MAX_STEPS", "0")
    assert build_app_runtime(ws, store=store).loop_config.max_steps is None


@pytest.mark.asyncio
async def test_steering_follow_up_queue_drain_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    # Default one_at_a_time: each drain yields exactly one queued message.
    runtime.steer("a")
    runtime.steer("b")
    assert await runtime._drain_steering() == ["a"]
    assert list(runtime.steering_queue) == ["b"]

    # "all" drains the whole queue at once.
    runtime.queue_mode = "all"
    runtime.follow_up("x")
    runtime.follow_up("y")
    assert await runtime._drain_follow_up() == ["x", "y"]
    assert list(runtime.follow_up_queue) == []


@pytest.mark.asyncio
async def test_app_runtime_submits_user_message_to_fake_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )

    result = await runtime.submit_user("hello")

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    assert provider.calls[0]["messages"][1].content == "hello"


@pytest.mark.asyncio
async def test_bad_memory_recall_preserves_user_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done")])
    config.record_trust(tmp_path, trusted=True)
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )

    class FailingMemoryProvider:
        async def recall_refs(self, query: str, *, exclude=(), limit=None):
            raise OSError("index unavailable")

    runtime.memory_provider = FailingMemoryProvider()
    assert runtime.memory_provider is not None

    result = await runtime.submit_user("hello")

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    assert provider.calls[0]["messages"][1].content == "hello"
    assert any(
        entry.kind == TapeEntryKind.EVENT
        and entry.payload.get("type") == "memory.recall_failed"
        for entry in runtime.session.tape.entries
    )


@pytest.mark.asyncio
async def test_memory_recall_cancellation_and_programming_errors_propagate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class CancelledMemoryProvider:
        async def recall_refs(self, query: str, *, exclude=(), limit=None):
            raise asyncio.CancelledError

    class BrokenMemoryProvider:
        async def recall_refs(self, query: str, *, exclude=(), limit=None):
            raise TypeError("programming error")

    for memory_provider in (CancelledMemoryProvider(), BrokenMemoryProvider()):
        provider = FakeProvider([_response("done")])
        config.record_trust(tmp_path, trusted=True)
        runtime = build_app_runtime(
            tmp_path,
            store=FileTapeStore(tmp_path / "sessions"),
            provider=provider,
            trusted=True,
        )
        runtime.memory_provider = memory_provider

        with pytest.raises((asyncio.CancelledError, TypeError)):
            await runtime.submit_user("hello")


@pytest.mark.asyncio
async def test_slash_commands_handle_sessions_and_rewind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    runtime.session.tape.append_user("keep")
    runtime.session.tape.append_user("drop")

    checkpoint = await router.run("/checkpoint before_drop")
    rewind = await router.run("/rewind 1")
    sessions = await router.run("/sessions")
    new_session = await router.run("/new")
    resumed = await router.run(f"/resume {runtime.store.list()[1].id}")

    assert "Checkpoint before_drop: 2" in checkpoint.message
    assert rewind.message == "Rewound to entry 1"
    assert "New session" in new_session.message
    assert "Resumed session" in resumed.message
    assert "202" in sessions.message


@pytest.mark.asyncio
async def test_slash_clear_starts_a_fresh_empty_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    runtime.session.tape.append_user("old turn")
    old_id = runtime.record.meta.id

    cleared = await router.run("/clear")

    assert "cleared" in cleared.message.lower()
    assert runtime.record.meta.id != old_id  # swapped to a new record
    assert runtime.session.tape.entries == []  # fresh tape, history gone


@pytest.mark.asyncio
async def test_new_session_rehydrates_empty_task_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    await router.run("/task add old task")
    assert "old task" in runtime.tasks.render()

    await router.run("/new")

    assert runtime.tasks.is_empty()
    assert runtime.session.config.task_ledger_context == ""


@pytest.mark.asyncio
async def test_resume_session_rehydrates_task_ledger_from_tape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    await router.run("/task add old task")
    target = runtime.store.create(cwd=tmp_path)
    target.tape.append_event(
        "task",
        {"action": "create", "id": "T7", "summary": "resumed task", "parent_id": None},
    )

    await router.run(f"/resume {target.meta.id}")

    assert runtime.tasks.get("T7") is not None
    assert "resumed task" in runtime.tasks.render()
    assert "old task" not in runtime.tasks.render()


@pytest.mark.asyncio
async def test_slash_rewind_by_label_resolves_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    runtime.session.tape.append_user("one")
    runtime.session.tape.append_user("two")
    await router.run("/checkpoint mark")
    runtime.session.tape.append_user("three")

    rewind = await router.run("/rewind mark")
    unknown = await router.run("/rewind nope")

    assert rewind.message == "Rewound to entry 2"
    assert "Unknown checkpoint" in unknown.message
    messages = runtime.session.tape.provider_messages()
    assert [message.content for message in messages] == ["one", "two"]
    assert runtime.session.tape.entries[-1].kind == "leaf"


@pytest.mark.asyncio
async def test_slash_undo_aliases_rewind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/undo routes to the same _cmd_rewind handler as /rewind."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    runtime.session.tape.append_user("one")
    runtime.session.tape.append_user("two")
    await router.run("/checkpoint mark")
    runtime.session.tape.append_user("three")

    undo = await router.run("/undo mark")
    assert undo.message == "Rewound to entry 2"
    assert runtime.session.tape.provider_messages()[-1].content == "two"


@pytest.mark.asyncio
async def test_slash_rename_updates_title(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    assert runtime.record.meta.title == "New session"

    result = await router.run("/rename my important task")
    assert "my important task" in result.message
    assert runtime.record.meta.title == "my important task"
    # /sessions reflects the new title
    sessions = await router.run("/sessions")
    assert "my important task" in sessions.message

    quoted = await router.run('/rename "quoted task"')
    assert "quoted task" in quoted.message
    assert runtime.record.meta.title == "quoted task"


@pytest.mark.asyncio
async def test_slash_export_renders_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    runtime.session.tape.append_user("hello there")
    runtime.session.tape.append_assistant_response(_response("hi back"))
    runtime.session.tape.append_tool_result(
        ToolResult(
            tool_call_id="c1", tool_name="bash", status="ok", content="output line"
        )
    )

    out = (await router.run("/export")).message
    assert "**User:** hello there" in out
    assert "**Assistant:**" in out
    assert "hi back" in out
    assert "**Tool[bash]:**" in out
    assert "```" in out  # fenced tool output


@pytest.mark.asyncio
async def test_slash_export_renders_compaction_as_collapsed_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    runtime.session.tape.append_user("old")
    runtime.session.tape.append_user("kept")
    runtime.session.tape.append_compaction(
        keep_from_id=2,
        summary="summary text",
        compacted=1,
    )

    out = (await router.run("/export")).message

    assert "<details>" in out
    assert "<summary>Compaction summary</summary>" in out
    assert "summary text" in out


@pytest.mark.asyncio
async def test_slash_export_empty_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    out = (await router.run("/export")).message
    assert "empty" in out.lower()


@pytest.mark.asyncio
async def test_slash_fork_creates_independent_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/fork copies the transcript into a NEW session and switches to it."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    runtime.session.tape.append_user("original content")
    parent_id = runtime.record.meta.id

    result = await router.run("/fork")
    assert "Forked into new session" in result.message
    # switched to a new session record
    assert runtime.record.meta.id != parent_id
    assert runtime.record.meta.title == "Fork of original content"
    # the fork inherited the transcript
    msgs = [m.content for m in runtime.session.tape.provider_messages()]
    assert "original content" in msgs
    runtime.session.tape.append_user("fork only")
    parent = runtime.store.load(parent_id)
    parent_msgs = [m.content for m in parent.tape.provider_messages()]
    assert parent_msgs == ["original content"]


@pytest.mark.asyncio
async def test_slash_fork_empty_session_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    result = await router.run("/fork")
    assert "Nothing to fork" in result.message


@pytest.mark.asyncio
async def test_slash_editor_headless_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/editor in headless mode reports TUI-only (the app intercepts it live)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    result = await router.run("/editor")
    assert "only available in the interactive tui" in result.message.lower()


@pytest.mark.asyncio
async def test_slash_model_reports_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    assert "No provider configured" in (await router.run("/model")).message

    runtime.profile, runtime.model = "work", "gpt-4o"
    assert (await router.run("/model")).message == "work@gpt-4o"


@pytest.mark.asyncio
async def test_models_no_profile_guides_to_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    out = (await router.run("/models")).message
    assert "No profile" in out


@pytest.mark.asyncio
async def test_models_single_model_is_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One locally known model == current -> auto_deny keeps current without network."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake import config as config_module

    config_module.save_auth(
        config_module.Auth(
            profiles={
                "work": config_module.Profile(provider="openai", models=["gpt-4o"])
            }
        )
    )
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    runtime.profile, runtime.model = "work", "gpt-4o"

    out = (await SlashCommandRouter(runtime).run("/models")).message
    assert out == "work@gpt-4o"
    assert runtime.model == "gpt-4o"


@pytest.mark.asyncio
async def test_models_picker_switches_when_other_chosen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Picker with >1 local model -> choosing a different one switches."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    selected: list[tuple[str, str]] = []
    import sake.auth as auth_module
    from sake import config as config_module

    config_module.save_auth(
        config_module.Auth(
            profiles={
                "work": config_module.Profile(
                    provider="openai", models=["gpt-4o", "gpt-4o-mini"]
                )
            }
        )
    )
    monkeypatch.setattr(
        auth_module, "select_model", lambda n, m: selected.append((n, m))
    )
    monkeypatch.setattr(auth_module, "current_client", lambda: provider)

    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.profile, runtime.model = "work", "gpt-4o"

    # First call: model picker -> pick gpt-4o-mini (index 1).
    # Second call: action picker -> pick "Switch to it" (index 0).
    calls = iter([1, 0])

    async def _pick_by_index(question: Question) -> str:
        return question.options[next(calls)].value

    router = SlashCommandRouter(runtime, ask_user=_pick_by_index)
    out = (await router.run("/models")).message
    assert "Switched to work@gpt-4o-mini" in out
    assert runtime.model == "gpt-4o-mini"
    assert ("work", "gpt-4o-mini") in selected


@pytest.mark.asyncio
async def test_models_never_falls_back_to_bundled_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty local catalog does NOT dump bundled-registry models or switch blindly."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    selected: list[tuple[str, str]] = []
    import sake.auth as auth_module

    async def _raises(_name: str) -> list[str]:
        raise AssertionError("network must not be called on /models open")

    monkeypatch.setattr(auth_module, "list_models", _raises)
    monkeypatch.setattr(
        auth_module, "select_model", lambda n, m: selected.append((n, m))
    )
    monkeypatch.setattr(auth_module, "current_client", lambda: provider)

    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.profile = "work"

    seen_options: list[str] = []

    async def _pick_first(question: Question) -> str:
        seen_options.extend(c.value for c in question.options)
        return question.options[0].value

    router = SlashCommandRouter(runtime, ask_user=_pick_first)
    out = (await router.run("/models")).message
    assert "No models configured" in out
    assert "gpt-4o" not in seen_options
    assert "deepseek-chat" not in seen_options
    assert len(selected) == 0


@pytest.mark.asyncio
async def test_slash_login_and_switch_swap_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sake.auth as auth_module
    from sake import config as config_module

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    selected: list[tuple[str, str]] = []

    async def fake_login(name: str, provider_type: str, **_: Any) -> None:
        return None

    config_module.save_auth(
        config_module.Auth(
            profiles={
                "other": config_module.Profile(provider="openai", models=["only-model"])
            }
        )
    )
    monkeypatch.setattr(auth_module, "login", fake_login)
    monkeypatch.setattr(
        auth_module, "client_for_profile", lambda name, model=None: provider
    )
    monkeypatch.setattr(
        auth_module, "select_model", lambda n, m: selected.append((n, m))
    )
    monkeypatch.setattr(auth_module, "current_client", lambda: provider)

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    login = await router.run("/login work openai KEY gpt-4o")
    assert login.message == "Logged in as work@gpt-4o"
    assert runtime.provider is provider

    switch = await router.run("/switch other")
    assert switch.message == "Switched to other@only-model"
    assert ("other", "only-model") in selected
    assert (await router.run("/login work")).message.startswith("Usage:")


@pytest.mark.asyncio
async def test_switch_unknown_profile_returns_friendly_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/switch <unknown>` must not raise KeyError; it should report the miss."""
    import sake.auth as auth_module

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(
        auth_module, "client_for_profile", _raise_keyerror_unknown_profile
    )
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    result = await router.run("/switch ghost")
    assert "Unknown profile" in result.message
    assert "ghost" in result.message


@pytest.mark.asyncio
async def test_login_auth_error_does_not_kill_router(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 401 on /login used to bubble out and crash the TUI; now it must
    return a CommandResult with the cause in the message."""
    import sake.auth as auth_module

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(auth_module, "login", _raise_auth_error)
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    result = await router.run("/login work anthropic KEY model-x")
    assert "Login failed" in result.message
    assert "401" in result.message


@pytest.mark.asyncio
async def test_provider_switch_during_run_applies_at_next_turn_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider_b = FakeProvider([_response("second")])
    runtime_holder: dict[str, Any] = {}

    class SwitchingProvider(FakeProvider):
        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            runtime = runtime_holder["runtime"]
            runtime.switch_provider(provider_b, profile="next", model="model-b")
            runtime.steer("continue on next model")
            return await super().create_chat_completion(messages, model, **kwargs)

    provider_a = SwitchingProvider([_response("first")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider_a,
    )
    runtime.profile = "initial"
    runtime.model = "model-a"
    runtime.loop_config = LoopConfig(stream=False)
    runtime_holder["runtime"] = runtime

    result = await runtime.submit_user("start")

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "firstsecond"
    assert len(provider_a.calls) == 1
    assert provider_a.calls[0]["model"] == "model-a"
    assert len(provider_b.calls) == 1
    assert provider_b.calls[0]["model"] == "model-b"
    assert runtime.profile == "next"
    assert runtime.model == "model-b"


@pytest.mark.asyncio
async def test_compact_summarizes_old_turns_and_keeps_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("SUMMARY")])
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store, provider=provider)
    router = SlashCommandRouter(runtime)
    for i in range(6):
        runtime.session.tape.append_user(f"turn {i}")

    result = await router.run("/compact")

    # oldest 2 of 6 user turns compacted (keep_recent=4)
    assert "Compacted 2 entries" in result.message
    summary_input = provider.calls[0]["messages"][1].content
    assert "turn 0" in summary_input and "turn 4" not in summary_input
    contents = [e.payload.get("content") for e in runtime.session.tape.entries]
    assert any(c and "SUMMARY" in c for c in contents)
    assert not runtime.record.path.with_suffix(".jsonl.bak").exists()


@pytest.mark.asyncio
async def test_context_length_error_forces_compaction_and_retries_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class OverflowThenRecoverProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__([_response("SUMMARY"), _response("done")])
            self.normal_calls = 0

        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            is_summary = any(
                "compress prior conversation" in str(m.content or "") for m in messages
            )
            if not is_summary:
                self.normal_calls += 1
                if self.normal_calls == 1:
                    self.calls.append(
                        {"messages": messages, "model": model, "kwargs": kwargs}
                    )
                    raise ContextLengthError("too long", status_code=413)
            return await super().create_chat_completion(messages, model, **kwargs)

    provider = OverflowThenRecoverProvider()
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.loop_config = LoopConfig(stream=False)
    for i in range(5):
        runtime.session.tape.append_user(f"turn {i}")

    result = await runtime.submit_user("trigger")

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    assert provider.normal_calls == 2
    assert any(e.kind == "compaction" for e in runtime.session.tape.entries)
    event_types = [
        e.payload["type"]
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
    ]
    assert "context.overflow.compaction" in event_types
    assert provider.calls[-1]["messages"][1].content.startswith("[Summary")


def _overflow_compaction_events(runtime: Any) -> list[dict[str, Any]]:
    return [
        e.payload["data"]
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
        and e.payload["type"] == "context.overflow.compaction"
    ]


def _has_event(runtime: Any, event_type: str) -> bool:
    return any(
        e.kind.value == "event" and e.payload["type"] == event_type
        for e in runtime.session.tape.entries
    )


@pytest.mark.asyncio
async def test_context_overflow_recovers_across_multiple_compaction_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A3: one compaction pass is not enough — overflow persists after the first
    # summarize, and the ladder must escalate to a second pass before succeeding.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class StubbornOverflowProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__(
                [_response("SUMMARY"), _response("SUMMARY"), _response("done")]
            )
            self.normal_calls = 0

        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            is_summary = any(
                "compress prior conversation" in str(m.content or "") for m in messages
            )
            if not is_summary:
                self.normal_calls += 1
                # Overflow on the first two real turns; succeed on the third.
                if self.normal_calls <= 2:
                    raise ContextLengthError("too long", status_code=413)
            return await super().create_chat_completion(messages, model, **kwargs)

    provider = StubbornOverflowProvider()
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.loop_config = LoopConfig(stream=False)
    for i in range(8):
        runtime.session.tape.append_user(f"turn {i}")

    result = await runtime.submit_user("trigger")

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    # 1 initial overflow + 2 retries (one per progressing ladder rung).
    assert provider.normal_calls == 3
    progressed = [e for e in _overflow_compaction_events(runtime) if e["progressed"]]
    assert len(progressed) >= 2  # pass-count > 1
    assert not _has_event(runtime, "context.overflow.exhausted")


@pytest.mark.asyncio
async def test_context_overflow_irreducible_fails_with_single_explicit_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A3: when no amount of compaction fits the window, recovery must terminate
    # (no infinite loop) with one explicit exhausted signal — not hang.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class AlwaysOverflowProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__([_response("SUMMARY")] * 8)
            self.normal_calls = 0

        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            is_summary = any(
                "compress prior conversation" in str(m.content or "") for m in messages
            )
            if not is_summary:
                self.normal_calls += 1
                raise ContextLengthError("too long", status_code=413)
            return await super().create_chat_completion(messages, model, **kwargs)

    provider = AlwaysOverflowProvider()
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.loop_config = LoopConfig(stream=False)
    for i in range(8):
        runtime.session.tape.append_user(f"turn {i}")

    result = await runtime.submit_user("trigger")

    assert result.error_type == "ContextLengthError"
    assert _has_event(runtime, "context.overflow.exhausted")
    # Bounded: 1 initial overflow + at most one retry per ladder rung (3).
    assert provider.normal_calls <= 4


@pytest.mark.asyncio
async def test_extract_compaction_degrades_to_summary_without_recall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A6: pure-extraction drops the prose "why", recoverable only via recall.
    # With recall disabled, compaction must stay at the LLM structured-summary
    # layer so the dropped turns' facts live on in the summary.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = _SummaryCountingProvider()
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.compactor = ExtractCompactor()
    runtime.memory_provider = None
    for i in range(8):
        runtime.session.tape.append_user(f"turn {i}")

    result = await runtime.compact(force=True)

    assert result.startswith("Compacted")
    assert provider.summary_calls == 1  # LLM summary ran, not zero-LLM extract
    assert _has_event(runtime, "compaction.lossy_guard")


@pytest.mark.asyncio
async def test_extract_compaction_used_as_is_when_recall_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A6: with recall enabled, dropped detail is recoverable, so the operator's
    # opt-in pure-extraction compactor is used as-is (zero-LLM, no degrade).
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = _SummaryCountingProvider()
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.compactor = ExtractCompactor()
    assert runtime.memory_provider is not None  # build wires recall on
    for i in range(8):
        runtime.session.tape.append_user(f"turn {i}")

    result = await runtime.compact(force=True)

    assert result.startswith("Compacted")
    assert provider.summary_calls == 0  # zero-LLM extraction, no degrade
    assert not _has_event(runtime, "compaction.lossy_guard")


@pytest.mark.asyncio
async def test_projected_context_overflow_compacts_before_provider_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class RecordingProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__([_response("SUMMARY"), _response("done")])
            self.summary_calls = 0
            self.normal_calls = 0

        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            is_summary = any(
                "compress prior conversation" in str(m.content or "") for m in messages
            )
            if is_summary:
                self.summary_calls += 1
            else:
                self.normal_calls += 1
            return await super().create_chat_completion(messages, model, **kwargs)

    provider = RecordingProvider()
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.loop_config = LoopConfig(stream=False)
    runtime.model = "gpt-4o"
    for i in range(5):
        # 5 * ceil(120k/4) ~= 150k projected tokens — over gpt-4o's 128k window
        # under the ASCII fallback estimate (ascii/4), forcing preflight compact.
        runtime.session.tape.append_user(f"turn {i} " + ("x" * 120_000))

    result = await runtime.submit_user("trigger")

    assert result.status == LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    assert provider.summary_calls == 1
    assert provider.normal_calls == 1
    event_types = [
        e.payload["type"]
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
    ]
    assert "context.preflight_compact" in event_types
    assert provider.calls[-1]["messages"][1].content.startswith("[Summary")


@pytest.mark.asyncio
async def test_compact_noops_when_too_little_or_no_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store)
    assert "No model selected" in (await runtime.compact())

    runtime.provider = FakeProvider([])
    runtime.session.tape.append_user("only one")
    assert (await runtime.compact()) == "Nothing to compact yet."


@pytest.mark.asyncio
async def test_idle_compact_triggers_when_estimate_exceeds_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    # one response for the turn, one for the auto-compaction summary
    provider = FakeProvider([_response("done"), _response("SUMMARY")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.session.config.idle_compact_at_tokens = 1  # any content trips it
    for i in range(5):  # >keep_recent so compact has something to fold
        runtime.session.tape.append_user(f"turn {i}")

    await runtime.submit_user("trigger")

    types = [
        e.payload["type"]
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
    ]
    assert "idle_compact" in types
    assert "compaction" in types


@pytest.mark.asyncio
async def test_idle_compact_emits_checkpoint_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An idle compaction coincidentally writes a rewind checkpoint label,
    so /rewind can return to just before context was collapsed."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done"), _response("SUMMARY")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.session.config.idle_compact_at_tokens = 1
    for i in range(5):
        runtime.session.tape.append_user(f"turn {i}")

    await runtime.submit_user("trigger")

    # A checkpoint event was written with the context_fill reason.
    ckpt_events = [
        e
        for e in runtime.session.tape.entries
        if e.kind.value == "event" and e.payload.get("type") == "checkpoint"
    ]
    assert any(e.payload["data"].get("reason") == "context_fill" for e in ckpt_events)
    # The label resolves to a real entry id (rewind target exists).
    ckpt = next(e for e in ckpt_events if e.payload["data"]["reason"] == "context_fill")
    label = ckpt.payload["data"]["label"]
    target = runtime.session.tape.resolve_label(label)
    assert target is not None


@pytest.mark.asyncio
async def test_no_checkpoint_when_compaction_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Below the threshold, no compaction and no auto checkpoint label."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    # threshold 0 disables idle compaction entirely
    runtime.session.config.idle_compact_at_tokens = 0
    runtime.session.tape.append_user("a turn")

    await runtime.submit_user("hello")

    ckpt_fills = [
        e
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
        and e.payload.get("type") == "checkpoint"
        and e.payload.get("data", {}).get("reason") == "context_fill"
    ]
    assert ckpt_fills == []


@pytest.mark.asyncio
async def test_idle_compact_disabled_when_threshold_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.session.config.idle_compact_at_tokens = 0

    await runtime.submit_user("hello")

    types = [
        e.payload["type"]
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
    ]
    assert "idle_compact" not in types


@pytest.mark.asyncio
async def test_global_skills_auto_load_and_enable_disable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    global_skills = tmp_path / "global"
    (global_skills / "pdf").mkdir(parents=True)
    (global_skills / "pdf" / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: Fill PDFs\n---\nBODY\n", encoding="utf-8"
    )
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(global_skills))  # override conftest
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    # auto-loaded from the global dir, no workspace .sake/skills needed;
    # discoverable via the skill tool, not baked into the prompt
    assert "pdf: Fill PDFs" not in runtime.session.config.system_prompt
    assert "pdf: Fill PDFs" in await _run_skill_tool(runtime)
    assert "pdf" in (await router.run("/skills")).message

    disabled = await router.run("/skill disable pdf")
    assert "disabled" in disabled.message
    # C4/C7: discover_skills now also bundles the hidden compose:* skills,
    # so runtime.skills isn't empty after disabling the user skill.
    # The contract: pdf is gone from the catalog and no longer loadable.
    assert all(s.name != "pdf" for s in runtime.skills)
    assert "pdf" not in await _run_skill_tool(runtime)
    skill_tool = runtime.session.tools.get("skill")
    with pytest.raises(Exception):  # noqa: B017 - ToolExecutionError, kept loose
        await skill_tool.handler(skill_tool.input_model(name="pdf"))

    await router.run("/skill enable pdf")
    assert "pdf: Fill PDFs" in await _run_skill_tool(runtime)
    assert "Usage:" in (await router.run("/skill nope")).message


@pytest.mark.asyncio
async def test_doctor_reports_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    config.save_project_prefs(tmp_path, config.Prefs(compact_mode="claude"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    out = (await SlashCommandRouter(runtime).run("/doctor")).message

    assert "no provider" in out  # none configured in this test
    assert str(tmp_path) in out
    assert ".sake/skills" in out
    assert "mode claude" in out
    assert "trigger fixed" not in out
    assert "trigger 90% of window capped at 400000" in out


@pytest.mark.asyncio
async def test_doctor_trigger_text_matches_mode_and_fraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    monkeypatch.setattr(runtime, "_context_window", lambda: 1_000_000)
    policy = runtime.session.config.compact_policy

    policy.mode = "sake"
    policy.compact_at_context_fraction = None
    assert "trigger fixed (~90000 tok)" in runtime.doctor()

    policy.mode = "codex"
    assert "trigger 90% of window (~900000 tok)" in runtime.doctor()

    policy.mode = "claude"
    assert "trigger 90% of window capped at 400000 (~360000 tok)" in runtime.doctor()

    policy.compact_at_context_fraction = 0.5
    assert "trigger 50% of window capped at 400000 (~200000 tok)" in runtime.doctor()

    policy.mode = "sake"
    assert "trigger 50% of window (~500000 tok)" in runtime.doctor()


@pytest.mark.asyncio
async def test_audit_reports_session_and_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    runtime.profile, runtime.model = "work", "m"
    runtime.session.tape.append_user("hi")

    out = (await SlashCommandRouter(runtime).run("/audit")).message

    assert "sake audit" in out
    assert "mode: sake" in out
    assert "context:" in out
    assert "active profile: work@m" in out
    assert "creds: resolved" in out


@pytest.mark.asyncio
async def test_context_shows_breakdown_by_category(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    runtime.profile, runtime.model = "work", "gpt-4o"
    runtime.session.tape.append_user("hello world")
    runtime.session.tape.append_assistant_response(_response("hi there, response"))

    out = (await SlashCommandRouter(runtime).run("/context")).message

    assert "Context window" in out
    # window for gpt-4o is 128_000 in the registry
    assert "/ 128,000" in out
    # a progress bar is drawn
    assert "[" in out and "]" in out
    # the breakdown lists each non-empty category — system + user + assistant
    # are guaranteed non-empty here
    assert "System prompt" in out
    assert "User messages" in out
    assert "Assistant" in out
    # zero-char categories (meta context/goal/compaction) are omitted
    assert "Meta context" not in out
    assert "Compaction" not in out


@pytest.mark.asyncio
async def test_context_total_matches_estimate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The breakdown total must equal estimate_context_tokens (lockstep)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    runtime.model = "gpt-4o"
    runtime.session.tape.append_user("some content here")
    runtime.session.tape.append_assistant_response(_response("reply"))

    out = (await SlashCommandRouter(runtime).run("/context")).message
    # parse the total token count from the "Context window N / W" header
    import re

    shown = int(
        re.search(r"Context window\s+([\d,]+)\s*/", out).group(1).replace(",", "")
    )
    assert shown == runtime.estimate_context_tokens()


@pytest.mark.asyncio
async def test_context_accounting_anchors_on_provider_prompt_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    runtime.model = "gpt-4o"
    await runtime.session.build_context()
    usage = runtime.session.tape.append(
        TapeEntryKind.USAGE,
        {"usage": {"prompt_tokens": 777}, "model": "gpt-4o"},
    )
    runtime.session.context_builder.record_usage_attachments(usage.id)

    breakdown = runtime.context_token_breakdown()

    assert sum(breakdown.values()) == 777
    assert runtime.estimate_context_tokens() == 777


@pytest.mark.asyncio
async def test_context_anchor_invalidated_by_static_context_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    runtime.model = "gpt-4o"
    runtime.session.config.goal_context = "sent goal"
    await runtime.session.build_context()
    usage = runtime.session.tape.append(
        TapeEntryKind.USAGE,
        {"usage": {"prompt_tokens": 777}, "model": "gpt-4o"},
    )
    runtime.session.context_builder.record_usage_attachments(usage.id)
    assert runtime.estimate_context_tokens() == 777

    runtime.session.config.goal_context = "changed goal"

    assert runtime.estimate_context_tokens() != 777


@pytest.mark.asyncio
async def test_context_accounting_adds_unsent_tail_after_prompt_anchor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    runtime.model = "gpt-4o"
    runtime.session.tape.append_user("sent prompt")
    response = CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content="new assistant tail"),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=321,
            completion_tokens=4,
            total_tokens=325,
        ),
    )
    runtime.session.tape.append_assistant_response(response, model=runtime.model)

    estimate = runtime.estimate_context_tokens()

    assert estimate > 321
    assert estimate == sum(runtime.context_token_breakdown().values())


@pytest.mark.asyncio
async def test_memory_records_then_injects_and_views(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider(
        [_response("the parser lives in lib/parse.py"), _response("still there")]
    )
    config.record_trust(tmp_path, trusted=True)
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )

    await runtime.submit_user("search the codebase for the parser")
    run_file = (
        config.project_dir(tmp_path)
        / "memory"
        / "runs"
        / f"{runtime.record.meta.id}.jsonl"
    )
    assert run_file.exists()

    # Short-term notes stay searchable via /memory search, while long-term
    # lessons auto-project into USER attachments (never Role.SYSTEM).
    await SlashCommandRouter(runtime).run(
        "/memory add parser-loc The parser lives in lib/parse.py"
    )
    await runtime.submit_user("where is the parser")
    system_message = provider.calls[1]["messages"][0]
    user_message = provider.calls[1]["messages"][-1]
    assert "lib/parse.py" not in (system_message.content or "")
    assert "lib/parse.py" in (user_message.content or "")
    assert "<memory-context>" in (user_message.content or "")

    view = await SlashCommandRouter(runtime).run("/memory")
    assert "2 note(s) recorded this session" in view.message
    assert "parser-loc" in view.message

    search = await SlashCommandRouter(runtime).run("/memory search parser")
    assert "lib/parse.py" in search.message

    reindex = await SlashCommandRouter(runtime).run("/memory reindex")
    assert "Memory index rebuilt" in reindex.message


async def _run_skill_tool(runtime, name: str = "") -> str:
    """Invoke the registry's ``skill`` tool; no name → the on-demand catalog."""
    tool = runtime.session.tools.get("skill")
    out = await tool.handler(tool.input_model(name=name))
    return out.content


@pytest.mark.asyncio
async def test_custom_command_expands_and_skills_are_wired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    sake = tmp_path / ".sake"
    (sake / "commands").mkdir(parents=True)
    (sake / "commands" / "review.md").write_text(
        "---\ndescription: review a file\n---\nReview $1 now.\n",
        encoding="utf-8",
    )
    (sake / "skills" / "pdf").mkdir(parents=True)
    (sake / "skills" / "pdf" / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: Fill PDFs\n---\nLONG BODY\n",
        encoding="utf-8",
    )
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    # custom command expands to a user turn, not a printed message
    expanded = await router.run("/review src/x.py")
    assert expanded.prompt == "Review src/x.py now."
    assert expanded.message == ""

    # skills are NOT baked into the prompt — discovered on demand via the tool
    assert "pdf: Fill PDFs" not in runtime.session.config.system_prompt
    assert "LONG BODY" not in runtime.session.config.system_prompt
    assert "skill" in runtime.session.tools.names()

    # the skill tool lists the catalog when called with no name
    catalog = await _run_skill_tool(runtime)
    assert "pdf: Fill PDFs" in catalog

    assert "pdf" in (await router.run("/skills")).message
    assert "/review" in (await router.run("/help all")).message


@pytest.mark.asyncio
async def test_reload_picks_up_new_skill_and_keeps_subagent_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)
    assert "pdf: Fill PDFs" not in runtime.session.config.system_prompt

    # add a skill after startup, then reload
    skill = tmp_path / ".sake" / "skills" / "pdf"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: Fill PDFs\n---\nBODY\n",
        encoding="utf-8",
    )
    message = (await router.run("/reload")).message

    # C4/C7: discover_skills now bundles compose skills too, so count is
    # 1 (pdf) + 9 (compose) = 10. Assert user skill loaded, not exact count.
    assert "skill(s)" in message
    # prompt stays catalog-free (PromptBundle architecture); the reloaded
    # skill tool now lists the new skill.
    assert "pdf: Fill PDFs" not in runtime.session.config.system_prompt
    assert "pdf: Fill PDFs" in await _run_skill_tool(runtime)
    # the rebuilt registry still carries both built-in extension tools
    assert "skill" in runtime.session.tools.names()
    assert "subagent" in runtime.session.tools.names()


# ---------------------------------------------------------------------------
# §3 task tool (model-owned) + ledger injection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_tool_creates_and_lists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    from sake.app.extensions import _TaskInput

    create = await runtime.session.tools.get("task").handler(
        _TaskInput(action="create", summary="implement auth")
    )
    assert "created T1" in create.content
    assert "implement auth" in create.content

    listed = await runtime.session.tools.get("task").handler(_TaskInput(action="list"))
    assert "T1" in listed.content


@pytest.mark.asyncio
async def test_task_tool_persists_to_tape_without_mutating_system_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task tool writes events and returns ledger without mutating Role.SYSTEM."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    from sake.app.extensions import _TaskInput

    initial_ctx = await runtime.session.context_builder.build()
    initial_sys = next(m for m in initial_ctx.messages if m.role == Role.SYSTEM)
    initial_bytes = str(initial_sys.content).encode("utf-8")

    created = await runtime.session.tools.get("task").handler(
        _TaskInput(action="create", summary="write tests")
    )
    updated = await runtime.session.tools.get("task").handler(
        _TaskInput(action="start", id="T1")
    )

    task_events = [
        e
        for e in runtime.session.tape.entries
        if e.kind.value == "event" and e.payload.get("type") == "task"
    ]
    assert [e.payload["data"]["action"] for e in task_events] == ["create", "start"]
    assert "write tests" in created.content
    assert "T1" in updated.content
    assert "🔄" in updated.content
    assert runtime.session.config.task_ledger_context == ""

    after_ctx = await runtime.session.context_builder.build()
    after_sys = next(m for m in after_ctx.messages if m.role == Role.SYSTEM)
    assert str(after_sys.content).encode("utf-8") == initial_bytes


@pytest.mark.asyncio
async def test_task_tool_in_run_keeps_system_prompt_bytes_identical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple task tool mutations in a single run keep Role.SYSTEM bytes stable."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    def _tc_response(call_id: str, args: dict[str, str]) -> CompletionResponse:
        return CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.TOOL_CALLS,
                    message=Message(
                        role=Role.ASSISTANT,
                        content="",
                        tool_calls=[
                            _tool_call(call_id, "task", json.dumps(args)),
                        ],
                    ),
                )
            ]
        )

    provider = FakeProvider(
        [
            _tc_response("tc1", {"action": "create", "summary": "ship cache fix"}),
            _tc_response("tc2", {"action": "start", "id": "T1"}),
            _tc_response("tc3", {"action": "complete", "id": "T1"}),
            _response("all tasks complete"),
        ]
    )
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    baseline_ctx = await runtime.session.context_builder.build()
    baseline_sys_bytes = str(
        next(m for m in baseline_ctx.messages if m.role == Role.SYSTEM).content
    ).encode("utf-8")

    result = await runtime.submit_user("work through the task")

    assert result.status == LoopStatus.COMPLETED
    assert len(provider.calls) == 4
    for call in provider.calls:
        sys_msg = next(m for m in call["messages"] if m.role == Role.SYSTEM)
        assert str(sys_msg.content).encode("utf-8") == baseline_sys_bytes

    tool_outputs = [
        str(m.content) for m in provider.calls[-1]["messages"] if m.role == Role.TOOL
    ]
    assert len(tool_outputs) == 3
    assert "🔵 T1 ship cache fix" in tool_outputs[0]
    assert "🔄 T1 ship cache fix" in tool_outputs[1]
    assert "✅ T1 ship cache fix" in tool_outputs[2]


@pytest.mark.asyncio
async def test_compaction_refreshes_task_ledger_in_system_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful compaction syncs the latest task ledger into Role.SYSTEM."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("SUMMARY")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    from sake.app.extensions import _TaskInput

    await runtime.session.tools.get("task").handler(
        _TaskInput(action="create", summary="survive compaction")
    )
    await runtime.session.tools.get("task").handler(_TaskInput(action="start", id="T1"))
    assert runtime.session.config.task_ledger_context == ""

    for i in range(6):
        runtime.session.tape.append_user(f"turn {i}")

    outcome = await runtime.compact()
    assert outcome.startswith("Compacted")
    assert "🔄 T1 survive compaction" in runtime.session.config.task_ledger_context

    rebuilt_ctx = await runtime.session.context_builder.build()
    sys_msg = next(m for m in rebuilt_ctx.messages if m.role == Role.SYSTEM)
    assert "🔄 T1 survive compaction" in str(sys_msg.content)


@pytest.mark.asyncio
async def test_prune_tool_output_refreshes_task_ledger_in_system_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pruning old tool outputs syncs the latest task ledger into Role.SYSTEM."""
    from sake.agent.runtime.types import CompactPolicy

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    runtime.session.config.compact_policy = CompactPolicy(
        prune_tool_output=True,
        prune_protect_tokens=10,
        prune_minimum_tokens=1,
    )
    from sake.app.extensions import _TaskInput

    await runtime.session.tools.get("task").handler(
        _TaskInput(action="create", summary="survive prune")
    )
    assert runtime.session.config.task_ledger_context == ""

    for i in range(4):
        runtime.session.tape.append_user(f"turn {i}")
        runtime.session.tape.append_tool_result(
            ToolResult(
                tool_call_id=f"tc{i}",
                tool_name="bash",
                status="ok",
                content="x" * 400,
            )
        )

    stats = runtime.prune_tool_output()
    assert stats["pruned_results"] > 0
    assert "🔵 T1 survive prune" in runtime.session.config.task_ledger_context

    rebuilt_ctx = await runtime.session.context_builder.build()
    sys_msg = next(m for m in rebuilt_ctx.messages if m.role == Role.SYSTEM)
    assert "🔵 T1 survive prune" in str(sys_msg.content)


@pytest.mark.asyncio
async def test_reload_refreshes_task_ledger_in_system_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit /reload syncs the latest task ledger into Role.SYSTEM."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    from sake.app.extensions import _TaskInput

    await runtime.session.tools.get("task").handler(
        _TaskInput(action="create", summary="visible after reload")
    )
    assert runtime.session.config.task_ledger_context == ""

    await SlashCommandRouter(runtime).run("/reload")

    assert "🔵 T1 visible after reload" in runtime.session.config.task_ledger_context
    rebuilt_ctx = await runtime.session.context_builder.build()
    sys_msg = next(m for m in rebuilt_ctx.messages if m.role == Role.SYSTEM)
    assert "🔵 T1 visible after reload" in str(sys_msg.content)


@pytest.mark.asyncio
async def test_task_tool_registered_initially_and_after_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    assert "task" in runtime.session.tools.names()
    # /reload rebuilds the registry; the task tool must survive it
    await SlashCommandRouter(runtime).run("/reload")
    assert "task" in runtime.session.tools.names()


def test_task_input_validates_required_fields() -> None:
    from sake.app.extensions import _TaskInput

    # create without summary → rejected
    with pytest.raises(ValueError, match="summary"):
        _TaskInput(action="create")
    # complete without id → rejected
    with pytest.raises(ValueError, match="id"):
        _TaskInput(action="complete")
    # valid create passes
    inp = _TaskInput(action="create", summary="ok")
    assert inp.action == "create"


@pytest.mark.asyncio
async def test_task_ledger_survives_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task EVENT entries are replay-excluded; compaction (a view change) must
    not lose task state — the ledger is re-readable from the tape afterward."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=FakeProvider([])
    )
    from sake.app.extensions import _TaskInput

    await runtime.session.tools.get("task").handler(
        _TaskInput(action="create", summary="survive compaction")
    )
    # Simulate a compaction view change (append a COMPACTION entry).
    runtime.session.tape.append_compaction(
        keep_from_id=1, summary="prior summary", compacted=2
    )
    # Rebuild the ledger from the (now post-compaction) tape — task still there
    from sake.agent.harness.tasks import TaskLedger

    rebuilt = TaskLedger.from_tape(runtime.session.tape.entries)
    assert rebuilt.get("T1") is not None
    assert rebuilt.get("T1").summary == "survive compaction"


@pytest.mark.asyncio
async def test_spawn_subagent_runs_loop_and_merges_final_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("sub-done")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.session.tape.append_user("parent context")
    # A completed assistant turn so the sub-agent preamble has ≥2 turns to fold
    # in (matches a real spawn, which happens mid-conversation, not on turn 1).
    runtime.session.tape.append_assistant_response(_response("parent reply"))

    answer = await runtime.spawn_subagent("do the sub-task")

    assert answer == "sub-done"
    # The sub-agent gets a FRESH tape with the task as its FINAL user message.
    # A raw tape fork is never used (it would inject tool_use/tool_result pairs
    # whose ids the sub-agent's smaller registry wouldn't recognise → HTTP 400).
    # Instead the parent's recent PLAIN-TEXT turns are folded into a structured
    # preamble user message; tool-bearing entries never cross over.
    sub_messages = provider.calls[0]["messages"]
    # task is always the last message
    assert sub_messages[-1].content == "do the sub-task"
    # the plain-text "parent context" user turn IS injected as situational
    # awareness (it carries no tool calls, so it's safe)…
    assert any("parent context" in (m.content or "") for m in sub_messages)
    # …but no message carries tool_calls (the dangerous part of a raw fork).
    assert not any(getattr(m, "tool_calls", None) for m in sub_messages), (
        "sub-agent context must not inherit tool_calls from the parent"
    )
    # only observability events merge back to the parent; not the fork's turns
    events = [
        e.payload["type"]
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
    ]
    assert "subagent.start" in events
    assert "subagent.finish" in events
    assert "subagent" in runtime.session.tools.names()


@pytest.mark.asyncio
async def test_subagent_preamble_excludes_tool_call_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parent assistant turn that issued tool_calls must NOT be folded into
    the sub-agent preamble — its tool_result has no matching tool_use in the
    sub-agent's smaller registry (the HTTP 400 regression)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("sub-done")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.session.tape.append_user("what files are here")
    # An assistant turn WITH a tool_call — the dangerous kind to inherit.
    from sake.provider.types import ChatCompletionMessageToolCall, Role
    from sake.provider.types import Message as PMsg

    runtime.session.tape.append(
        TapeEntryKind.ASSISTANT,
        {
            "message": PMsg(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ChatCompletionMessageToolCall(
                        id="call_1",
                        type="function",
                        function={"name": "bash", "arguments": "{}"},
                    )
                ],
            ).model_dump(exclude_none=True),
            "finish_reason": "tool_calls",
        },
    )
    runtime.session.tape.append_tool_result(
        ToolResult(
            tool_call_id="call_1",
            tool_name="bash",
            status="ok",
            content="file-a\nfile-b",
        )
    )

    await runtime.spawn_subagent("summarise")

    sub_messages = provider.calls[0]["messages"]
    # No message carries tool_calls — the tool-bearing turn was excluded.
    assert not any(getattr(m, "tool_calls", None) for m in sub_messages)
    # No TOOL-role message leaked through either.
    assert not any(getattr(m, "role", None) == "tool" for m in sub_messages)
    # task still last
    assert sub_messages[-1].content == "summarise"


@pytest.mark.asyncio
async def test_subagent_gets_parent_task_ledger_readonly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sub-agent's config carries a READ-ONLY copy of the parent's task
    ledger (via model_copy), so the sub-agent sees the current tasks but
    mutating the sub-agent's config can't corrupt the parent's ledger context."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("sub-done")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    # Parent has a task in its ledger.
    runtime.tasks.apply("create", summary="parent task")
    runtime.refresh_task_ledger()
    parent_ledger = runtime.session.config.task_ledger_context
    assert "parent task" in parent_ledger

    runtime.session.tape.append_user("go")
    runtime.session.tape.append_assistant_response(_response("ok"))
    await runtime.spawn_subagent("work")

    # The sub-agent's first call saw the parent's task ledger in its system msg.
    sub_messages = provider.calls[0]["messages"]
    system_msg = next(m for m in sub_messages if m.role == "system")
    assert "parent task" in system_msg.content
    # And the parent's config object is unchanged (the sub used an isolated copy).
    assert runtime.session.config.task_ledger_context == parent_ledger


def _runtime_with_profile(
    tmp_path: Path, provider: "FakeProvider", *, profile: str, model: str
) -> Any:
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.profile = profile
    runtime.model = model
    return runtime


def test_resolve_subagent_runtime_inherit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No spec (or 'inherit') reuses the parent's client and model verbatim."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    for spec in (None, "inherit"):
        client, model, _ = runtime._resolve_subagent_runtime(spec)
        assert client is provider
        assert model == "claude-opus-4-8"


def test_resolve_subagent_runtime_shortcut_same_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare shortcut resolves to its id and reuses the parent client (same
    provider), since cross-provider requires the profile@model form."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    client, model, _ = runtime._resolve_subagent_runtime("sonnet")
    assert client is provider  # same profile → reuse parent client
    assert model == "claude-sonnet-4-6"  # alias resolved


def test_resolve_subagent_runtime_cross_profile_uses_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """profile@model builds a fresh client via the injected factory."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    sentinel = FakeProvider([])
    seen: list[tuple[str, str | None]] = []

    def fake_factory(name: str, model: str | None = None) -> Any:
        seen.append((name, model))
        return sentinel

    runtime.client_for_profile_fn = fake_factory
    client, model, _ = runtime._resolve_subagent_runtime("cheap@gpt-4o-mini")
    assert client is sentinel
    assert model == "gpt-4o-mini"
    assert seen == [("cheap", "gpt-4o-mini")]


def test_resolve_subagent_runtime_slot_unassigned_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reserved slot name with no assignment behaves exactly like inherit."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    runtime.role_models = {}
    client, model, _ = runtime._resolve_subagent_runtime("fast")
    assert client is provider
    assert model == "claude-opus-4-8"  # fell back to DEFAULT


def test_resolve_subagent_runtime_slot_cross_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An assigned slot resolves its profile@model spec via the factory."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    runtime.role_models = {"fast": "google@gemini-2.5-flash"}
    sentinel = FakeProvider([])
    seen: list[tuple[str, str | None]] = []
    runtime.client_for_profile_fn = lambda name, model=None: (
        seen.append((name, model)) or sentinel
    )
    client, model, _ = runtime._resolve_subagent_runtime("fast")
    assert client is sentinel
    assert model == "gemini-2.5-flash"
    assert seen == [("google", "gemini-2.5-flash")]


def test_resolve_subagent_runtime_slot_wins_over_shortcut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slot name resolves through the role table, not the alias table, even
    if a same-named model shortcut existed."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    runtime.role_models = {"fast": "sonnet"}  # slot → a real shortcut spec
    client, model, _ = runtime._resolve_subagent_runtime("fast")
    assert client is provider  # same profile
    assert model == "claude-sonnet-4-6"  # slot's spec, alias-resolved


# ---------------------------------------------------------------------------
# A-P4: resolve_role_runtime (aspect-job facade on resolve_model_spec)
# ---------------------------------------------------------------------------


def test_resolve_role_runtime_unset_returns_session_provider_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unassigned thinking slot → session's own (provider, model), no change."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    # role_models is empty → thinking unassigned
    client, model = runtime.resolve_role_runtime("thinking")
    assert client is provider
    assert model == "claude-opus-4-8"


def test_resolve_role_runtime_same_profile_returns_session_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """thinking assigned to a same-profile shortcut → same client, new model."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    runtime.role_models = {"thinking": "sonnet"}
    client, model = runtime.resolve_role_runtime("thinking")
    assert client is provider  # same profile → reuse parent client
    assert model == "claude-sonnet-4-6"  # alias resolved


def test_resolve_role_runtime_cross_profile_calls_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """thinking assigned to a cross-provider spec → factory called, foreign client."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    sentinel = FakeProvider([])
    seen: list[tuple[str, str | None]] = []

    def fake_factory(name: str, model: str | None = None) -> object:
        seen.append((name, model))
        return sentinel

    runtime.client_for_profile_fn = fake_factory
    runtime.role_models = {"thinking": "google@gemini-2.5-pro"}
    client, model = runtime.resolve_role_runtime("thinking")
    assert client is sentinel
    assert model == "gemini-2.5-pro"
    assert seen == [("google", "gemini-2.5-pro")]


@pytest.mark.asyncio
async def test_subagent_cross_profile_without_factory_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-profile spec with no injected factory fails gracefully (no crash)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("never")])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    runtime.client_for_profile_fn = None
    answer = await runtime.spawn_subagent("x", model="other@gpt-4o-mini")
    assert answer.startswith("Cannot spawn sub-agent")
    assert provider.calls == []  # never ran the loop


@pytest.mark.asyncio
async def test_spawn_subagent_model_propagates_to_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shortcut model on spawn reaches the provider call as its concrete id."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("sub-done")])
    runtime = _runtime_with_profile(
        tmp_path, provider, profile="anthropic", model="claude-opus-4-8"
    )
    runtime.session.tape.append_user("ctx")
    runtime.session.tape.append_assistant_response(_response("reply"))
    answer = await runtime.spawn_subagent("do it", model="sonnet")
    assert answer == "sub-done"
    assert provider.calls[0]["model"] == "claude-sonnet-4-6"


@pytest.mark.asyncio
async def test_approval_policy_marks_side_effect_and_handler_allowlists(
    tmp_path: Path,
) -> None:
    questions: list[Question] = []

    async def ask(question: Question) -> str:
        questions.append(question)
        return "always"

    allowlist: set[str] = set()
    policy = approval_policy(allowlist)
    request = _request("write", ToolSideEffect.WRITE)

    first = await policy(request)
    approval = ApprovalRequest(
        request_id="approval-1",
        tool_name="write",
        tool_call_id="call_1",
        side_effect="write",
        permission="write_workspace",
        arguments_summary="{}",
        options=[
            ApprovalOption("once", "Allow once"),
            ApprovalOption("always", "Allow always"),
            ApprovalOption("deny", "Deny"),
        ],
    ).bind()
    await approval_event_handler(ask, allowlist)(approval)
    second = await policy(request)

    assert first.allowed is True
    assert first.metadata["approval_required"] is True
    assert second.reason == "tool allowed for session"
    assert allowlist == {"write"}
    assert await approval.wait() == "always"
    assert questions[0].prompt == "Allow tool `write`?\n\n{}"


@pytest.mark.asyncio
async def test_app_runtime_approval_event_handler_allows_tool_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    questions: list[Question] = []

    async def ask(question: Question) -> str:
        questions.append(question)
        return "once"

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        ask_user=ask,
        trusted=None,
    )

    batch = await runtime.session.execute_tool_calls(
        [
            _tool_call(
                "call_1",
                "write",
                '{"path": "approved.txt", "content": "ok"}',
            )
        ],
    )

    assert batch.results[0].status == "ok"
    assert (tmp_path / "approved.txt").read_text(encoding="utf-8") == "ok"
    assert questions[0].prompt == (
        "Allow tool `write`?\n\n"
        '{"content": "ok", "create_parent_dirs": true, "path": "approved.txt"}'
    )


@pytest.mark.asyncio
async def test_approval_event_handler_prompt_includes_arguments_summary() -> None:
    """When arguments_summary is non-empty, it is appended to the prompt."""
    questions: list[Question] = []

    async def ask(question: Question) -> str:
        questions.append(question)
        return "deny"

    allowlist: set[str] = set()
    approval = ApprovalRequest(
        request_id="approval-1",
        tool_name="bash",
        tool_call_id="call_1",
        side_effect="write",
        permission="write_workspace",
        arguments_summary='{"command": "rm -rf /"}',
        options=[
            ApprovalOption("once", "Allow once"),
            ApprovalOption("always", "Allow always"),
            ApprovalOption("deny", "Deny"),
        ],
    ).bind()
    await approval_event_handler(ask, allowlist)(approval)

    assert questions[0].prompt == ('Allow tool `bash`?\n\n{"command": "rm -rf /"}')


@pytest.mark.asyncio
async def test_approval_event_handler_prompt_truncates_long_summary() -> None:
    """A summary over 300 chars is truncated and gets an ellipsis."""
    questions: list[Question] = []

    async def ask(question: Question) -> str:
        questions.append(question)
        return "deny"

    allowlist: set[str] = set()
    long_summary = "x" * 400
    approval = ApprovalRequest(
        request_id="approval-1",
        tool_name="bash",
        tool_call_id="call_1",
        side_effect="write",
        permission="write_workspace",
        arguments_summary=long_summary,
        options=[
            ApprovalOption("once", "Allow once"),
            ApprovalOption("always", "Allow always"),
            ApprovalOption("deny", "Deny"),
        ],
    ).bind()
    await approval_event_handler(ask, allowlist)(approval)

    prompt = questions[0].prompt
    assert prompt.startswith("Allow tool `bash`?\n\n")
    body = prompt.removeprefix("Allow tool `bash`?\n\n")
    assert body == "x" * 300 + "…"
    assert len(body) == 301  # 300 chars + ellipsis


@pytest.mark.asyncio
async def test_approval_event_handler_prompt_empty_summary_keeps_single_line() -> None:
    """Empty arguments_summary keeps the original single-line prompt."""
    questions: list[Question] = []

    async def ask(question: Question) -> str:
        questions.append(question)
        return "deny"

    allowlist: set[str] = set()
    approval = ApprovalRequest(
        request_id="approval-1",
        tool_name="x",
        tool_call_id="call_1",
        side_effect="write",
        permission="write_workspace",
        arguments_summary="",
        options=[
            ApprovalOption("once", "Allow once"),
            ApprovalOption("always", "Allow always"),
            ApprovalOption("deny", "Deny"),
        ],
    ).bind()
    await approval_event_handler(ask, allowlist)(approval)

    assert questions[0].prompt == "Allow tool `x`?"


@pytest.mark.asyncio
async def test_interactive_policy_trust_gates_side_effects(tmp_path: Path) -> None:
    async def ask(_q: Question) -> str:
        raise AssertionError("trusted/untrusted policy must not prompt")

    trusted = interactive_policy(ask, set(), trusted=True)
    allowed = await trusted(_request("write", ToolSideEffect.WRITE))
    assert allowed.allowed is True

    untrusted = interactive_policy(ask, set(), trusted=False)
    denied = await untrusted(_request("write", ToolSideEffect.WRITE))
    assert denied.allowed is False
    # reads stay allowed even in an untrusted directory
    read = await untrusted(_request("read", ToolSideEffect.READ))
    assert read.allowed is True


@pytest.mark.asyncio
async def test_build_app_runtime_uses_persisted_trust_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saved trust decision must shape the default tool policy."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    config.record_trust(tmp_path, trusted=False)
    read_only = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    policy = read_only.session.executor.policy
    assert policy is not None
    denied = await policy(_request("write", ToolSideEffect.WRITE))
    assert denied.allowed is False
    read = await policy(_request("read", ToolSideEffect.READ))
    assert read.allowed is True

    config.record_trust(tmp_path, trusted=True)
    auto_allowed = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions")
    )
    policy = auto_allowed.session.executor.policy
    assert policy is not None
    allowed = await policy(_request("write", ToolSideEffect.WRITE))
    assert allowed.allowed is True
    assert allowed.metadata.get("approval_required") is not True


@pytest.mark.asyncio
async def test_interactive_policy_preserves_hard_denial(tmp_path: Path) -> None:
    async def ask(question: Question) -> str:
        return "once"

    def base_policy(request: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(allowed=False, reason="protected", fatal=True)

    policy = interactive_policy(ask, set(), base_policy=base_policy)

    decision = await policy(_request("write", ToolSideEffect.WRITE))

    assert decision.allowed is False
    assert decision.reason == "protected"
    assert decision.fatal is True


class FakeProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        from sake.provider.types.provider_config import ProviderConfig

        self.responses = responses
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


class _SummaryCountingProvider(FakeProvider):
    """Counts LLM summary calls so a test can tell zero-LLM extraction apart
    from the LLM structured-summary compactor."""

    def __init__(self) -> None:
        super().__init__([_response("STRUCTURED SUMMARY")] * 4)
        self.summary_calls = 0

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        if any("compress prior conversation" in str(m.content or "") for m in messages):
            self.summary_calls += 1
        return await super().create_chat_completion(messages, model, **kwargs)


class EmptyArgs(BaseModel):
    pass


def _raise_keyerror_unknown_profile(name: str, model: str | None = None) -> Any:
    raise KeyError(f"Unknown profile: {name!r}")


async def _raise_auth_error(*args: Any, **kwargs: Any) -> Any:
    from sake.provider.exceptions import AuthError

    raise AuthError("401 Unauthorized", status_code=401)


def _response(content: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            ),
        ],
    )


def _request(tool_name: str, side_effect: ToolSideEffect) -> ToolPolicyRequest:
    return ToolPolicyRequest(
        tool_name=tool_name,
        permission=ToolPermission.WRITE_WORKSPACE,
        side_effect=side_effect,
        arguments=EmptyArgs(),
        workspace=Path.cwd(),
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


# ---------------------------------------------------------------------------
# /goal tests
# ---------------------------------------------------------------------------


async def _accept(_q: Question) -> str:
    return "accept"


@pytest.mark.asyncio
async def test_propose_gate_returns_command_from_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("uv run pytest")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )

    gate = await runtime.propose_gate("all tests green")

    assert gate == "uv run pytest"


@pytest.mark.asyncio
async def test_propose_gate_returns_none_for_unsure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("UNSURE")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )

    gate = await runtime.propose_gate("write docs")

    assert gate is None


@pytest.mark.asyncio
async def test_goal_set_via_router_injects_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("uv run pytest")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    router = SlashCommandRouter(runtime, ask_user=_accept)

    await router.run("/goal make all tests pass")

    assert runtime.goal is not None
    assert "make all tests pass" in runtime.goal.objective
    assert "make all tests pass" in runtime.session.config.goal_context


@pytest.mark.asyncio
async def test_goal_complete_gate_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime, ask_user=_accept)
    # Set goal directly with a gate that always exits 0
    from sake.app.build import Goal

    runtime.goal = Goal(
        objective="dummy",
        gate_kind="shell",
        shell_gate="true",
        status="active",
    )
    runtime.refresh_goal_context()

    result = await router.run("/goal complete")

    assert runtime.goal.status == "complete"
    assert "complete" in result.message.lower()
    assert runtime.session.config.goal_context == ""


@pytest.mark.asyncio
async def test_goal_complete_gate_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime, ask_user=_accept)
    from sake.app.build import Goal

    runtime.goal = Goal(
        objective="dummy",
        gate_kind="shell",
        shell_gate="false",
        status="active",
    )
    runtime.refresh_goal_context()

    result = await router.run("/goal complete")

    assert runtime.goal.status == "active"
    assert "Gate failed" in result.message


@pytest.mark.asyncio
async def test_goal_complete_gate_timeout_is_non_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    from sake.app.build import Goal

    # A gate timeout must be caught and reported as failure, not raised out of
    # /goal complete.
    runtime.goal = Goal(
        objective="dummy",
        gate_kind="shell",
        shell_gate="sleep 5",
        status="active",
    )

    async def _timeout(_cmd_input: object, context: object = None) -> object:
        raise ToolTimeoutError("command timed out")

    monkeypatch.setattr("sake.capability.tools.local.bash_tool", _timeout)
    passed, output = await runtime.check_goal_gate()

    assert passed is False
    assert "timed out" in output
    assert runtime.goal.status == "active"


@pytest.mark.asyncio
async def test_goal_pause_and_resume_toggles_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime, ask_user=_accept)
    from sake.app.build import Goal

    runtime.goal = Goal(
        objective="my goal",
        gate_kind="none",
        shell_gate="",
        status="active",
    )
    runtime.refresh_goal_context()

    pause_result = await router.run("/goal pause")
    assert runtime.goal.status == "paused"
    assert "paused" in pause_result.message.lower()
    assert "paused" in runtime.session.config.goal_context

    resume_result = await router.run("/goal resume")
    assert runtime.goal.status == "active"
    assert "resumed" in resume_result.message.lower()


@pytest.mark.asyncio
async def test_goal_clear_removes_goal_and_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime, ask_user=_accept)
    from sake.app.build import Goal

    runtime.goal = Goal(
        objective="something",
        gate_kind="none",
        shell_gate="",
        status="active",
    )
    runtime.refresh_goal_context()

    result = await router.run("/goal clear")

    assert runtime.goal is None
    assert runtime.session.config.goal_context == ""
    assert "cleared" in result.message.lower()


# ---------------------------------------------------------------------------
# §7 task stop-gate nudge
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_gate_nudges_when_tasks_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With an open task, the loop's pre_stop nudge injects a follow-up so the
    model gets one more turn before stopping."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    # Turn 1: model stops (no tool call). The nudge fires → turn 2: model stops
    # again, nudge fires once more → turn 3: cap reached, loop stops.
    provider = FakeProvider(
        [_response("done"), _response("done again"), _response("final")]
    )
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.tasks.apply("create", summary="unfinished work")
    runtime.refresh_task_ledger()

    result = await runtime.submit_user("go")
    assert result.status == LoopStatus.COMPLETED
    # The nudge ran at least once (gate count advanced). With 2 responses and a
    # cap of 2 nudges, the loop ran an extra turn it otherwise wouldn't have.
    assert runtime.run_state.task_gate_count >= 1
    # The nudge text reached the provider as a follow-up message.
    sent = [m.content for call in provider.calls for m in call["messages"]]
    assert any("incomplete task" in (c or "") for c in sent)


@pytest.mark.asyncio
async def test_stop_gate_silent_when_no_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no tasks, the stop-gate never nudges — the loop stops normally."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    await runtime.submit_user("go")
    assert runtime.run_state.task_gate_count == 0


@pytest.mark.asyncio
async def test_stop_gate_silent_when_tasks_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completed or abandoned tasks do not trigger the stop-gate."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.tasks.apply("create", summary="finished")
    runtime.tasks.apply("complete", id="T1")
    runtime.refresh_task_ledger()

    await runtime.submit_user("go")

    assert runtime.run_state.task_gate_count == 0


@pytest.mark.asyncio
async def test_stop_gate_caps_to_avoid_infinite_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that keeps stopping with open tasks must still terminate once the
    gate's ReAct cap is hit."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    # Enough responses to outlast the cap (default 2 nudges → 3 total turns).
    provider = FakeProvider([_response("x"), _response("x"), _response("x")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.tasks.apply("create", summary="never finished")

    result = await runtime.submit_user("go")
    assert result.status == LoopStatus.COMPLETED  # terminated, not max_steps
    assert runtime.run_state.task_gate_count == runtime._TASK_GATE_MAX_NUDGES


# ---------------------------------------------------------------------------
# §9 multi-threshold checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_threshold_checkpoints_fire_at_configured_fractions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crossing 40% and 80% of the window writes two distinct checkpoints."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.model = "gpt-4o"  # window 128_000
    runtime.session.config.compact_policy.checkpoint_thresholds = [0.4, 0.8]
    # disable idle compaction so only the threshold logic runs
    runtime.session.config.idle_compact_at_tokens = 0
    # ~100k tokens of content under conservative chars/3 fallback → 78%
    runtime.session.tape.append_user("x " * 145_000)

    runtime._maybe_threshold_checkpoints()

    ckpts = [
        e
        for e in runtime.session.tape.entries
        if e.kind.value == "event" and e.payload.get("type") == "checkpoint"
    ]
    reasons = [e.payload["data"]["reason"] for e in ckpts]
    assert "fill_40pct" in reasons
    assert "fill_80pct" not in reasons  # 78% < 80%
    assert 0.4 in runtime.run_state.fired_thresholds
    assert 0.8 not in runtime.run_state.fired_thresholds


@pytest.mark.asyncio
async def test_threshold_checkpoints_fire_once_per_fraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-checking after a fraction already fired doesn't write a duplicate."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done"), _response("done")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.model = "gpt-4o"
    runtime.session.config.compact_policy.checkpoint_thresholds = [0.4]
    runtime.session.config.idle_compact_at_tokens = 0
    runtime.session.tape.append_user("x " * 200_000)  # ~78% > 40%

    runtime._maybe_threshold_checkpoints()
    first_count = sum(
        1
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
        and e.payload.get("type") == "checkpoint"
        and e.payload["data"]["reason"] == "fill_40pct"
    )
    runtime._maybe_threshold_checkpoints()  # second call: already fired
    second_count = sum(
        1
        for e in runtime.session.tape.entries
        if e.kind.value == "event"
        and e.payload.get("type") == "checkpoint"
        and e.payload["data"]["reason"] == "fill_40pct"
    )
    assert first_count == 1
    assert second_count == 1  # no duplicate


@pytest.mark.asyncio
async def test_threshold_checkpoints_disabled_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty checkpoint_thresholds (default) writes no checkpoints."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("done")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.model = "gpt-4o"
    runtime.session.tape.append_user("x " * 200_000)

    runtime._maybe_threshold_checkpoints()
    ckpts = [
        e
        for e in runtime.session.tape.entries
        if e.kind.value == "event" and e.payload.get("type") == "checkpoint"
    ]
    assert ckpts == []


@pytest.mark.asyncio
async def test_threshold_checkpoints_reset_after_manual_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any successful compaction resets fired thresholds, including /compact."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = FakeProvider([_response("SUMMARY")])
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )
    runtime.model = "gpt-4o"
    runtime.session.config.compact_policy.checkpoint_thresholds = [0.4]
    runtime.session.config.idle_compact_at_tokens = 0
    for i in range(6):
        runtime.session.tape.append_user(("x " * 50_000) + str(i))
    runtime._maybe_threshold_checkpoints()
    assert runtime.run_state.fired_thresholds == {0.4}

    result = await runtime.compact()

    assert result.startswith("Compacted")
    assert runtime.run_state.fired_thresholds == set()


def test_every_command_method_resolves() -> None:
    # COMMANDS is stringly-typed (method names resolved by getattr), so pyright
    # can't catch a typo — guard it: every entry must name a real handler.
    for name, entry in COMMANDS.items():
        assert callable(getattr(SlashCommandRouter, entry.method, None)), name


# ---------------------------------------------------------------------------
# AgentSession — effective_reasoning / effective_max_tokens precedence
# ---------------------------------------------------------------------------


def test_effective_reasoning_defaults_to_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.enums import ReasoningLevel

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    # No provider, no override, no registry entry → NONE
    assert runtime.effective_reasoning() == ReasoningLevel.NONE


def test_effective_reasoning_set_reasoning_override_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.enums import ReasoningLevel

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    runtime.set_reasoning(ReasoningLevel.HIGH)

    assert runtime.effective_reasoning() == ReasoningLevel.HIGH


def test_effective_reasoning_provider_config_wins_over_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.enums import ReasoningLevel
    from sake.provider.types.provider_config import ProviderConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from sake.provider import create_client

    provider = create_client("anthropic@claude-opus-4-8")
    # Patch config with reasoning=MEDIUM
    provider.config = ProviderConfig(
        provider="anthropic",
        model="claude-opus-4-8",
        api_key="test-key",
        reasoning=ReasoningLevel.MEDIUM,
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.model = "claude-opus-4-8"

    assert runtime.effective_reasoning() == ReasoningLevel.MEDIUM


def test_effective_reasoning_override_beats_provider_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.enums import ReasoningLevel
    from sake.provider.types.provider_config import ProviderConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from sake.provider import create_client

    provider = create_client("anthropic@claude-opus-4-8")
    provider.config = ProviderConfig(
        provider="anthropic",
        model="claude-opus-4-8",
        api_key="test-key",
        reasoning=ReasoningLevel.MEDIUM,
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.model = "claude-opus-4-8"
    runtime.set_reasoning(ReasoningLevel.LOW)

    assert runtime.effective_reasoning() == ReasoningLevel.LOW


def test_effective_max_tokens_from_provider_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.provider_config import ProviderConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from sake.provider import create_client

    provider = create_client("anthropic@claude-opus-4-8")
    provider.config = ProviderConfig(
        provider="anthropic",
        model="claude-opus-4-8",
        api_key="test-key",
        max_tokens=5000,
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.model = "claude-opus-4-8"

    assert runtime.effective_max_tokens() == 5000


def test_effective_max_tokens_falls_back_to_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from sake.provider import create_client

    provider = create_client("anthropic@claude-opus-4-8")
    # config has no max_tokens set
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.model = "claude-opus-4-8"

    # Registry says 128_000 for claude-opus-4-8
    assert runtime.effective_max_tokens() == 128_000


def test_effective_max_tokens_none_for_unknown_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    runtime.model = "unknown-model-xyz"

    assert runtime.effective_max_tokens() is None


def test_provider_request_kwargs_returns_empty_when_no_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    assert runtime._provider_request_kwargs() == {}


def test_provider_request_kwargs_contains_translated_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.enums import ReasoningLevel
    from sake.provider.types.provider_config import ProviderConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from sake.provider import create_client

    provider = create_client("anthropic@claude-opus-4-8")
    provider.config = ProviderConfig(
        provider="anthropic",
        model="claude-opus-4-8",
        api_key="test-key",
        reasoning=ReasoningLevel.HIGH,
        max_tokens=8000,
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.model = "claude-opus-4-8"

    kwargs = runtime._provider_request_kwargs()

    assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert kwargs["output_config"] == {"effort": "high"}
    assert kwargs["max_tokens"] == 8000


# ---------------------------------------------------------------------------
# /reasoning slash command
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reasoning_command_no_arg_shows_current_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.enums import ReasoningLevel

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    result = await router.run("/reasoning")

    assert result.message == f"Reasoning: {ReasoningLevel.NONE.value}"


@pytest.mark.asyncio
async def test_reasoning_command_sets_level_and_reflects_in_effective(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.enums import ReasoningLevel

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    set_result = await router.run("/reasoning high")
    show_result = await router.run("/reasoning")

    assert "high" in set_result.message
    assert "applies next turn" in set_result.message
    assert runtime.effective_reasoning() == ReasoningLevel.HIGH
    assert show_result.message == "Reasoning: high"


@pytest.mark.asyncio
async def test_reasoning_command_invalid_arg_returns_error_and_no_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.provider.types.enums import ReasoningLevel

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    result = await router.run("/reasoning turbo")

    assert result.message.startswith("Unknown reasoning level")
    # State unchanged — still NONE
    assert runtime.effective_reasoning() == ReasoningLevel.NONE


# ---------------------------------------------------------------------------
# Cancellation: _run_subagent records subagent.cancelled and resets counter
# ---------------------------------------------------------------------------


class _BlockingProvider:
    """Provider whose stream_chat_completion parks until `release` is set."""

    def __init__(self) -> None:
        from sake.provider.types.provider_config import ProviderConfig

        self.entered: asyncio.Event = asyncio.Event()
        self.release: asyncio.Event = asyncio.Event()
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        raise NotImplementedError("use stream_chat_completion")

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.entered.set()
        await self.release.wait()  # blocks until cancelled
        # unreachable — cancellation raises CancelledError here
        yield StreamEvent(type="done", response=_response("never"))  # type: ignore[misc]

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


@pytest.mark.asyncio
async def test_run_subagent_records_cancelled_event_and_resets_counter(
    tmp_path: Path,
) -> None:
    """Cancelling a spawned sub-agent records subagent.cancelled and resets counter."""
    provider = _BlockingProvider()
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.session.tape.append_user("parent context")

    spawn = asyncio.create_task(runtime.spawn_subagent("blocked sub-task"))
    await asyncio.wait_for(provider.entered.wait(), 2)

    assert runtime.subagents_in_flight == 1

    spawn.cancel()

    # The sub-agent loop absorbs CancelledError and returns CANCELLED status,
    # so _run_subagent returns a string rather than raising. However, depending
    # on how asyncio propagates the cancel through the task boundary, the outer
    # create_task may itself still raise CancelledError. Handle both.
    try:
        result = await spawn
        # Absorbed path: returned a string
        assert isinstance(result, str)
    except asyncio.CancelledError:
        # Propagated path: still counts as correct cancellation handling
        pass

    assert runtime.subagents_in_flight == 0

    event_types = [
        e.payload["type"]
        for e in runtime.session.tape.entries
        if e.kind == TapeEntryKind.EVENT
    ]
    assert "subagent.cancelled" in event_types
    assert "subagent.finish" not in event_types


# ---------------------------------------------------------------------------
# PromptBundle — profile PromptPack loading (app/profile layer, not coder)
# ---------------------------------------------------------------------------


def test_prompt_bundle_absent_soul_has_no_fragments(tmp_path):
    bundle = PromptBundle.load(tmp_path)
    assert bundle.identity is None
    assert bundle.fragments() == []


def test_prompt_bundle_loads_soul_as_identity_fragment(tmp_path):
    (tmp_path / "soul.md").write_text("You are Aki.", encoding="utf-8")
    bundle = PromptBundle.load(tmp_path)
    assert bundle.identity == "You are Aki."
    assert bundle.fragments() == ["You are Aki."]


def test_prompt_bundle_blank_soul_is_empty(tmp_path):
    (tmp_path / "soul.md").write_text("   \n", encoding="utf-8")
    assert PromptBundle.load(tmp_path).fragments() == []


def test_anthropic_client_sends_both_auth_headers() -> None:
    """Third-party Anthropic-protocol gateways (Volcengine Ark, Cloudflare
    AI Gateway) require ``Authorization: Bearer``; api.anthropic.com wants
    ``X-Api-Key``. Send both with the same value so any of them accept us.
    """
    from sake.provider.clients.anthropic import AnthropicProvider
    from sake.provider.types.provider_config import ProviderConfig

    cfg = ProviderConfig(
        provider="anthropic",
        api_key="sk-test-xyz",
        base_url="https://ark.cn-beijing.volces.com/api/coding",
    )
    kwargs = AnthropicProvider._client_kwargs(cfg)
    # ponytail: both keys must be present, both with the same value, and
    # base_url must be passed through unchanged.
    assert kwargs["api_key"] == "sk-test-xyz"
    assert "auth_token" not in kwargs
    assert kwargs["default_headers"] == {"Authorization": "Bearer sk-test-xyz"}
    assert kwargs["base_url"] == "https://ark.cn-beijing.volces.com/api/coding"


def test_anthropic_client_kwargs_omits_auth_when_no_key() -> None:
    """No api_key → don't emit api_key or Bearer header (let SDK resolve env)."""
    from sake.provider.clients.anthropic import AnthropicProvider
    from sake.provider.types.provider_config import ProviderConfig

    cfg = ProviderConfig(provider="anthropic")
    kwargs = AnthropicProvider._client_kwargs(cfg)
    assert "api_key" not in kwargs
    assert "auth_token" not in kwargs
    assert "default_headers" not in kwargs


# --- C-H3: /run command (host lifecycle control) -----------------------------


@pytest.mark.asyncio
async def test_run_command_without_host_reports_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A router without a host says so rather than crashing."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    out = await router.run("/run")
    assert "unavailable" in out.message.lower()


@pytest.mark.asyncio
async def test_run_command_shows_snapshot_when_host_injected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/run shows the host snapshot label for the active session."""
    from sake.host import AgentHost, HostConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    host = AgentHost(
        workspace=tmp_path,
        store=runtime.store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    sid = host.adopt(runtime)
    router = SlashCommandRouter(runtime, host=host, active_session_id=sid)

    out = await router.run("/run")
    assert "idle" in out.message  # fresh session is idle


@pytest.mark.asyncio
async def test_run_pause_when_idle_reports_no_op(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/run pause on an idle run is rejected with a clear message."""
    from sake.host import AgentHost, HostConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    host = AgentHost(
        workspace=tmp_path,
        store=runtime.store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    sid = host.adopt(runtime)
    router = SlashCommandRouter(runtime, host=host, active_session_id=sid)

    out = await router.run("/run pause")
    assert "nothing to pause" in out.message.lower()


@pytest.mark.asyncio
async def test_run_cancel_when_idle_reports_no_op(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/run cancel on an idle run is rejected with a clear message."""
    from sake.host import AgentHost, HostConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    host = AgentHost(
        workspace=tmp_path,
        store=runtime.store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    sid = host.adopt(runtime)
    router = SlashCommandRouter(runtime, host=host, active_session_id=sid)

    out = await router.run("/run cancel")
    assert "nothing to cancel" in out.message.lower()


@pytest.mark.asyncio
async def test_run_unknown_subcommand_shows_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unknown /run subcommand falls back to usage help."""
    from sake.host import AgentHost, HostConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    host = AgentHost(
        workspace=tmp_path,
        store=runtime.store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    sid = host.adopt(runtime)
    router = SlashCommandRouter(runtime, host=host, active_session_id=sid)

    out = await router.run("/run bogus")
    assert "usage:" in out.message.lower()


@pytest.mark.asyncio
async def test_mcp_call_approval_leads_with_target_and_marks_truncation() -> None:
    prompts: list[str] = []

    async def ask(question: Question) -> str:
        prompts.append(question.prompt)
        return "deny"

    arguments = {"arguments": {"body": "x" * 900}, "server": "github", "tool": "merge"}
    approval = ApprovalRequest(
        request_id="approval-1",
        tool_name="mcp__call",
        tool_call_id="call_1",
        side_effect="network",
        permission="network",
        arguments_summary=json.dumps(arguments, sort_keys=True),
        options=[ApprovalOption("once", "Allow once"), ApprovalOption("deny", "Deny")],
    ).bind()
    await approval_event_handler(ask, set())(approval)

    lines = prompts[0].splitlines()
    assert lines[2:4] == ['server: "github"', 'tool: "merge"']
    assert lines[4].startswith('arguments: {"body": "xxx')
    assert lines[4].endswith("… [truncated, 912 chars total]")


@pytest.mark.asyncio
async def test_mcp_tools_respect_profile_allowlist_on_every_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.mcp_wiring import reload_mcp
    from sake.capability.codemode.dispatcher import ExecutorDispatcher
    from sake.profile import AgentProfile

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SAKE_MCP_MODE", raising=False)
    (tmp_path / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"docs": {"url": "https://example.com/mcp"}}}),
        encoding="utf-8",
    )
    app = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        profile=AgentProfile(
            name="reader", workspace=tmp_path, tools=frozenset({"read"})
        ),
    )
    assert app.mcp_manager.configs

    async def assert_mcp_absent() -> None:
        assert app.session.tools.names() == ["read"]
        assert "mcp__call" not in app.session.config.system_prompt
        call = _tool_call("top", "mcp__call", '{"server": "docs", "tool": "x"}')
        batch = await app.session.executor.execute([call])
        assert batch.results[0].status == "unknown_tool"
        dispatcher = ExecutorDispatcher(lambda: app.session)
        assert not dispatcher.is_allowed("mcp__call")
        nested = await dispatcher.dispatch("mcp__call", {"server": "docs"})
        assert nested.metadata["error_code"] == "PTC_TOOL_NOT_ALLOWED"

    await assert_mcp_absent()
    app.mcp_manager.prepare_on_demand(app.mcp_manager.configs)
    await assert_mcp_absent()
    await reload_mcp(app)
    await assert_mcp_absent()
    app.reload_extensions()
    await assert_mcp_absent()


@pytest.mark.asyncio
async def test_reload_rebuilds_job_tools_on_the_live_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.profile import AgentProfile

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    app = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )

    async def run_tool(name: str, arguments: dict[str, Any]) -> Any:
        call = _tool_call(name, name, json.dumps(arguments))
        return (await app.session.executor.execute([call])).results[0]

    started = await run_tool("job_start", {"command": "echo still-here"})
    job_id = started.metadata["job_id"]

    app.reload_extensions()

    assert {"job_start", "job_output", "job_wait", "job_kill"} <= set(
        app.session.tools.names()
    )
    await run_tool("job_wait", {"job_id": job_id})
    output = await run_tool("job_output", {"job_id": job_id})
    assert "still-here" in output.content

    restricted = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "s2"),
        trusted=True,
        profile=AgentProfile(
            name="r", workspace=tmp_path, tools=frozenset({"read", "job_output"})
        ),
    )
    restricted.reload_extensions()
    assert set(restricted.session.tools.names()) == {"read", "job_output"}
