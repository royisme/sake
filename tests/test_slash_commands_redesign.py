"""Slash-command redesign: effects, ChoicePicker flows, catalog, and /help."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sake import auth, config
from sake.app.build import build_app_runtime
from sake.app.commands.catalog import query_command_completions
from sake.app.commands.effects import (
    ClearSessionEffect,
    ExpandToolEffect,
    ForkSessionEffect,
    NewSessionEffect,
    OpenEditorEffect,
    OpenLoginWizardEffect,
    ResumeRunEffect,
    ResumeSessionEffect,
    SwitchProfileEffect,
    SwitchThemeEffect,
    SyncTranscriptEffect,
)
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.commands.router import SlashCommandRouter
from sake.app.tui import SakeApp
from sake.app.tui.command_flow import apply_theme
from sake.app.tui.dock_picker import SESSION_CANCEL, SESSION_NEW, DockPicker
from sake.host import AgentHost, HostConfig
from sake.session import FileTapeStore
from sake.swarm.service import SwarmService


class _PickerStub:
    """ChoicePicker fake returning queued answers and recording requests."""

    def __init__(self, *answers: str | None) -> None:
        self._answers = list(answers)
        self.requests: list[PickerRequest] = []

    async def __call__(self, request: PickerRequest) -> str | None:
        self.requests.append(request)
        return self._answers.pop(0) if self._answers else None


class _StubProvider:
    async def list_models(self) -> list[str]:
        return []


def _make_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    return build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))


def _router(
    runtime: Any,
    *,
    frontend: str = "headless",
    picker: _PickerStub | None = None,
    host: Any = None,
    active_session_id: str | None = None,
) -> SlashCommandRouter:
    return SlashCommandRouter(
        runtime,
        frontend=frontend,  # type: ignore[arg-type]
        picker=picker,
        host=host,
        active_session_id=active_session_id,
    )


def _seed_auth(profiles: dict[str, config.Profile]) -> None:
    config.save_auth(config.Auth(profiles=profiles))


def _patch_auth_clients(monkeypatch: pytest.MonkeyPatch) -> _StubProvider:
    provider = _StubProvider()

    def client_for_profile(name: str, model: str | None = None) -> _StubProvider:
        if name not in config.load_auth().profiles:
            raise KeyError(name)
        return provider

    monkeypatch.setattr(auth, "client_for_profile", client_for_profile)
    monkeypatch.setattr(auth, "current_client", lambda: provider)
    return provider


# --- 1. Single-entry effects & swarm gate -----------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("line", "frontend", "expected"),
    [
        ("/new", "tui", NewSessionEffect()),
        ("/new", "inline", NewSessionEffect()),
        ("/clear", "tui", ClearSessionEffect()),
        ("/clear", "inline", ClearSessionEffect()),
    ],
)
async def test_new_clear_emit_session_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    line: str,
    frontend: str,
    expected: object,
) -> None:
    router = _router(_make_runtime(tmp_path, monkeypatch), frontend=frontend)
    result = await router.run(line)
    assert result.effect == expected
    assert result.message == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["tui", "inline"])
async def test_resume_emits_resume_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frontend: str
) -> None:
    router = _router(_make_runtime(tmp_path, monkeypatch), frontend=frontend)
    no_arg = await router.run("/resume")
    assert no_arg.effect == ResumeSessionEffect(session_id=None)
    with_id = await router.run("/resume some-session")
    assert with_id.effect == ResumeSessionEffect(session_id="some-session")


@pytest.mark.asyncio
async def test_resume_missing_session_headless_no_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _router(_make_runtime(tmp_path, monkeypatch))
    result = await router.run("/resume no-such-session")
    assert result.message == "Session not found: no-such-session"
    assert result.effect is None


@pytest.mark.asyncio
async def test_fork_effect_and_empty_tape_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    router = _router(runtime, frontend="tui")
    empty = await router.run("/fork")
    assert empty.message == "Nothing to fork — the session is empty."
    assert empty.effect is None

    runtime.session.tape.append_user("hello")
    forked = await router.run("/fork")
    assert forked.effect == ForkSessionEffect()


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["tui", "inline"])
async def test_profile_emits_switch_profile_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frontend: str
) -> None:
    router = _router(_make_runtime(tmp_path, monkeypatch), frontend=frontend)
    assert (await router.run("/profile")).effect == SwitchProfileEffect(name=None)
    assert (await router.run("/profile qa")).effect == SwitchProfileEffect(name="qa")


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["tui", "inline"])
async def test_login_and_provider_add_emit_login_wizard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frontend: str
) -> None:
    router = _router(_make_runtime(tmp_path, monkeypatch), frontend=frontend)
    assert (await router.run("/login")).effect == OpenLoginWizardEffect()
    assert (await router.run("/provider add")).effect == OpenLoginWizardEffect()


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["tui", "inline"])
async def test_run_resume_emits_resume_run_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frontend: str
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    snapshot = SimpleNamespace(
        status=SimpleNamespace(value="paused"), reason=None, cycle=0, max_cycles=0
    )
    fake_host = SimpleNamespace(snapshot=lambda _sid: snapshot)
    router = _router(
        runtime,
        frontend=frontend,
        host=fake_host,
        active_session_id=runtime.record.meta.id,
    )
    result = await router.run("/run resume")
    assert result.effect == ResumeRunEffect()

    headless = _router(
        runtime,
        frontend="headless",
        host=fake_host,
        active_session_id=runtime.record.meta.id,
    )
    fallback = await headless.run("/run resume")
    assert fallback.effect is None
    assert "Resume not yet wired" in fallback.message


@pytest.mark.asyncio
async def test_editor_effect_and_headless_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    for frontend in ("tui", "inline"):
        result = await _router(runtime, frontend=frontend).run("/editor")
        assert result.effect == OpenEditorEffect()
    fallback = await _router(runtime).run("/editor")
    assert fallback.effect is None
    assert fallback.message == "Editor is only available in the interactive TUI/Inline."


@pytest.mark.asyncio
async def test_theme_effect_and_inline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    tui = _router(runtime, frontend="tui")
    assert (await tui.run("/theme")).effect == SwitchThemeEffect(name=None)
    assert (await tui.run("/theme nord")).effect == SwitchThemeEffect(name="nord")
    inline = await _router(runtime, frontend="inline").run("/theme")
    assert inline.effect is None
    assert inline.message == "Themes are only available in the interactive TUI."


@pytest.mark.asyncio
async def test_rewind_direct_emits_sync_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    entry = runtime.session.tape.append_user("turn one")
    router = _router(runtime, frontend="tui")
    result = await router.run(f"/rewind {entry.id}")
    assert result.message == f"Rewound to entry {entry.id}"
    assert result.effect == SyncTranscriptEffect()


@pytest.mark.asyncio
async def test_expand_effect_inline_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    inline = _router(runtime, frontend="inline")
    assert (await inline.run("/expand")).effect == ExpandToolEffect(index=None)
    assert (await inline.run("/expand 2")).effect == ExpandToolEffect(index=2)
    tui = await _router(runtime, frontend="tui").run("/expand")
    assert tui.effect is None
    assert tui.message == "/expand is only available in --inline mode."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "line", ["/new", "/clear", "/resume", "/fork", "/profile qa", "/rewind 1"]
)
async def test_swarm_gate_blocks_session_lifecycle_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    runtime.session.tape.append_user("hi")
    sid = runtime.record.meta.id

    def factory(_ws: Path, **_kwargs: Any) -> Any:
        return runtime

    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=factory,
        config=HostConfig(),
    )
    service = SwarmService(host, swarm_id="sw-test", coordinator_sid=sid)
    host.services.append(service)
    router = _router(runtime, frontend="tui", host=host, active_session_id=sid)
    result = await router.run(line)
    assert result.effect is None
    assert "Swarm sw-test is active" in result.message
    assert "/swarm stop" in result.message


@pytest.mark.asyncio
async def test_resume_internal_worker_session_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    record = runtime.store.create(cwd=tmp_path, session_id="worker-1")
    record.meta.internal = True
    record.tape.rewrite()
    result = await _router(runtime).run("/resume worker-1")
    assert result.effect is None
    assert "internal swarm worker session" in result.message


# --- 2. /switch & /provider interactive flows -------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["tui", "inline"])
async def test_switch_no_providers_emits_login_wizard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frontend: str
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth({})
    router = _router(runtime, frontend=frontend)
    result = await router.run("/switch")
    assert result.effect == OpenLoginWizardEffect()


@pytest.mark.asyncio
async def test_switch_no_providers_headless_text_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth({})
    result = await _router(runtime).run("/switch")
    assert result.effect is None
    assert "No provider configured" in result.message
    assert "/login" in result.message


@pytest.mark.asyncio
async def test_switch_one_provider_picks_model_without_provider_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _patch_auth_clients(monkeypatch)
    _seed_auth({"only": config.Profile(provider="openai", models=["m1", "m2"])})
    picker = _PickerStub("m2")
    router = _router(runtime, frontend="tui", picker=picker)
    result = await router.run("/switch")
    assert len(picker.requests) == 1
    assert picker.requests[0].prompt == "Choose model for only"
    assert [o.value for o in picker.requests[0].options] == ["m1", "m2"]
    assert result.message == "Switched to only@m2"
    assert (runtime.profile, runtime.model) == ("only", "m2")


@pytest.mark.asyncio
async def test_switch_one_provider_one_model_switches_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _patch_auth_clients(monkeypatch)
    _seed_auth({"only": config.Profile(provider="openai", models=["m1"])})
    picker = _PickerStub()
    result = await _router(runtime, frontend="tui", picker=picker).run("/switch")
    assert picker.requests == []
    assert result.message == "Switched to only@m1"


@pytest.mark.asyncio
async def test_switch_two_providers_opens_searchable_provider_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _patch_auth_clients(monkeypatch)
    _seed_auth(
        {
            "alpha": config.Profile(provider="openai", models=["a1", "a2"]),
            "beta": config.Profile(provider="anthropic", models=["b1"]),
        }
    )
    runtime.profile = "alpha"
    picker = _PickerStub("beta")
    result = await _router(runtime, frontend="tui", picker=picker).run("/switch")
    assert picker.requests[0].prompt == "Select a provider"
    assert picker.requests[0].searchable is True
    assert [o.value for o in picker.requests[0].options] == ["alpha", "beta"]
    assert result.message == "Switched to beta@b1"


@pytest.mark.asyncio
async def test_switch_provider_picker_esc_cancels_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth(
        {
            "alpha": config.Profile(provider="openai", models=["a1"]),
            "beta": config.Profile(provider="anthropic", models=["b1"]),
        }
    )
    picker = _PickerStub(None)
    result = await _router(runtime, frontend="tui", picker=picker).run("/switch")
    assert result.message == ""
    assert result.effect is None


@pytest.mark.asyncio
async def test_provider_remove_picker_excludes_active_and_confirms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth(
        {
            "local": config.Profile(provider="openai", models=["m1"]),
            "cloud": config.Profile(provider="anthropic", models=["c1"]),
        }
    )
    runtime.profile = "local"
    picker = _PickerStub("cloud", "confirm")
    result = await _router(runtime, frontend="tui", picker=picker).run(
        "/provider remove"
    )
    assert [o.value for o in picker.requests[0].options] == ["cloud"]
    assert picker.requests[1].prompt == "Confirm removing provider 'cloud'?"
    assert [o.value for o in picker.requests[1].options] == ["cancel", "confirm"]
    assert result.message == "Removed profile 'cloud'."
    assert "cloud" not in config.load_auth().profiles


@pytest.mark.asyncio
async def test_provider_remove_cancel_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth(
        {
            "local": config.Profile(provider="openai", models=["m1"]),
            "cloud": config.Profile(provider="anthropic", models=["c1"]),
        }
    )
    runtime.profile = "local"
    picker = _PickerStub("cloud", "cancel")
    result = await _router(runtime, frontend="tui", picker=picker).run(
        "/provider remove"
    )
    assert result.message == "Cancelled."
    assert "cloud" in config.load_auth().profiles


@pytest.mark.asyncio
async def test_provider_refresh_no_arg_refreshes_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    _seed_auth(
        {
            "alpha": config.Profile(provider="openai"),
            "beta": config.Profile(provider="anthropic"),
        }
    )
    calls: list[str] = []

    async def fake_refresh(name: str) -> list[str]:
        calls.append(name)
        return ["m1", "m2"]

    monkeypatch.setattr(auth, "refresh_models", fake_refresh)
    result = await _router(runtime).run("/provider refresh")
    assert calls == ["alpha", "beta"]
    assert result.message == "alpha: 2 models\nbeta: 2 models"


# --- 3. Targeted pickers -----------------------------------------------------


@pytest.mark.asyncio
async def test_reasoning_picker_select_noop_esc_and_headless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    current = runtime.effective_reasoning()
    headless = await _router(runtime).run("/reasoning")
    assert headless.message == f"Reasoning: {current.value}"

    picker = _PickerStub("high" if current.value != "high" else "low")
    chosen = await _router(runtime, frontend="tui", picker=picker).run("/reasoning")
    assert picker.requests[0].prompt == "Select reasoning level"
    assert [o.value for o in picker.requests[0].options] == [
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]
    assert runtime.effective_reasoning().value in ("high", "low")
    assert "Reasoning set to" in chosen.message

    same_level = runtime.effective_reasoning().value
    noop = await _router(runtime, frontend="tui", picker=_PickerStub(same_level)).run(
        "/reasoning"
    )
    assert noop.message == f"Reasoning already set to {same_level}."

    esc = await _router(runtime, frontend="tui", picker=_PickerStub(None)).run(
        "/reasoning"
    )
    assert esc.message == ""


@pytest.mark.asyncio
async def test_rewind_picker_lists_checkpoints_and_user_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    tape = runtime.session.tape
    first = tape.append_user("first turn")
    second = tape.append_user("x" * 80)
    third = tape.append_user("third turn")
    router = _router(runtime, frontend="tui")
    await router.run("/checkpoint mylabel")

    picker = _PickerStub(str(first.id))
    result = await _router(runtime, frontend="tui", picker=picker).run("/rewind")
    options = picker.requests[0].options
    assert "[checkpoint: mylabel]" in options[0].label
    assert options[0].value == str(third.id)
    user_options = options[1:]
    assert [o.value for o in user_options] == [str(second.id), str(first.id)]
    long_preview = user_options[0].label.split("  ", 1)[1]
    assert long_preview == "x" * 59 + "…"
    assert len(long_preview) == 60
    assert result.message == f"Rewound to entry {first.id}"
    assert result.effect == SyncTranscriptEffect()


@pytest.mark.asyncio
async def test_rewind_empty_tape_with_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    picker = _PickerStub()
    result = await _router(runtime, frontend="tui", picker=picker).run("/rewind")
    assert result.message == "Nothing to rewind."
    assert picker.requests == []


def _write_skill(root: Path, name: str, description: str) -> None:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\nBody\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_skill_picker_discovers_disabled_and_global_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    skills_root = tmp_path / "global-skills"
    for name in ("enabled-skill", "disabled-skill", "global-skill", "plain-skill"):
        _write_skill(skills_root, name, f"{name} desc")
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(skills_root))
    config.save_prefs(config.Prefs(disabled_skills=["global-skill"]))
    config.save_project_prefs(
        tmp_path, config.Prefs(disabled_skills=["disabled-skill"])
    )

    router = _router(runtime)
    disabled = await router.run("/skill disable enabled-skill")
    assert "disabled" in disabled.message
    assert all(s.name != "enabled-skill" for s in runtime.skills)

    picker = _PickerStub("enabled-skill")
    result = await _router(runtime, frontend="tui", picker=picker).run("/skill")
    labels = {o.value: o.label for o in picker.requests[0].options}
    assert "[disabled]" in labels["enabled-skill"]
    assert "[disabled]" in labels["disabled-skill"]
    assert "[disabled globally]" in labels["global-skill"]
    assert "[enabled]" in labels["plain-skill"]
    assert result.message == "Skill enabled-skill enabled."
    assert "enabled-skill" in [s.name for s in runtime.skills]

    global_picker = _PickerStub("global-skill")
    global_result = await _router(runtime, frontend="tui", picker=global_picker).run(
        "/skill"
    )
    assert global_result.message == (
        "Skill 'global-skill' is disabled globally in ~/.sake/settings.json; "
        "edit global settings to re-enable."
    )


@pytest.mark.asyncio
async def test_theme_picker_esc_same_and_new_theme_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_runtime(tmp_path, monkeypatch)
    messages: list[str] = []

    async def append_message(_kind: str, text: str) -> None:
        messages.append(text)

    async def run_theme(answer: str | None) -> tuple[Any, _PickerStub]:
        picker = _PickerStub(answer)
        controller = SimpleNamespace(
            available_themes=["nord", "dracula"],
            theme="nord",
            app=SimpleNamespace(pick=picker),
            _append_message=append_message,
        )
        await apply_theme(controller, [])
        return controller, picker

    controller, picker = await run_theme(None)
    assert picker.requests[0].searchable is True
    assert messages == []
    assert controller.theme == "nord"

    _, _ = await run_theme("nord")
    assert messages == ["Theme already set to nord."]

    messages.clear()
    controller, _ = await run_theme("dracula")
    assert controller.theme == "dracula"
    assert messages == ["Theme set to dracula (saved)."]
    assert config.load_prefs().theme == "dracula"


# --- 4. DockPicker searchable session shortcuts ------------------------------


@pytest.mark.asyncio
async def test_dock_picker_session_controls_footer_and_ctrl_d(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    hint = "Enter select · Ctrl+N new · Ctrl+R refresh · Ctrl+D cancel run · Esc close"
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)

        def request(options: list[PickerOption]) -> PickerRequest:
            return PickerRequest(
                prompt="Select a session",
                options=options,
                searchable=True,
                footer_hint=hint,
                session_controls=True,
            )

        task = asyncio.ensure_future(
            picker.ask_nullable(
                request(
                    [
                        PickerOption("Session A", "sess-a"),
                        PickerOption("Session B", "sess-b"),
                        PickerOption("+ New session", SESSION_NEW),
                    ]
                )
            )
        )
        await pilot.pause()
        await pilot.pause()
        footer = picker.query_one("#picker-footer")
        assert footer.has_class("visible")
        assert hint in str(footer._Static__content)
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert await asyncio.wait_for(task, timeout=2.0) == f"{SESSION_CANCEL}sess-a"

        task2 = asyncio.ensure_future(
            picker.ask_nullable(
                request(
                    [
                        PickerOption("+ New session", SESSION_NEW),
                        PickerOption("Session A", "sess-a"),
                    ]
                )
            )
        )
        await pilot.pause()
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert not task2.done()
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert await asyncio.wait_for(task2, timeout=2.0) == SESSION_NEW

        task3 = asyncio.ensure_future(
            picker.ask_nullable(request([PickerOption("Session A", "sess-a")]))
        )
        await pilot.pause()
        await pilot.press("z", "z", "z")
        await pilot.pause()
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert not task3.done()
        await pilot.press("escape")
        await pilot.pause()
        assert await asyncio.wait_for(task3, timeout=2.0) is None


# --- 5. Shared catalog & autocomplete safety ---------------------------------


def test_catalog_hidden_commands_threshold() -> None:
    bare = {i.name for i in query_command_completions("", frontend="tui")}
    for hidden in ("switch", "models", "undo"):
        assert hidden not in bare
    prefixed = {i.name for i in query_command_completions("sw", frontend="tui")}
    assert "switch" in prefixed
    assert "swarm" in prefixed
    undo = {i.name for i in query_command_completions("un", frontend="tui")}
    assert "undo" in undo


def test_catalog_frontend_only_filtering() -> None:
    assert "theme" in {i.name for i in query_command_completions("", frontend="tui")}
    for frontend in ("inline", "headless"):
        names = {i.name for i in query_command_completions("", frontend=frontend)}
        assert "theme" not in names
    assert "expand" in {
        i.name for i in query_command_completions("", frontend="inline")
    }
    for frontend in ("tui", "headless"):
        names = {i.name for i in query_command_completions("", frontend=frontend)}
        assert "expand" not in names
    assert query_command_completions("theme", frontend="inline") == []
    assert query_command_completions("expand", frontend="tui") == []


def test_catalog_custom_builtin_wins_and_requires_args() -> None:
    custom = {
        "help": SimpleNamespace(template="shadow $1", description="shadow"),
        "review": SimpleNamespace(template="Review $1", description="Review it"),
        "plain": SimpleNamespace(template="Just text", description="Plain"),
    }
    items = query_command_completions("", frontend="tui", custom_commands=custom)
    names = [i.name for i in items]
    assert names.count("help") == 1
    help_item = next(i for i in items if i.name == "help")
    assert help_item.description != "shadow"
    by_name = {i.name: i for i in items}
    assert by_name["review"].requires_args is True
    assert by_name["plain"].requires_args is False


@pytest.mark.asyncio
async def test_autocomplete_requires_args_prefills_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    runtime.commands["help"] = SimpleNamespace(  # type: ignore[dict-item]
        template="shadow", description="shadow"
    )
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/"
        composer.post_message(composer.TextChanged("/"))
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete")
        option_ids = [str(ac.get_option_at_index(i).id) for i in range(ac.option_count)]
        assert len(option_ids) == len(set(option_ids))

        started: list[str] = []
        original_start = pilot.app.controller._start_turn

        def capture(text: str, **_kw: Any) -> None:
            started.append(text)
            return original_start(text, **_kw)

        pilot.app.controller._start_turn = capture  # type: ignore[method-assign]
        composer.text = "/ren"
        composer.post_message(composer.TextChanged("/ren"))
        await pilot.pause()
        assert ac.selected_command == "rename"
        await pilot.press("enter")
        await pilot.pause()
        assert composer.text == "/rename "
        assert started == []


# --- 6. Progressive /help & broken signifiers --------------------------------


@pytest.mark.asyncio
async def test_help_default_groups_descriptions_and_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _router(_make_runtime(tmp_path, monkeypatch), frontend="tui")
    msg = (await router.run("/help")).message
    assert "Core:" in msg
    assert "Workflow & Extensions:" in msg
    assert "Switch model or refresh catalog" in msg
    assert "Run /help all for advanced commands" in msg
    assert "Advanced:" not in msg
    assert "\n  /fork" not in msg
    assert "\n  /switch" not in msg


@pytest.mark.asyncio
async def test_help_all_includes_advanced_custom_and_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    runtime.commands["mine"] = SimpleNamespace(  # type: ignore[dict-item]
        description="Mine does things", source="mine.md"
    )
    msg = (await _router(runtime, frontend="tui").run("/help all")).message
    assert "Advanced:" in msg
    assert "\n  /fork" in msg
    assert "/mine" in msg
    assert "Mine does things" in msg
    assert "/skill:<name> [args]" in msg


@pytest.mark.asyncio
async def test_help_single_command_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    runtime.commands["mine"] = SimpleNamespace(  # type: ignore[dict-item]
        description="Mine does things", source="mine.md"
    )
    router = _router(runtime, frontend="tui")
    for line in ("/help model", "/help /model"):
        msg = (await router.run(line)).message
        assert "/model [<provider>@<model> | <model> | refresh]" in msg
        assert "Switch model or refresh catalog" in msg
        assert "Aliases:" in msg
        assert "/switch" in msg
        assert "/models" in msg

    alias_msg = (await router.run("/help switch")).message
    assert "Alias of: /model" in alias_msg
    assert "/switch [<provider> [model]]" in alias_msg

    custom_msg = (await router.run("/help mine")).message
    assert "/mine (custom command)" in custom_msg
    assert "Mine does things" in custom_msg

    unknown = await router.run("/help nope")
    assert unknown.message == "Unknown command: /nope. Run /help."


@pytest.mark.asyncio
async def test_task_list_returns_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _router(_make_runtime(tmp_path, monkeypatch))
    await router.run("/task add Fix the thing")
    listed = await router.run("/task list")
    assert "Fix the thing" in listed.message
    assert listed.message == (await router.run("/task")).message


@pytest.mark.asyncio
async def test_goal_displays_runtime_cap_not_phantom_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path, monkeypatch)
    router = _router(runtime)
    await router.run("/goal ship the widget")
    msg = (await router.run("/goal")).message
    cap = runtime.session.config.max_goal_react
    assert f"judge re-entries: 0/{cap}" in msg
    assert "/config" not in msg


@pytest.mark.asyncio
async def test_compose_task_attaches_judge_goal_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _router(_make_runtime(tmp_path, monkeypatch))
    result = await router.run("/compose build the widget")
    assert "(judge goal attached)" in result.message
    assert result.prompt == "build the widget"


def test_missing_auth_profile_does_not_fabricate_active_model_in_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.tui.statusbar import build_status_data

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    config.save_prefs(config.Prefs(profile="local", model="group/muse-ember-free"))
    config.save_auth(config.Auth(profiles={}))

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    assert runtime.provider is None
    assert runtime.profile is None
    assert runtime.model is None
    status = build_status_data(runtime)
    assert status.profile is None
    assert status.model is None
