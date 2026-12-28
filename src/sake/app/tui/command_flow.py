"""Slash command effect dispatcher and TUI-local interactive command flows."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any

from textual.containers import VerticalScroll
from textual.css.query import NoMatches

from sake import auth
from sake.agent.loop import LoopStatus
from sake.app.commands import SlashCommandRouter
from sake.app.commands.effects import (
    ClearSessionEffect,
    EditVoicePromptEffect,
    ForkSessionEffect,
    FrontendEffect,
    NewSessionEffect,
    OpenEditorEffect,
    OpenLoginWizardEffect,
    OpenVoiceSetupEffect,
    ResumeRunEffect,
    ResumeSessionEffect,
    RetryVoiceEffect,
    SwitchProfileEffect,
    SwitchThemeEffect,
    SyncTranscriptEffect,
    ToggleSidebarEffect,
)
from sake.app.commands.models_cmd import cycle_next_model
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.tui import ui_sync, voice_binding
from sake.app.tui.dock_picker import (
    SESSION_CANCEL,
    SESSION_NEW,
    SESSION_REFRESH,
)
from sake.app.tui.live_sessions import (
    attach_runtime_listeners,
    create_and_switch_session,
    detach_runtime_listeners,
    fork_and_switch_session,
    render_session_row,
    replay_session,
    switch_session,
)
from sake.app.tui.screens.modals.login import LoginScreen
from sake.app.tui.turn_settlement import (
    is_active_owner,
    is_armed_judge_goal,
    settle_final_turn,
    wait_for_turn,
)
from sake.app.tui.turns import _update_turn_header
from sake.app.tui.widgets import Composer
from sake.config import load_prefs, save_prefs
from sake.host import HostTurnResult

if TYPE_CHECKING:
    from sake.profile import AgentProfile

_RESUME_PROMPT = (
    "Continue from the persisted task ledger and latest evidence. "
    "Do not repeat completed work. Verify before declaring completion."
)
_SESSION_FOOTER_HINT = (
    "Enter select · Ctrl+N new · Ctrl+R refresh · Ctrl+D cancel run · Esc close"
)


async def run_command(app: Any, text: str) -> None:
    """Run one slash command through the router and execute any declarative effect."""
    assert app.router is not None and app.runtime is not None
    result = await app.router.run(text)
    if result.message:
        await app._append_message("system", result.message)
    if result.effect is not None:
        await _apply_effect(app, result.effect)
    command_name = text.lstrip().split(maxsplit=1)[0].lower() if text.strip() else ""
    if command_name in ("/undo", "/rewind") and isinstance(
        result.effect, SyncTranscriptEffect
    ):
        from sake.app.tui import streaming as _streaming

        label = "Undone" if command_name == "/undo" else "Rewound"
        await _streaming.show_rollback_transient(app, label)
    ui_sync.sync_chrome(app)
    app._refresh_goal_bar()
    app._refresh_task_tree()
    if isinstance(result.effect, ToggleSidebarEffect):
        from sake.app.tui.focus_router import has_blocking_overlay
        from sake.app.tui.views.sidebar.workspace import WorkspaceSidebar

        with suppress(Exception):
            sidebar = app.query_one("#sidebar", WorkspaceSidebar)
            if sidebar.mode != "hidden" and not has_blocking_overlay(app.app):
                sidebar.focus_sidebar()
    if result.should_quit:
        await app._goodbye_exit()
        return
    if result.prompt is not None:
        await app._submit_user_turn(result.prompt)


async def _apply_effect(app: Any, effect: FrontendEffect) -> None:
    if isinstance(effect, OpenLoginWizardEffect):
        await app._login_wizard()
    elif isinstance(effect, OpenVoiceSetupEffect):
        await voice_binding.open_setup(app.app)
    elif isinstance(effect, EditVoicePromptEffect):
        voice_binding.edit_prompt(app.app, effect.mode)
    elif isinstance(effect, RetryVoiceEffect):
        voice_binding.retry(app.app)
    elif isinstance(effect, SwitchThemeEffect):
        await app._apply_theme([effect.name] if effect.name else [])
    elif isinstance(effect, ToggleSidebarEffect):
        from sake.app.tui.focus_router import toggle_sidebar

        toggle_sidebar(app.app, effect.mode)
    elif isinstance(effect, ResumeRunEffect):
        await resume_run(app)
    elif isinstance(effect, OpenEditorEffect):
        await app._editor_command()
    elif isinstance(effect, NewSessionEffect):
        await create_and_switch_session(app)
        await app._append_message("system", "Started a new session.")
    elif isinstance(effect, ClearSessionEffect):
        await create_and_switch_session(app)
        await app._append_message(
            "system", "Cleared transcript and started a new session."
        )
    elif isinstance(effect, ForkSessionEffect):
        new_id = await fork_and_switch_session(app)
        if new_id is None:
            await app._append_message(
                "system", "Nothing to fork — the session is empty."
            )
        else:
            await app._append_message("system", f"Forked into new session: {new_id}")
    elif isinstance(effect, ResumeSessionEffect):
        if effect.session_id is None:
            await app._sessions_picker()
        else:
            try:
                await switch_session(app, effect.session_id)
            except (FileNotFoundError, ValueError):
                await app._append_message(
                    "system", f"Session not found: {effect.session_id}"
                )
                return
            await app._append_message("system", f"Resumed session: {effect.session_id}")
    elif isinstance(effect, SwitchProfileEffect):
        await profile_picker(app, [effect.name] if effect.name else [])
    elif isinstance(effect, SyncTranscriptEffect):
        await replay_session(app)


async def resume_run(app: Any) -> None:
    """Resume the active host run through the normal TUI turn renderer."""
    assert app.host is not None and app.runtime is not None
    sid = app.app.active_session_id
    runtime = app.runtime
    if sid is None or app.host.snapshot(sid).status.value not in ("paused", "failed"):
        await app._append_message("system", "Nothing to resume.")
        return
    cycle_one_settled = False

    async def on_turn(_ctx: object) -> HostTurnResult:
        nonlocal cycle_one_settled
        result = await app._run_agent_turn(
            _RESUME_PROMPT,
            target_sid=sid,
            target_runtime=runtime,
        )
        cycle_one_settled = getattr(
            result, "status", None
        ) != LoopStatus.MAX_STEPS or not is_armed_judge_goal(runtime)
        return HostTurnResult(loop_result=result)

    try:
        submission = await app.host.resume(sid, on_turn=on_turn)
        final_result = await wait_for_turn(submission)
        final_loop = getattr(final_result, "loop_result", None)
        await settle_final_turn(
            app,
            final_loop,
            sid,
            runtime,
            cycle_one_settled=cycle_one_settled,
            update_header=_update_turn_header,
        )
    finally:
        if is_active_owner(app, sid, runtime):
            ui_sync.finish_turn_chrome(app)


async def clear_transcript(app: Any) -> None:
    """Wipe the on-screen conversation and reset per-turn UI tracking."""
    await app._stop_stream()
    app._stop_spinner()
    await app.query_one("#transcript", VerticalScroll).remove_children()
    app._transcript.clear()
    app._turn_had_assistant = False
    app._tool_views.clear()
    with suppress(NoMatches, AttributeError):
        app._dock().pending_queue.clear()
    ui_sync.sync_chrome(app)


async def sessions_picker(app: Any) -> None:
    """Open the searchable dock picker and switch to one host session."""
    assert app.runtime is not None and app.host is not None
    while True:
        sessions = app.runtime.store.list()
        if not sessions:
            await app._append_message("system", "No saved sessions.")
            return
        loaded = {meta.id for meta in app.host.list_sessions()}
        options = [
            PickerOption(
                label=render_session_row(
                    meta,
                    app.host.snapshot(meta.id) if meta.id in loaded else None,
                ),
                value=meta.id,
            )
            for meta in sessions
        ]
        options.append(PickerOption(label="+ New session  (Ctrl+N)", value=SESSION_NEW))
        request = PickerRequest(
            prompt="Select a session",
            options=options,
            searchable=True,
            footer_hint=_SESSION_FOOTER_HINT,
            session_controls=True,
        )
        chosen = await app.app.pick(request)
        if chosen is None:
            return
        if chosen == SESSION_REFRESH:
            continue
        if chosen == SESSION_NEW:
            chosen = app.host.open_session(None).record.meta.id
            break
        if chosen.startswith(SESSION_CANCEL):
            await app.host.cancel(chosen.removeprefix(SESSION_CANCEL))
            app.notify("Session cancelled.")
            continue
        break
    await switch_session(app, chosen)
    await app._append_message("system", f"Resumed session: {chosen}")
    ui_sync.sync_chrome(app)
    app._refresh_goal_bar()
    app._refresh_task_tree()


async def editor_command(app: Any) -> None:
    """Open the composer text in $EDITOR, then load it back."""
    composer = app.query_one("#prompt-input", Composer)
    try:
        text = edit_externally(app, composer.text)
        if text is not None:
            composer.text = text.rstrip("\n")
    except OSError as exc:
        await app._append_message("system", f"Editor failed: {exc}")
    app._dock().focus_input()


def edit_externally(app: Any, text: str) -> str | None:
    """Edit ``text`` in $EDITOR; ``None`` when the editor reports a failure."""
    import os
    import shlex
    import subprocess
    import tempfile

    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(text)
        tmp_path = tmp.name
    try:
        with app.suspend():
            done = subprocess.run([*shlex.split(editor), tmp_path], check=False)
        if done.returncode != 0:
            return None
        with open(tmp_path, encoding="utf-8") as fh:
            return fh.read()
    finally:
        with suppress(FileNotFoundError):
            os.unlink(tmp_path)


async def apply_theme(app: Any, args: list[str]) -> None:
    """Handle /theme [name] via searchable picker or direct selection."""
    if not args:
        themes = sorted(app.available_themes)
        chosen = await app.app.pick(
            PickerRequest(
                prompt="Select a color theme",
                options=[
                    PickerOption(
                        label=f"{'●' if name == app.theme else ' '} {name}",
                        value=name,
                    )
                    for name in themes
                ],
                searchable=True,
            )
        )
        if chosen is None:
            return
        if chosen == app.theme:
            await app._append_message("system", f"Theme already set to {chosen}.")
            return
        name = chosen
    else:
        name = args[0]
        if name not in app.available_themes:
            await app._append_message(
                "system", f"Unknown theme: {name}. Run /theme to pick."
            )
            return
    app.theme = name
    prefs = load_prefs()
    prefs.theme = name
    save_prefs(prefs)
    await app._append_message("system", f"Theme set to {name} (saved).")
    ui_sync.sync_chrome(app)


async def login_wizard(app: Any) -> None:
    """Open the guided login screen and apply the saved provider."""
    result = await app.push_screen_wait(LoginScreen())
    if result is None:
        app.notify("Login cancelled.")
        return
    assert app.runtime is not None
    app.runtime.switch_provider(
        auth.current_client(),
        profile=result["profile"],
        model=result["model"],
    )
    ui_sync.sync_chrome(app)
    app.notify(
        f"Logged in as {result['profile']}@{result['model']}",
        severity="information",
    )


async def switch_profile(app: Any, profile: AgentProfile) -> None:
    """Rebuild the live runtime under ``profile`` as a fresh host session."""
    from sake.app.build import build_app_runtime

    app_obj = app.app
    old_runtime = app_obj.runtime
    if old_runtime is not None:
        detach_runtime_listeners(app, old_runtime)
    app_obj.runtime = build_app_runtime(
        app_obj.workspace,
        store=app_obj.store,
        session_id=None,
        continue_latest=False,
        ask_user=app_obj.ask_user,
        provider=app_obj.provider,
        trusted=app_obj.trusted,
        profile=profile,
        interactive=True,
    )
    attach_runtime_listeners(app, app_obj.runtime)
    host = app_obj.host
    app_obj.active_session_id = host.adopt(app_obj.runtime)
    app.turns = host._manager_for(app_obj.active_session_id)
    app.router = SlashCommandRouter(
        app_obj.runtime,
        app_obj.ask_user,
        host=host,
        active_session_id=app_obj.active_session_id,
        frontend="tui",
        picker=app_obj.pick,
    )
    app_obj.active_profile = profile
    ui_sync.sync_chrome(app)
    app._refresh_goal_bar()
    app._refresh_task_tree()


async def profile_picker(app: Any, args: list[str]) -> None:
    """Pick or switch the active Agent Persona via the FIFO dock queue."""
    from sake.profile import ProfileRegistry

    registry = ProfileRegistry.discover(app.app.workspace)
    active_name = getattr(getattr(app.app, "active_profile", None), "name", None)

    if args:
        name = args[0]
        try:
            profile = registry.get(name)
        except KeyError:
            await app._append_message("system", f"Unknown agent persona: {name}")
            return
    else:
        names = registry.names()
        if not names:
            await app._append_message("system", "No agent personas available.")
            return
        options = [
            PickerOption(
                label=f"{'●' if n == active_name else ' '} {n}",
                value=n,
            )
            for n in names
        ]
        chosen = await app.app.pick(
            PickerRequest(
                prompt="Switch agent persona (starts a new session)",
                options=options,
                searchable=True,
            )
        )
        if chosen is None:
            return
        name = chosen
        try:
            profile = registry.get(name)
        except KeyError:
            await app._append_message("system", f"Unknown agent persona: {name}")
            return

    await app._clear_transcript()
    await switch_profile(app, profile)
    await app._append_message(
        "system",
        f"Switched agent persona to {name} "
        "(new session started; previous session saved in /sessions).",
    )


def cycle_model(app: Any) -> None:
    """Cycle to the next configured provider@model and refresh the status bar."""
    if app.runtime is None:
        return
    switched = cycle_next_model(app.runtime)
    if switched is None:
        app.notify(
            "Only one model configured — run /model refresh or /login to add more."
        )
        return
    ui_sync.sync_chrome(app)
    app.notify(switched)
