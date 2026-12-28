"""Session and editor helpers extracted from ``InlineApp``."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prompt_toolkit import PromptSession
from prompt_toolkit.application import Application, run_in_terminal
from prompt_toolkit.filters import completion_is_selected
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.output import ColorDepth, Output, create_output
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.utils import (
    get_bell_environment_variable,
    get_term_environment_variable,
)

from sake import config
from sake.app.commands.effects import (
    ClearSessionEffect,
    ExpandToolEffect,
    ForkSessionEffect,
    FrontendEffect,
    NewSessionEffect,
    OpenEditorEffect,
    OpenLoginWizardEffect,
    ResumeRunEffect,
    ResumeSessionEffect,
    SwitchProfileEffect,
    SyncTranscriptEffect,
)
from sake.app.commands.effort_cmd import step_effort
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.host import AgentHost, HostConfig, scheduler
from sake.profile import ProfileRegistry

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.agent.runtime.events import RuntimeEvent
    from sake.app.inline.renderer import InlineRenderer
    from sake.profile import AgentProfile


_log = logging.getLogger(__name__)


class PrimaryBufferVt100Output(Vt100_Output):
    """VT100 output that keeps native terminal autowrap and primary buffer."""

    def disable_autowrap(self) -> None:
        return None

    def enter_alternate_screen(self) -> None:
        return None


def create_inline_output(stdout: Any = None) -> Output:
    """Return an output backend that never emits ``\\x1b[?7l`` or alt-screen."""
    stream = sys.stdout if stdout is None else stdout
    if (
        sys.platform != "win32"
        and stream is not None
        and getattr(stream, "isatty", lambda: False)()
    ):
        return PrimaryBufferVt100Output.from_pty(
            stream,
            term=get_term_environment_variable(),
            default_color_depth=ColorDepth.from_env(),
            enable_bell=get_bell_environment_variable(),
        )
    return create_output(stdout=stdout)


async def prompt_text(
    label: str,
    *,
    is_password: bool = False,
    input: Any = None,
    output: Any = None,
) -> str:
    """Read one line asynchronously via ``PromptSession`` without blocking stdin."""
    session: PromptSession[str] = PromptSession(
        input=input,
        output=output if output is not None else create_inline_output(),
    )
    return (await session.prompt_async(label, is_password=is_password)).strip()


def clear_screen(*, scrollback: bool = True) -> None:
    """Clear the visible viewport, and optionally scrollback history."""
    sys.stdout.write("\x1b[2J\x1b[3J\x1b[H" if scrollback else "\x1b[2J\x1b[H")
    sys.stdout.flush()


def emit_in_prompt(event: Any, fn: Callable[[], None]) -> None:
    """Run terminal output through ``run_in_terminal`` when inside a live prompt."""
    if isinstance(getattr(event, "app", None), Application):
        run_in_terminal(fn)
    else:
        fn()


def build_key_bindings(
    app: Any,
    *,
    exit_cls: Callable[..., Exception],
    cycle_fn: Callable[[Any], str | None],
) -> KeyBindings:
    """Build key bindings for the inline prompt session."""
    bindings = KeyBindings()

    @bindings.add("enter", filter=completion_is_selected)
    def _apply_completion(event: Any) -> None:
        buf = event.current_buffer
        state = buf.complete_state
        if state is not None and state.current_completion is not None:
            buf.apply_completion(state.current_completion)

    @bindings.add("enter", filter=~completion_is_selected)
    def _submit(event: Any) -> None:
        event.current_buffer.validate_and_handle()

    @bindings.add("c-j")
    @bindings.add("escape", "enter")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    bindings.add("c-c")(app._ctrl_c)

    @bindings.add("c-p")
    def _cycle(event: Any) -> None:
        message = cycle_fn(app._require_runtime())
        text = message or "Need two configured models to cycle (/model)."
        emit_in_prompt(event, lambda: app._say(text))
        event.app.invalidate()

    def _step_effort(event: Any, delta: int) -> None:
        message = step_effort(app._require_runtime(), delta)
        emit_in_prompt(event, lambda: app._say(message))
        event.app.invalidate()

    @bindings.add("s-up")
    @bindings.add("c-x", "=")
    def _raise_effort(event: Any) -> None:
        _step_effort(event, 1)

    @bindings.add("s-down")
    @bindings.add("c-x", "-")
    def _lower_effort(event: Any) -> None:
        _step_effort(event, -1)

    @bindings.add("c-o")
    def _expand(event: Any) -> None:
        emit_in_prompt(event, lambda: app._renderer().print_tool_detail())
        event.app.invalidate()

    @bindings.add("c-d")
    def _quit(event: Any) -> None:
        if not event.current_buffer.text:
            event.app.exit(exception=exit_cls(confirm=True))

    @bindings.add("c-l")
    def _clear(event: Any) -> None:
        app._clear_screen(scrollback=False)
        event.app.renderer.clear()
        event.app.invalidate()

    return bindings


def open_new_session(app: Any, message: str | None = None) -> None:
    """Open a fresh host-tracked session without mutating the prior session record."""
    runtime = app._ensure_host().open_session(None)
    app._switch_to_runtime(runtime, replay=False)
    app._say(message or f"New session: {app.session_id}")


async def resume_session(
    app: Any,
    args: list[str],
    *,
    new_sentinel: str = "__inline_new_session__",
) -> None:
    """Switch the active inline view to a chosen or persisted session id."""
    if not args:
        await pick_session(app, new_sentinel=new_sentinel)
        return
    target_id = args[0]
    host = app._ensure_host()
    if host.get_session(target_id) is None:
        try:
            app._require_runtime().store.load(target_id)
        except (FileNotFoundError, ValueError):
            app._say(f"Session not found: {target_id}")
            return
    app._switch_session(target_id, replay=True)
    app._say(f"Resumed session: {target_id}")


def fork_session(app: Any) -> None:
    """Fork the active tape into a new host-tracked session, keeping the old one."""
    runtime = app._require_runtime()
    forked = runtime.session.tape.fork().entries
    if not forked:
        app._say("Nothing to fork — the session is empty.")
        return
    old_title = runtime.record.meta.title or "session"
    record = runtime.store.create(
        cwd=runtime.workspace,
        profile=runtime.profile,
        model=runtime.model,
        title=f"Fork of {old_title}",
        entries=forked,
    )
    app._switch_session(record.meta.id, replay=False)
    app._say(f"Forked into new session: {record.meta.id}")


async def pick_session(app: Any, *, new_sentinel: str) -> None:
    """Open the searchable inline session picker and switch to the chosen session."""
    sessions = app._require_runtime().store.list()
    if not sessions:
        app._say("No saved sessions.")
        return
    options = [
        PickerOption(label=f"{m.title}  {m.updated:%Y-%m-%d %H:%M}", value=m.id)
        for m in sessions
    ]
    options.append(PickerOption(label="+ New session", value=new_sentinel))
    chosen = await app._invoke_ask(
        PickerRequest(prompt="Select a session", options=options, searchable=True)
    )
    if chosen == new_sentinel:
        app._switch_to_runtime(app._ensure_host().open_session(None), replay=True)
        return
    if chosen is not None:
        app._switch_session(chosen)


async def switch_profile(
    app: Any,
    args: list[str],
    *,
    pick_one_async: Any = None,
) -> None:
    """Rebuild the runtime under a chosen agent persona and register it with host."""
    _ = pick_one_async
    registry = ProfileRegistry.discover(app.workspace)
    if args:
        name: str | None = args[0]
    else:
        names = registry.names()
        if not names:
            app._say("No agent personas available.")
            return
        name = await app._invoke_ask(
            PickerRequest(
                prompt="Switch agent persona (starts a new session)",
                options=[PickerOption(label=n, value=n) for n in names],
                searchable=True,
            )
        )
    if name is None:
        return
    try:
        profile = registry.get(name)
    except KeyError:
        app._say(f"Unknown agent persona: {name}")
        return
    app._detach(app._require_runtime())
    app.runtime = app._build(app.trusted, profile=profile, fresh=True)
    app.session_id = app._ensure_host().adopt(app.runtime)
    app.router = app._router()
    app._renderer().clear_records()
    app._say(
        f"Switched agent persona to {name} "
        "(new session started; previous session saved in /sessions)."
    )


async def resume_run_inline(app: Any) -> None:
    """Resume the active paused/failed host run through InlineApp."""
    host = app._ensure_host()
    sid = app.session_id
    if sid is None or host.snapshot(sid).status.value not in ("paused", "failed"):
        app._say("Nothing to resume.")
        return
    resume_prompt = (
        "Continue from the persisted task ledger and latest evidence. "
        "Do not repeat completed work. Verify before declaring completion."
    )
    await app._submit_turn(resume_prompt)


async def apply_inline_effect(
    app: Any,
    effect: FrontendEffect,
    *,
    new_sentinel: str,
) -> None:
    """Execute one declarative ``FrontendEffect`` inside ``InlineApp``."""
    if isinstance(effect, OpenLoginWizardEffect):
        await app._login()
    elif isinstance(effect, ResumeSessionEffect):
        args = [effect.session_id] if effect.session_id else []
        await resume_session(app, args, new_sentinel=new_sentinel)
    elif isinstance(effect, SwitchProfileEffect):
        args = [effect.name] if effect.name else []
        await switch_profile(app, args)
    elif isinstance(effect, ClearSessionEffect):
        app._clear_screen(scrollback=True)
        open_new_session(app, "Cleared transcript and started a new session.")
    elif isinstance(effect, NewSessionEffect):
        open_new_session(app, "Started a new session.")
    elif isinstance(effect, ForkSessionEffect):
        fork_session(app)
    elif isinstance(effect, ExpandToolEffect):
        app._renderer().print_tool_detail(effect.index)
    elif isinstance(effect, OpenEditorEffect):
        await app._editor()
    elif isinstance(effect, ResumeRunEffect):
        await resume_run_inline(app)
    elif isinstance(effect, SyncTranscriptEffect):
        app._renderer().clear_records()
        app._renderer().replay_entries(app._require_runtime().record.tape.lineage())


async def contain_errors(submission: Awaitable[bool], renderer: Any) -> bool:
    """Run one submission; report an unexpected error instead of ending the app."""
    try:
        return await submission
    except Exception as exc:
        _log.exception("submission crashed")
        renderer.print_error(f"{type(exc).__name__}: {exc}")
        return False


def report_turn_result(renderer: Any, turn_result: Any) -> None:
    """Surface non-streamed text, errors, or step-limit stops from a turn result."""
    loop_result = getattr(turn_result, "loop_result", None)
    if loop_result is None:
        return
    text = (getattr(loop_result, "assistant_text", None) or "").strip()
    if text and not getattr(renderer, "turn_emitted_text", False):
        renderer.print_assistant(text)
    error = getattr(loop_result, "error", None)
    if error:
        if error != getattr(renderer, "last_error", None):
            renderer.print_error(str(error))
        return
    status = str(getattr(loop_result, "status", ""))
    if status == "max_steps":
        reason = getattr(loop_result, "stop_reason", None) or "max steps reached"
        renderer.print_system(f"Stopped: {reason}.")


def render_runtime_event(renderer: InlineRenderer, event: RuntimeEvent) -> None:
    """Render provider notices between assistant attempts."""
    if event.type == "loop.provider_retry":
        renderer.finish_turn()
        renderer.begin_turn()
        renderer.print_system("Provider request failed. Retrying…")
    elif event.type == "provider.served_model" and (
        line := _served_model_line(event.data)
    ):
        renderer.print_system(line)


def _served_model_line(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    requested, served = data.get("requested_model"), data.get("served_model")
    if not all(isinstance(v, str) and v for v in (requested, served)):
        return None
    line = f"model: requested={requested} served={served}"
    previous = data.get("previous_served_model")
    if isinstance(previous, str) and previous:
        line += f" previous={previous}"
    return line


def session_factory(workspace: Path, **kwargs: Any) -> AgentSession:
    from sake.app.build import build_app_runtime

    kwargs.setdefault("interactive", True)
    return build_app_runtime(workspace, **kwargs)


def build_runtime(
    workspace: Path,
    *,
    store: Any,
    session_id: str | None,
    continue_latest: bool,
    stream_sink: Any,
    tool_sink: Any,
    ask_user: Any,
    provider: Any,
    trusted: bool | None,
    profile: AgentProfile | None = None,
    fresh: bool = False,
    add_dirs: Sequence[Path] = (),
) -> AgentSession:
    from sake.app.build import build_app_runtime

    return build_app_runtime(
        workspace,
        store=store,
        session_id=None if fresh else session_id,
        continue_latest=continue_latest and not fresh,
        stream_sinks=[stream_sink],
        tool_event_sinks=[tool_sink],
        ask_user=ask_user,
        provider=provider,
        trusted=trusted,
        profile=profile,
        interactive=True,
        add_dirs=add_dirs,
    )


def build_host(
    workspace: Path,
    *,
    runtime: AgentSession,
    provider: Any,
    ask_user: Any,
) -> AgentHost:
    host = AgentHost(
        workspace=workspace,
        store=runtime.store,
        provider=provider or runtime.provider,
        ask_user=ask_user,
        session_factory=session_factory,
        config=HostConfig(),
    )
    jobs = [
        scheduler.job_from_config(j)
        for j in config.effective_prefs(workspace).scheduler_jobs
    ]
    svc = scheduler.build_scheduler_service(
        jobs,
        should_fire=scheduler.make_heartbeat_gate(host.get_session),
    )
    host.services.extend(filter(None, [svc]))
    return host


async def edit_draft(session: Any, initial_text: str = "") -> tuple[str, str]:
    editor = os.environ.get("EDITOR") or "vi"
    buf = getattr(session, "default_buffer", None)
    seed = initial_text or (buf.text if buf is not None else "")
    with tempfile.NamedTemporaryFile(
        "w", suffix=".md", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(seed)
        path = fh.name
    try:
        await asyncio.to_thread(subprocess.call, [editor, path])
        edited = Path(path).read_text(encoding="utf-8").rstrip("\r\n")
        if buf is not None:
            buf.text = edited
    finally:
        Path(path).unlink(missing_ok=True)
    return editor, edited
