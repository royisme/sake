"""Primary-buffer interactive loop — the default ``sake`` front-end."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import sys
import time
from collections.abc import Iterator, Sequence
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings

from sake import auth, config
from sake.agent.harness import AdmissionDecision, Choice, Question
from sake.agent.runtime.events import RuntimeEvent
from sake.app.commands import SlashCommandRouter
from sake.app.commands.models_cmd import cycle_next_model
from sake.app.commands.picker import PickerRequest
from sake.app.inline import actions, picker
from sake.app.welcome import app_version, exit_banner
from sake.host import AgentHost, HostRunStatus, HostTurnResult
from sake.session import FileTapeStore

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.agent.runtime.stream import StreamEvent
    from sake.agent.runtime.tool_events import ToolEvent
    from sake.profile import AgentProfile

INLINE_PLACEHOLDER = ""
CTRL_C_WINDOW_S = 2.0
NEW_SESSION = "__new_session__"
YES_NO = [Choice(label="Yes", value="yes"), Choice(label="No", value="no")]


class _ExitPrompt(Exception):
    """Raised through ``prompt_async`` when a key binding asks for an exit."""

    def __init__(self, *, confirm: bool = False) -> None:
        super().__init__("exit requested")
        self.confirm = confirm


def _part1(module: str, name: str) -> Any:
    return getattr(import_module(f"{__package__}.{module}"), name)


class InlineApp:
    """Interactive session loop rendered into the terminal's primary buffer."""

    def __init__(
        self,
        *,
        runtime: AgentSession | None = None,
        workspace: Path | str | None = None,
        store: FileTapeStore | None = None,
        session_id: str | None = None,
        continue_latest: bool = False,
        add_dirs: Sequence[Path] = (),
        provider: Any | None = None,
        trusted: bool | None = None,
        host: AgentHost | None = None,
        console: Any | None = None,
        renderer: Any | None = None,
        prompt_session: Any | None = None,
        ask_fn: Any | None = None,
        prompt_fn: Any | None = None,
        secret_prompt_fn: Any | None = None,
        interrupt_factory: Any | None = None,
        status_builder: Any | None = None,
        toolbar_renderer: Any | None = None,
        completer_factory: Any | None = None,
    ) -> None:
        self.workspace = Path(workspace or Path.cwd())
        self.runtime, self.store = runtime, store
        self.session_id, self.continue_latest = session_id, continue_latest
        self._add_dirs = tuple(add_dirs)
        self.provider, self.trusted, self.host = provider, trusted, host
        self.host_owned, self.console, self.renderer = host is None, console, renderer
        self._session = prompt_session
        self.ask_fn = ask_fn or picker.inline_pick_async
        self.prompt_fn = prompt_fn or actions.prompt_text
        self.secret_prompt_fn = secret_prompt_fn or (
            lambda label: actions.prompt_text(label, is_password=True)
        )
        self._interrupt_factory, self._status_builder = (
            interrupt_factory,
            status_builder,
        )
        self._toolbar_renderer, self._completer_factory = (
            toolbar_renderer,
            completer_factory,
        )
        self._ctrl_c_armed_at: float | None = None
        self._active_watcher: Any | None = None
        self._next_default = ""
        self.router: SlashCommandRouter | None = None

    async def start(self) -> None:
        """Resolve trust, build the runtime, adopt it into the host, greet."""
        if self.runtime is None:
            if self.trusted is None:
                self.trusted = config.trust_decision(self.workspace)
            if self.trusted is None:
                self.trusted = await self._ask(f"Trust the files in {self.workspace}?")
                config.record_trust(self.workspace, trusted=self.trusted)
            self.runtime = self._build(self.trusted)
        else:
            self._attach(self.runtime)
        self._subscribe_bus(self.runtime)
        host = self._ensure_host()
        self.session_id = host.adopt(self.runtime)
        self.router = self._router()
        if self.host_owned:
            await host.start()
        renderer = self._renderer()
        branch = _part1("status", "current_git_branch")(self.workspace)
        renderer.print_welcome(
            app_version(),
            workspace=str(self.workspace),
            branch=branch,
            model=self.runtime.model,
        )
        has_tape = self.runtime.record.tape.entries
        if has_tape and (self.continue_latest or self.session_id):
            renderer.print_replay(self.runtime.record.tape)

    async def run_async(self) -> None:
        """Read submissions until the user exits, then shut the host down."""
        await self.start()
        try:
            while True:
                try:
                    text = (await self._read()).strip()
                except EOFError:
                    break
                except _ExitPrompt as exit_request:
                    if not exit_request.confirm or await self._confirm_exit():
                        break
                    continue
                if text and await actions.contain_errors(
                    self.handle_submission(text), self._renderer()
                ):
                    break
        finally:
            self._renderer().print_goodbye(exit_banner(self.runtime, inline=True))
            await self.shutdown()

    def run(self) -> None:
        """Blocking entry point for the CLI."""
        asyncio.run(self.run_async())

    async def shutdown(self) -> None:
        """Stop the host this app owns; an injected host stays its caller's."""
        if self.host is not None and self.host_owned:
            await self.host.stop()

    async def ask_user(self, question: Question) -> str:
        """Host/agent approval seam backed by the inline picker."""
        chosen = await self._invoke_ask(question)
        return chosen if chosen is not None else picker.deny_or_first(question)

    async def handle_submission(self, text: str) -> bool:
        """Handle one submitted line; ``True`` means the app should exit."""
        if not text.startswith("/"):
            await self._submit_turn(text)
            return False
        result = await self._router().run(text)
        self._sync_session_id()
        if result.message:
            self._say(result.message)
        if result.effect is not None:
            await actions.apply_inline_effect(
                self, result.effect, new_sentinel=NEW_SESSION
            )
        if result.should_quit:
            return True
        if result.prompt is not None:
            await self._submit_turn(result.prompt)
        return False

    async def _login(self) -> None:
        with self._tty_for_picker():
            saved = await picker.inline_login_wizard_async(
                ask_fn=self.ask_fn,
                prompt_fn=self.prompt_fn,
                secret_prompt_fn=self.secret_prompt_fn,
                print_fn=self._say,
            )
        if saved is not None:
            self._require_runtime().switch_provider(
                auth.current_client(),
                profile=saved["profile"],
                model=saved["model"],
            )

    async def _editor(self) -> None:
        editor, edited = await actions.edit_draft(self._session, self._next_default)
        self._next_default = edited
        self._say(f"Edited draft in {editor}.")

    async def _submit_turn(self, text: str) -> None:
        host, runtime = self._ensure_host(), self._require_runtime()
        renderer = self._renderer()
        session_id = self.session_id
        assert session_id is not None
        renderer.print_user(text)
        renderer.begin_turn()
        interrupted = False
        loop = asyncio.get_running_loop()
        cancelling: set[asyncio.Task[None]] = set()

        def cancel() -> None:
            nonlocal interrupted
            interrupted = True
            task = loop.create_task(host.cancel(session_id))
            cancelling.add(task)
            task.add_done_callback(cancelling.discard)

        def arm() -> None:
            renderer.set_interrupt_hint("Esc twice to interrupt")

        async def on_turn(ctx: Any) -> HostTurnResult | None:
            if ctx.decision is not AdmissionDecision.PROCESS:
                renderer.print_system("Queued — runs after the current turn.")
                return None
            return HostTurnResult(loop_result=await runtime.submit_user(text))

        factory = self._interrupt_factory or _part1("interrupt", "TurnInterruptWatcher")
        watcher = factory(cancel, arm)
        turn_result: Any = None
        self._active_watcher = watcher
        try:
            async with watcher:
                try:
                    submission = await host.submit(session_id, text, on_turn=on_turn)
                    turn_result = await submission.wait()
                except asyncio.CancelledError:
                    cur = asyncio.current_task()
                    if cur is not None and cur.cancelling() > 0:
                        raise
                    interrupted = True
        finally:
            self._active_watcher = None
            renderer.set_interrupt_hint(None)
            status = str(
                getattr(getattr(turn_result, "loop_result", None), "status", "")
            )
            renderer.finish_turn(interrupted=interrupted or status == "cancelled")
            if cancelling:
                await asyncio.gather(*tuple(cancelling), return_exceptions=True)
        actions.report_turn_result(renderer, turn_result)

    def _sync_session_id(self) -> None:
        if self.runtime is None:
            return
        current_id = self.runtime.record.meta.id
        if current_id != self.session_id:
            self.session_id = self._ensure_host().adopt(self.runtime)
            self.router = self._router()
            self._renderer().clear_records()

    def _switch_session(self, session_id: str, *, replay: bool = True) -> None:
        if session_id == self.session_id:
            return
        self._switch_to_runtime(
            self._ensure_host().open_session(session_id), replay=replay
        )

    def _switch_to_runtime(self, runtime: AgentSession, *, replay: bool) -> None:
        self._detach(self._require_runtime())
        self.runtime = runtime
        self._attach(self.runtime)
        self.session_id = runtime.record.meta.id
        self.router = self._router()
        self._renderer().clear_records()
        if replay:
            self._renderer().print_replay(self.runtime.record.tape)

    @contextlib.contextmanager
    def _tty_for_picker(self) -> Iterator[None]:
        watcher, renderer = self._active_watcher, self._renderer()
        if watcher is not None and hasattr(watcher, "suspend"):
            watcher.suspend()
        if hasattr(renderer, "suspend_live"):
            renderer.suspend_live()
        try:
            yield
        finally:
            if hasattr(renderer, "resume_live"):
                renderer.resume_live()
            if watcher is not None and hasattr(watcher, "resume"):
                watcher.resume()

    async def _invoke_ask(self, question: Question | PickerRequest) -> str | None:
        with self._tty_for_picker():
            return await picker.maybe_await(self.ask_fn(question))

    async def _ask(self, prompt: str) -> bool:
        return await self._invoke_ask(Question(prompt=prompt, options=YES_NO)) == "yes"

    async def _confirm_exit(self) -> bool:
        busy = (HostRunStatus.RUNNING, HostRunStatus.WAITING)
        metas = self.host.list_sessions() if self.host is not None else []
        running = any(self.host.snapshot(m.id).status in busy for m in metas)  # type: ignore[union-attr]
        return not running or await self._ask("A turn is still running. Exit anyway?")

    async def _read(self) -> str:
        self._session = self._session or self._prompt_app()
        default, self._next_default = self._next_default, ""
        if default:
            return await self._session.prompt_async(default=default)
        return await self._session.prompt_async()

    def _prompt_app(self) -> Any:
        return PromptSession(
            message="› ",  # noqa: RUF001 - accent caret
            placeholder=(
                ANSI(f"\x1b[2m{INLINE_PLACEHOLDER}\x1b[0m")
                if INLINE_PLACEHOLDER
                else None
            ),
            completer=self._completer(),
            complete_while_typing=True,
            multiline=False,
            bottom_toolbar=self._toolbar,
            key_bindings=self._key_bindings(),
            history=InMemoryHistory(),
            erase_when_done=True,
            output=actions.create_inline_output(),
        )

    def _completer(self) -> Any:
        return (self._completer_factory or _part1("completer", "SlashCompleter"))(
            self._commands, skills_provider=self._skills
        )

    def _skills(self) -> list[Any]:
        return list(getattr(self.runtime, "skills", None) or [])

    def _commands(self) -> dict[str, str]:
        raw = self.runtime.commands if self.runtime is not None else {}
        extra = {
            k: v if isinstance(v, str) else getattr(v, "description", "")
            for k, v in raw.items()
        }
        try:
            return _part1("completer", "default_command_descriptions")(extra)
        except ModuleNotFoundError:
            return extra

    def _toolbar(self) -> Any:
        if self.runtime is None:
            return ""
        build = self._status_builder or _part1("status", "build_inline_status")
        render = self._toolbar_renderer or _part1("status", "render_toolbar_ansi")
        snap = build(self.runtime, host=self.host, active_session_id=self.session_id)
        rendered = render(snap, shutil.get_terminal_size((80, 24)).columns)
        return ANSI(rendered) if isinstance(rendered, str) else rendered

    def _key_bindings(self) -> KeyBindings:
        return actions.build_key_bindings(
            self, exit_cls=_ExitPrompt, cycle_fn=cycle_next_model
        )

    def _ctrl_c(self, event: Any) -> None:
        if event.current_buffer.text:
            event.current_buffer.reset()
            self._ctrl_c_armed_at = None
            return
        now, armed = time.monotonic(), self._ctrl_c_armed_at
        if armed is not None and now - armed <= CTRL_C_WINDOW_S:
            self._ctrl_c_armed_at = None
            event.app.exit(exception=_ExitPrompt())
            return
        self._ctrl_c_armed_at = now
        actions.emit_in_prompt(event, lambda: self._say("Press Ctrl+C again to exit"))

    def _clear_screen(self, *, scrollback: bool = True) -> None:
        sys.stdout.write("\x1b[2J\x1b[3J\x1b[H" if scrollback else "\x1b[2J\x1b[H")
        sys.stdout.flush()

    def _subscribe_bus(self, runtime: AgentSession) -> None:
        bus = getattr(runtime.session, "bus", None)
        if bus is None or getattr(self, "_runtime_bus_unsub", None) is not None:
            return
        self._runtime_bus_unsub = bus.subscribe(
            self._on_runtime_event, event_type=RuntimeEvent
        )

    def _attach(self, runtime: AgentSession) -> None:
        runtime.session.stream_sinks.append(self._on_stream_event)
        runtime.session.tool_event_sinks.append(self._on_tool_event)
        self._subscribe_bus(runtime)

    def _detach(self, runtime: AgentSession) -> None:
        if self._on_stream_event in runtime.session.stream_sinks:
            runtime.session.stream_sinks.remove(self._on_stream_event)
        if self._on_tool_event in runtime.session.tool_event_sinks:
            runtime.session.tool_event_sinks.remove(self._on_tool_event)
        unsub = getattr(self, "_runtime_bus_unsub", None)
        if unsub is not None:
            unsub()
            self._runtime_bus_unsub = None

    async def _on_runtime_event(self, event: RuntimeEvent) -> None:
        actions.render_runtime_event(self._renderer(), event)

    async def _on_stream_event(self, event: StreamEvent) -> None:
        self._renderer().on_stream_event(event)

    async def _on_tool_event(self, event: ToolEvent) -> None:
        self._renderer().on_tool_event(event)

    def _router(self) -> SlashCommandRouter:
        self.router = SlashCommandRouter(
            self._require_runtime(),
            self.ask_user,
            host=self.host,
            active_session_id=self.session_id,
            frontend="inline",
            picker=self._invoke_ask,
        )
        return self.router

    def _renderer(self) -> Any:
        if self.renderer is None:
            self.renderer = _part1("renderer", "InlineRenderer")(self.console)
        return self.renderer

    def _say(self, text: str) -> None:
        self._renderer().print_system(text)

    def _require_runtime(self) -> AgentSession:
        assert self.runtime is not None, "runtime not built"
        return self.runtime

    def _build(
        self,
        trusted: bool | None,
        profile: AgentProfile | None = None,
        *,
        fresh: bool = False,
    ) -> AgentSession:
        return actions.build_runtime(
            self.workspace,
            store=self.store,
            session_id=self.session_id,
            continue_latest=self.continue_latest,
            stream_sink=self._on_stream_event,
            tool_sink=self._on_tool_event,
            ask_user=self.ask_user,
            provider=self.provider,
            trusted=trusted,
            profile=profile,
            fresh=fresh,
            add_dirs=() if fresh else self._add_dirs,
        )

    def _ensure_host(self) -> AgentHost:
        if self.host is None:
            self.host = actions.build_host(
                self.workspace,
                runtime=self._require_runtime(),
                provider=self.provider,
                ask_user=self.ask_user,
            )
        return self.host


def run_inline_app(
    *,
    workspace: Path | str,
    session_id: str | None = None,
    continue_latest: bool = False,
    add_dirs: Sequence[Path] = (),
) -> None:
    """Launch the primary-buffer inline UI (the default ``sake`` entry point)."""
    asyncio.run(
        InlineApp(
            workspace=workspace,
            session_id=session_id,
            continue_latest=continue_latest,
            add_dirs=add_dirs,
        ).run_async()
    )
