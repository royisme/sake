"""Chat session controller: turn/stream/tool-event logic bound to ``SakeApp``.

Plain class (not a Screen) so ``App.query_one`` keeps resolving against the
composed widgets; helpers receive this controller as their ``app`` argument
and reach App surface via ``__getattr__``/property delegations below.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from textual.containers import VerticalScroll
from textual.widgets.markdown import MarkdownStream

from sake.agent.harness import TurnManager
from sake.agent.harness.queues import BusyMode
from sake.agent.runtime.events import PromptSuggestion, RuntimeEvent
from sake.agent.runtime.tool_events import ToolEvent
from sake.app.commands import SlashCommandRouter
from sake.app.motion.reveal import RevealBuffer
from sake.app.tui import (
    chrome,
    command_flow,
    gestures,
    streaming,
    suggestion,
    tool_events,
    turns,
    ui_sync,
)
from sake.app.tui.host_adoption import ensure_host
from sake.app.tui.live_sessions import (
    attach_runtime_listeners,
    detach_runtime_listeners,
    replay_session,
)
from sake.app.tui.mode import ChatMode
from sake.app.tui.screens.modals.trust import resolve_trust
from sake.app.tui.tool_views import ToolCallView
from sake.app.tui.views import DockView, TranscriptView
from sake.app.tui.widgets import ActionSpinner, AssistantMessageView
from sake.config import load_prefs
from sake.provider.types import ImageAttachment, StreamEvent

if TYPE_CHECKING:
    import asyncio

    from sake.app.tui.app import SakeApp


class SessionController:
    _CTRL_C_INTERRUPT_WINDOW = chrome.CTRL_C_INTERRUPT_WINDOW

    def __init__(self, app: SakeApp, add_dirs: Sequence[Path] = ()) -> None:
        self.app = app
        self._add_dirs = tuple(add_dirs)
        self._transcript = TranscriptView(self)
        self._runtime_bus_unsubs: list[Callable[[], None]] = []
        self._runtime_bus: Any = None
        self._prompt_suggestion_defer_depth: int = 0
        self._deferred_prompt_suggestion: PromptSuggestion | None = None
        self._shell_task: asyncio.Task[None] | None = None
        # ``_last_ctrl_c`` lives on ``SakeApp`` (tests assign it there).

    @property
    def _active_assistant(self) -> AssistantMessageView | None:
        return self._transcript.active_assistant

    @_active_assistant.setter
    def _active_assistant(self, value: AssistantMessageView | None) -> None:
        self._transcript.active_assistant = value

    @property
    def _segment(self) -> Any:
        return self._transcript.segment

    @_segment.setter
    def _segment(self, value: Any) -> None:
        self._transcript.segment = value

    @property
    def _active_stream(self) -> MarkdownStream | None:
        return self._transcript.active_stream

    @_active_stream.setter
    def _active_stream(self, value: MarkdownStream | None) -> None:
        self._transcript.active_stream = value

    @property
    def _reveal_buffer(self) -> RevealBuffer | None:
        return self._transcript.reveal_buffer

    @_reveal_buffer.setter
    def _reveal_buffer(self, value: RevealBuffer | None) -> None:
        self._transcript.reveal_buffer = value

    @property
    def _reveal_task(self) -> asyncio.Task[None] | None:
        return self._transcript.reveal_task

    @_reveal_task.setter
    def _reveal_task(self, value: asyncio.Task[None] | None) -> None:
        self._transcript.reveal_task = value

    @property
    def _active_spinner(self) -> ActionSpinner | None:
        return self._transcript.active_spinner

    @_active_spinner.setter
    def _active_spinner(self, value: ActionSpinner | None) -> None:
        self._transcript.active_spinner = value

    @property
    def _streamed_any(self) -> bool:
        return self._transcript.streamed_any

    @_streamed_any.setter
    def _streamed_any(self, value: bool) -> None:
        self._transcript.streamed_any = value

    @property
    def _turn_had_assistant(self) -> bool:
        return self._transcript.turn_had_assistant

    @_turn_had_assistant.setter
    def _turn_had_assistant(self, value: bool) -> None:
        self._transcript.turn_had_assistant = value

    @property
    def _tool_views(self) -> dict[str, ToolCallView]:
        return self._transcript.tool_views

    @property
    def _last_ctrl_c(self) -> Any:
        return self.app._last_ctrl_c

    @_last_ctrl_c.setter
    def _last_ctrl_c(self, value: Any) -> None:
        self.app._last_ctrl_c = value

    def __getattr__(self, name: str) -> Any:
        # Resolve via instance dict/class MRO only, never ``getattr`` — else
        # App.__getattr__ <-> here recurses on Textual's hasattr probes.
        if name.startswith("__"):
            raise AttributeError(name)
        app = self.__dict__.get("app")
        if app is None:
            raise AttributeError(name)
        if name in vars(app):
            return vars(app)[name]
        for cls in type(app).__mro__:
            if name in vars(cls):
                return vars(cls)[name].__get__(app, type(app))
        raise AttributeError(name)

    @property
    def runtime(self) -> Any:
        return self.app.runtime

    @runtime.setter
    def runtime(self, value: Any) -> None:
        self.app.runtime = value

    @property
    def router(self) -> SlashCommandRouter | None:
        return self.app.router

    @router.setter
    def router(self, value: SlashCommandRouter | None) -> None:
        self.app.router = value

    @property
    def mode(self) -> ChatMode | None:
        return self.app.mode

    @mode.setter
    def mode(self, value: ChatMode | None) -> None:
        self.app.mode = value

    @property
    def turns(self) -> TurnManager[None] | None:
        return self.app.turns

    @turns.setter
    def turns(self, value: TurnManager[None] | None) -> None:
        self.app.turns = value

    @property
    def theme(self) -> str:
        return self.app.theme

    @theme.setter
    def theme(self, value: str) -> None:
        self.app.theme = value

    async def mount(self) -> None:
        """Build runtime state after Textual is ready for modal prompts."""
        app = self.app
        saved_theme = load_prefs().theme
        if saved_theme and saved_theme in app.available_themes:
            app.theme = saved_theme

        first_visit = False
        if app.host is not None and app.runtime is None:
            app.runtime = app.host.open_session(app.session_id)
        elif app.runtime is None:
            if app.trusted is None:
                app.trusted, first_visit = await resolve_trust(
                    app.workspace, self._ask_trust
                )
            # Local import: sake.app.build lazily imports this package (cycle).
            from sake.app.build import build_app_runtime

            app.runtime = build_app_runtime(
                app.workspace,
                store=app.store,
                session_id=app.session_id,
                continue_latest=app.continue_latest,
                ask_user=app.ask_user,
                provider=app.provider,
                trusted=app.trusted,
                interactive=True,
                add_dirs=self._add_dirs,
            )

        assert app.runtime is not None
        attach_runtime_listeners(self, app.runtime)
        if chrome.has_conversation_history(app.runtime):
            self._clear_welcome()
            await replay_session(self)
        elif first_visit and app.trusted:
            self._play_welcome("open")
        else:
            self._play_welcome("pour")

        host = ensure_host(app)
        app.active_session_id = host.adopt(app.runtime)
        from sake.app.tui.turn_settlement import seed_success_dedup

        seed_success_dedup(self, app.active_session_id, app.runtime)
        self.turns = host._manager_for(app.active_session_id)
        self.router = SlashCommandRouter(
            app.runtime,
            app.ask_user,
            host=host,
            active_session_id=app.active_session_id,
            frontend="tui",
            picker=app.pick,
        )
        self.mode = ChatMode(app)
        ui_sync.sync_chrome(self)
        self._refresh_goal_bar()
        self._refresh_task_tree()
        self.query_one("#transcript", VerticalScroll).anchor()
        self._dock().focus_input()
        if app.host_tui_owned:
            await host.start()

    async def _ask_trust(self, workspace: Path) -> bool:
        widget = self.app._make_trust_widget(workspace)
        await self._transcript.append(widget)
        answer = await widget.ask()
        self._dock().focus_input()
        return answer == "Yes"

    def _play_welcome(self, mode: str = "pour") -> None:
        chrome.play_welcome(self, mode="open" if mode == "open" else "pour")

    def _show_welcome_banner(self, mode: str | None = None) -> None:
        resolved = "open" if mode == "open" else ("pour" if mode == "pour" else None)
        chrome.show_welcome_banner(self, mode=resolved)

    def _clear_welcome(self) -> None:
        chrome.clear_welcome(self)

    def _refresh_goal_bar(self) -> None:
        chrome.refresh_goal_bar(self)

    def _refresh_task_tree(self) -> None:
        chrome.refresh_task_tree(self)

    def _goodbye_message(self) -> str:
        return chrome.goodbye_message(self)

    async def _goodbye_exit(self) -> None:
        await chrome.goodbye_exit(self)

    def _start_turn(
        self,
        text: str,
        images: tuple[ImageAttachment, ...] = (),
        busy_mode: BusyMode | None = None,
    ) -> None:
        turns.start_turn(self, text, images=images, busy_mode=busy_mode)

    @property
    def _run_turn(self) -> Any:
        return self.app._run_turn

    async def submit_text(
        self,
        text: str,
        images: tuple[ImageAttachment, ...] = (),
        busy_mode: BusyMode | None = None,
    ) -> None:
        await turns.submit_text(self, text, images=images, busy_mode=busy_mode)

    async def _submit_user_turn(
        self,
        text: str,
        images: tuple[ImageAttachment, ...] = (),
        busy_mode: BusyMode | None = None,
    ) -> None:
        await turns.submit_user_turn(self, text, images=images, busy_mode=busy_mode)

    async def _run_agent_turn(
        self,
        text: str,
        images: tuple[ImageAttachment, ...] = (),
        target_sid: str | None = None,
        target_runtime: Any = None,
    ) -> Any:
        return await turns.run_agent_turn(
            self,
            text,
            images=images,
            target_sid=target_sid,
            target_runtime=target_runtime,
        )

    async def _run_command(self, text: str) -> None:
        await command_flow.run_command(self, text)

    async def _clear_transcript(self) -> None:
        await command_flow.clear_transcript(self)

    async def _sessions_picker(self) -> None:
        await command_flow.sessions_picker(self)

    async def _editor_command(self) -> None:
        await command_flow.editor_command(self)

    async def _apply_theme(self, args: list[str]) -> None:
        await command_flow.apply_theme(self, args)

    async def _login_wizard(self) -> None:
        await command_flow.login_wizard(self)

    async def _append_message(self, role: str, content: str) -> None:
        await streaming.append_message(self, role, content)

    async def action_ctrl_c(self) -> None:
        await gestures.action_ctrl_c(self)

    async def action_retry_failed(self) -> None:
        await turns.action_retry_failed(self)

    async def action_fix_failed(self) -> None:
        await turns.action_fix_failed(self)

    async def action_continue_interrupted(self) -> None:
        await turns.action_continue_interrupted(self)

    async def action_background_step(self) -> None:
        await turns.action_background_step(self)

    async def action_show_shortcuts(self) -> None:
        ui_sync.show_shortcuts_help(self)

    async def action_ctrl_d(self) -> None:
        await gestures.action_ctrl_d(self)

    async def action_escape(self) -> None:
        await gestures.action_escape(self)

    async def action_copy_selection(self) -> None:
        await turns.action_copy_selection(self)

    async def _abort_turn(self) -> None:
        await turns.abort_turn(self)

    async def _on_stream_event(self, event: StreamEvent) -> None:
        await streaming.on_stream_event(self, event)

    async def _on_runtime_event(self, event: RuntimeEvent) -> None:
        await streaming.on_runtime_event(self, event)

    async def _on_prompt_suggestion(self, event: PromptSuggestion) -> None:
        await suggestion.on_prompt_suggestion(self, event)

    async def _detach_runtime(self) -> None:
        # Unbind first: a text event landing while ``_stop_stream`` awaits
        # would otherwise open a fresh segment that outlives the detach.
        if self.runtime is not None:
            detach_runtime_listeners(self, self.runtime)
        await self._stop_stream()

    async def _stop_stream(self) -> None:
        await streaming.stop_stream(self)

    async def _mount_spinner(self) -> None:
        await streaming.mount_spinner(self)

    def _stop_spinner(self) -> None:
        streaming.stop_spinner(self)

    async def _open_assistant_segment(self) -> None:
        await streaming.open_assistant_segment(self)

    async def _show_assistant_text(self, text: str) -> None:
        await streaming.show_assistant_text(self, text)

    @staticmethod
    def _stream_done_has_tool_calls(event: StreamEvent) -> bool:
        return tool_events.stream_done_has_tool_calls(event)

    def _update_spinner_for_tool_start(self, event: ToolEvent) -> None:
        tool_events.update_spinner_for_tool_start(self, event)

    def _reset_spinner_after_tools(self) -> None:
        tool_events.reset_spinner_after_tools(self)

    async def _on_tool_event(self, event: ToolEvent) -> None:
        await tool_events.on_tool_event(self, event)

    def enter_block_selection(self) -> bool:
        return ui_sync.enter_block_selection(self)

    @property
    def _transcript_mode(self) -> bool:
        return isinstance(self.app.focused, ui_sync.BLOCK_TYPES)

    def action_toggle_mode(self) -> None:
        if self._transcript_mode:
            self._enter_composer_mode()
        else:
            self._enter_transcript_mode()

    def _enter_transcript_mode(self) -> None:
        ui_sync.enter_block_selection(self)

    def _enter_composer_mode(self) -> None:
        self._dock().focus_input()

    def _move_tool_focus(self, direction: str) -> None:
        ui_sync.move_block_focus(self, direction)

    def _dock(self) -> DockView:
        return self.query_one("#dock", DockView)

    def _slash_complete(self) -> Any:
        return self._dock().slash_complete

    def _hide_slash_complete(self) -> None:
        self._dock().hide_slash_complete()

    def _status(self) -> Any:
        return self.query_one("#status-line")
