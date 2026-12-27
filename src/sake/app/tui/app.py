"""Thin Textual app shell for lifecycle, bindings, worker, and ask seam."""

import contextlib
from collections.abc import Sequence
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Any, ClassVar

from textual import events, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.driver import Driver
from textual.widgets import OptionList

from sake.agent.harness import Question, TurnManager
from sake.agent.harness.queues import BusyMode
from sake.app.commands import SlashCommandRouter
from sake.app.commands.picker import PickerRequest
from sake.app.tui import chrome, command_flow, ui_sync, voice_binding
from sake.app.tui.approval_panel import ApprovalPanel, is_approval_question
from sake.app.tui.ask_queue import AskQueue, PickerInput, deny_default
from sake.app.tui.blocks import WelcomeBox
from sake.app.tui.crash_guard import CrashGuard
from sake.app.tui.dock_picker import DockPicker
from sake.app.tui.driver import resolve_tui_driver
from sake.app.tui.focus_router import handle_key as _route_key
from sake.app.tui.focus_router import has_blocking_overlay as _has_blocking_overlay
from sake.app.tui.focus_router import on_screen_focused as _route_focused
from sake.app.tui.focus_router import switch_pane_focus as _switch_pane_focus
from sake.app.tui.focus_router import toggle_sidebar as _toggle_sidebar
from sake.app.tui.osc_status import (
    OscStatusReporter,
    OscTitleReporter,
    build_terminal_title,
    clear_terminal_title,
    emit_terminal_title,
)
from sake.app.tui.routes import Route, SessionRoute, navigate
from sake.app.tui.session_bar import SessionBar
from sake.app.tui.session_controller import SessionController
from sake.app.tui.swarm_view import SwarmViewAdapter
from sake.app.tui.theme import DEFAULT_THEME, build_textual_themes
from sake.app.tui.views import DockView, SidebarView
from sake.app.tui.widgets import Composer, InlineRadioSelect
from sake.host.context import current_session_id
from sake.host.lifecycle import HostLifecycle
from sake.profile import AgentProfile
from sake.provider.types import ImageAttachment
from sake.session import FileTapeStore
from sake.voice_config import DEFAULT_VOICE_KEY


class SakeApp(CrashGuard):
    """Interactive terminal app for sake — a thin shell over SessionController."""

    CSS = chrome.APP_CSS
    HORIZONTAL_BREAKPOINTS: list[tuple[int, str]] | None = [  # noqa: RUF012
        (0, "-narrow"),
        (chrome.NARROW_WIDTH, "-wide"),
    ]

    BINDINGS: ClassVar[list[BindingType]] = [
        # Ctrl+C never quits: it clears the input, or steers/aborts a running
        # turn (3-state machine in turns.action_ctrl_c). Quit is on Ctrl+D
        # below — the modern CLI convention (ESC interrupts, Ctrl+D quits).
        Binding("ctrl+c", "ctrl_c", "Interrupt / clear", show=False, priority=True),
        Binding(
            "ctrl+q", "queue_follow_up", "Queue follow-up", show=False, priority=True
        ),
        Binding("ctrl+d", "ctrl_d", "Quit", show=False, priority=False),
        Binding("ctrl+t", "toggle_mode", "toggle focus mode", show=False),
        Binding(
            "ctrl+b",
            "background_step",
            "Move running step to background",
            show=False,
            priority=True,
        ),
        Binding(
            "ctrl+o",
            "toggle_detail",
            "Toggle reasoning/output",
            show=False,
            priority=True,
        ),
        Binding(
            "alt+r", "retry_failed", "Retry failed turn", show=False, priority=True
        ),
        Binding("alt+f", "fix_failed", "Fix failed turn", show=False, priority=True),
        Binding("f1", "show_shortcuts", "Show shortcuts", show=False, priority=True),
        Binding("f2", "toggle_sidebar", "Workspace", show=False, priority=True),
        Binding("f6", "switch_pane_focus", "Switch pane", show=False, priority=True),
        Binding(
            "shift+tab",
            "cycle_permission_mode",
            "Cycle permission mode",
            show=False,
            priority=True,
        ),
        Binding("ctrl+p", "cycle_model", "Cycle model", show=False, priority=True),
        Binding(
            DEFAULT_VOICE_KEY,
            "toggle_voice",
            "Voice input",
            id="voice",
            show=False,
            priority=True,
        ),
        # Live only while voice is busy (see check_action); otherwise Esc passes on.
        Binding("escape", "cancel_voice", show=False, priority=True),
        Binding("ctrl+l", "redraw", "Redraw screen", show=False, priority=True),
        # ponytail: terminal-style copy. Distinct from app-wide ctrl+c, so no
        # conflict. Fires only when the screen has a non-empty selection.
        Binding("ctrl+shift+c", "copy_selection", "Copy", show=False, priority=False),
        Binding(
            "pageup",
            "transcript_page_up",
            "Page up transcript",
            show=False,
            priority=True,
        ),
        Binding(
            "pagedown",
            "transcript_page_down",
            "Page down transcript",
            show=False,
            priority=True,
        ),
    ]

    def __init__(
        self,
        *,
        runtime: Any | None = None,
        workspace: Path | str | None = None,
        store: FileTapeStore | None = None,
        session_id: str | None = None,
        continue_latest: bool = False,
        add_dirs: Sequence[Path] = (),
        provider: Any | None = None,
        trusted: bool | None = None,
        host: Any | None = None,
    ) -> None:
        super().__init__()
        for theme in build_textual_themes():
            self.register_theme(theme)
        self.theme = DEFAULT_THEME
        self._osc_status = OscStatusReporter()
        self._osc_title = OscTitleReporter()
        self.runtime = runtime
        self.workspace = Path(workspace or Path.cwd())
        self.store = store
        self.session_id = session_id
        self.continue_latest = continue_latest
        self._add_dirs = tuple(add_dirs)
        self.provider = provider
        self.trusted = trusted
        self.router: SlashCommandRouter | None = None
        self.mode: Any | None = None
        # The in-process AgentHost owns the session/TurnManager registry and
        # the active turn task; ``active_session_id`` is the one session this
        # single-session TUI renders.
        self.host: Any = host
        # The TUI owns the host lifecycle (start on mount, stop on unmount)
        # when it builds the host itself or adopts an injected host that is
        # not already running. A host already STARTED at injection stays the
        # caller's: the TUI neither starts nor stops it. The caller may flip
        # this flag explicitly.
        self.host_tui_owned: bool = (
            host is None or host.lifecycle_state is not HostLifecycle.STARTED
        )
        self.active_session_id: str | None = None
        self.active_profile: AgentProfile | None = None
        self.turns: TurnManager[None] | None = None
        self.controller: SessionController | None = None
        self._current_route: Route | None = None
        self._last_ctrl_c: float | None = None
        self._last_viewport_size: tuple[int, int] | None = None
        self._ask_queue = AskQueue(self._show_picker)
        self._swarm_view = SwarmViewAdapter(self)
        self.voice = voice_binding.make_voice(self)
        self.voice_key = voice_binding.configured_key(self)
        self.set_keymap({"voice": self.voice_key})

    def get_driver_class(self) -> type[Driver]:
        """Use the SIGWINCH-safe Linux/macOS driver for real terminal runs."""
        return resolve_tui_driver(super().get_driver_class())

    def compose(self) -> ComposeResult:
        """Compose the app-mounted session regions."""
        yield SessionBar(id="session-bar")
        with Horizontal(id="body"):
            with Vertical(id="main-col"):  # noqa: SIM117
                with VerticalScroll(id="transcript", can_focus=False):
                    yield WelcomeBox("", id="welcome")
            yield SidebarView(id="sidebar")
        yield DockView(id="dock")

    def _make_trust_widget(self, workspace: Path) -> InlineRadioSelect:
        """Build the inline trust prompt widget (used by SessionController)."""
        return InlineRadioSelect(f"Trust the files in {workspace}?", ["Yes", "No"])

    def __getattr__(self, name: str) -> Any:
        """Delegate moved session attributes/methods to the controller."""
        if name.startswith("__") or self.__dict__.get("controller") is None:
            raise AttributeError(name)
        controller = self.__dict__["controller"]
        try:
            return getattr(controller, name)
        except AttributeError:
            raise AttributeError(name) from None

    @work
    async def on_mount(self) -> None:
        """Construct the session controller and build runtime state."""
        self.controller = SessionController(self, add_dirs=self._add_dirs)
        self.watch(
            self.screen,
            "focused",
            lambda old, new: _route_focused(self, old, new),
            init=False,
        )
        navigate(self, SessionRoute(session_id=self.session_id))
        emit_terminal_title(self, build_terminal_title(self.workspace.name))
        self._sync_responsive_widgets(self.size.width, self.size.height)
        await self.controller.mount()
        self._sync_swarm_views()

    def on_resize(self, event: events.Resize) -> None:
        """Adapt chrome for narrow terminals and clear stale viewport cells."""
        new_size = (event.size.width, event.size.height)
        previous = self._last_viewport_size
        self._last_viewport_size = new_size
        self._sync_responsive_widgets(event.size.width, event.size.height)
        if previous is not None and previous != new_size:
            self._clear_and_repaint()
        if self.is_mounted and self.controller is not None:
            ui_sync.sync_chrome(self.controller)

    def _sync_responsive_widgets(self, width: int, height: int | None = None) -> None:
        narrow = width > 0 and width < chrome.NARROW_WIDTH
        with contextlib.suppress(NoMatches):
            self.query_one("#prompt-input", Composer).apply_width_mode(narrow=narrow)
        if height is not None and height > 0:
            with contextlib.suppress(NoMatches):
                self.query_one("#dock", DockView).apply_viewport_height(height)
        if self.controller is not None:
            chrome.refresh_welcome_banner(self.controller, width=width, height=height)
            chrome.refresh_task_tree(self.controller, width=width)

    def _clear_and_repaint(self) -> None:
        driver = getattr(self, "_driver", None)
        clear = getattr(driver, "clear_viewport", None)
        if callable(clear):
            clear()
        self.screen.refresh(repaint=True, layout=True)

    async def on_unmount(self) -> None:
        """Tear down the in-process host exactly once on shutdown.

        Only a TUI-owned host is stopped; a caller-injected already-started
        host stays the caller's to stop. No-ops when no host was built.
        """
        await self.voice.close()
        self._ask_queue.cancel_all()
        self._swarm_view.close()
        clear_terminal_title(self)
        if self.controller is not None:
            await self.controller._detach_runtime()
        host = getattr(self, "host", None)
        if host is not None and self.host_tui_owned:
            await host.stop()

    @work
    async def _run_turn(
        self,
        text: str,
        images: tuple[ImageAttachment, ...] = (),
        busy_mode: BusyMode | None = None,
    ) -> None:
        """Worker: run one submission through the session controller."""
        if self.controller is not None:
            if busy_mode is not None:
                await self.controller.submit_text(
                    text, images=images, busy_mode=busy_mode
                )
            else:
                await self.controller.submit_text(text, images=images)
            self._sync_swarm_views()

    async def ask_user(self, question: Question) -> str:
        """Ask a structured question through the FIFO dock queue."""
        return await self._ask_queue.ask(question, session_id=current_session_id())

    async def pick(self, request: PickerRequest) -> str | None:
        """Show a nullable command picker serialized through the FIFO dock queue."""
        return await self._ask_queue.ask_nullable(
            request, session_id=current_session_id()
        )

    async def _show_picker(self, question: PickerInput) -> tuple[str, bool]:
        """Render one queued question/picker; report the value and Esc cancellation."""
        session_id = current_session_id()
        is_active_session = (
            session_id is None or session_id == self.active_session_id
        ) and not question.prompt.startswith("[swarm:")
        if session_id is not None and session_id != self.active_session_id:
            self.notify(f"Session {session_id} is waiting for approval.")
            if not question.prompt.startswith("[swarm:"):
                prefixed = f"[{session_id}] {question.prompt}"
                if isinstance(question, PickerRequest):
                    question = _dc_replace(question, prompt=prefixed)
                else:
                    question = question.model_copy(update={"prompt": prefixed})
        picker = self.query_one("#dock-picker", DockPicker)
        if (
            isinstance(question, Question)
            and is_approval_question(question)
            and is_active_session
            and not ({"ask", "ask_nullable"} & set(vars(picker)))
        ):
            panel = self.query_one("#approval-panel", ApprovalPanel)
            if self.controller is not None:
                self.controller._transcript.state_machine.enter_awaiting()
                ui_sync.sync_chrome(self.controller)
            value = deny_default(question)
            cancelled = True
            try:
                value, cancelled = await panel.ask_approval(question)
            finally:
                if self.controller is not None:
                    self.controller._transcript.state_machine.leave_awaiting(
                        denied=(cancelled or value == "deny")
                    )
                    ui_sync.sync_chrome(self.controller)
            if (
                not cancelled
                and value == "deny"
                and panel.edited_command
                and self.controller is not None
            ):
                self.controller._start_turn(f"Run this instead: {panel.edited_command}")
            return value, cancelled
        value = await picker.ask_nullable(question)
        if value is None:
            return deny_default(question), True
        return value, False

    def _sync_swarm_views(self) -> None:
        """Attach this TUI to any swarm service not yet subscribed."""
        self._swarm_view.sync()

    def on_key(self, event: events.Key) -> None:
        _route_key(self, event)

    def action_toggle_sidebar(self) -> None:
        _toggle_sidebar(self)

    def action_switch_pane_focus(self) -> None:
        _switch_pane_focus(self)

    async def action_retry_failed(self) -> None:
        if self.controller is not None:
            await self.controller.action_retry_failed()

    async def action_fix_failed(self) -> None:
        if self.controller is not None:
            await self.controller.action_fix_failed()

    async def action_show_shortcuts(self) -> None:
        if self.controller is not None:
            await self.controller.action_show_shortcuts()

    def action_toggle_voice(self) -> None:
        voice_binding.toggle(self)

    def action_cancel_voice(self) -> None:
        self.cancel_voice()

    def cancel_voice(self) -> bool:
        """Stop a recording or its processing; ``False`` when voice is idle."""
        return self.voice.cancel()

    async def action_ctrl_c(self) -> None:
        if self.cancel_voice():
            return
        if self.controller is not None:
            await self.controller.action_ctrl_c()

    async def action_queue_follow_up(self) -> None:
        if self.controller is None:
            return
        with contextlib.suppress(NoMatches):
            dock = self.query_one("#dock", DockView)
            if (
                dock.dock_picker.is_open
                or dock.approval_panel.is_open
                or dock.slash_complete.display
                or self.focused is not dock.composer
            ):
                return
            dock.submit_composer(busy_mode="follow_up")

    async def action_ctrl_d(self) -> None:
        """Quit on Ctrl+D — the modern CLI convention (replaces Ctrl+C quits).

        Ctrl+D only quits when there is no running turn and the composer is
        empty, mirroring MiMo-Code / fish / zsh. Otherwise it is a no-op so a
        half-typed draft or a running turn isn't lost. ESC handles interrupt.
        """
        if self.controller is not None:
            await self.controller.action_ctrl_d()

    async def action_copy_selection(self) -> None:
        if self.controller is not None:
            await self.controller.action_copy_selection()

    async def action_background_step(self) -> None:
        if self.controller is not None:
            await self.controller.action_background_step()

    def action_toggle_detail(self) -> None:
        if self.controller is not None:
            ui_sync.toggle_ctrl_o(self.controller)

    def watch_theme(self, _old: str, _new: str) -> None:
        controller = self.__dict__.get("controller")
        if self.is_mounted and controller is not None:
            ui_sync.refresh_after_theme_change(controller)

    def action_toggle_mode(self) -> None:
        if self.controller is not None:
            self.controller.action_toggle_mode()

    def action_cycle_model(self) -> None:
        if self.controller is not None:
            command_flow.cycle_model(self.controller)

    def action_cycle_permission_mode(self) -> None:
        if self.controller is not None:
            ui_sync.cycle_permission_mode_ui(self.controller)

    def _has_blocking_overlay(self) -> bool:
        return _has_blocking_overlay(self)

    def _sidebar_has_focus(self) -> bool:
        focused = self.focused
        return focused is not None and any(
            isinstance(widget, SidebarView) for widget in focused.ancestors_with_self
        )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Yield PageUp/PageDown and shortcuts to modals and active dock overlays."""
        if action == "cancel_voice":
            return self.voice.busy
        if action in ("toggle_sidebar", "switch_pane_focus") and (
            self._has_blocking_overlay() or isinstance(self.focused, OptionList)
        ):
            return False
        if self._sidebar_has_focus() and action in (
            "cycle_permission_mode",
            "transcript_page_up",
            "transcript_page_down",
        ):
            return False
        if action in ("transcript_page_up", "transcript_page_down"):
            if self.screen is not self.screen_stack[0]:
                return False
            if isinstance(self.focused, OptionList):
                return False
            with contextlib.suppress(NoMatches):
                dock = self.query_one("#dock", DockView)
                if dock.dock_picker.is_open or dock.approval_panel.is_open:
                    return False
        if (
            action in ("show_shortcuts", "cycle_permission_mode", "toggle_voice")
            and self._has_blocking_overlay()
        ):
            return False
        return super().check_action(action, parameters)

    def action_transcript_page_up(self) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one("#transcript", VerticalScroll).scroll_page_up(animate=False)

    def action_transcript_page_down(self) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one("#transcript", VerticalScroll).scroll_page_down(
                animate=False
            )

    def action_redraw(self) -> None:
        """Clear stale remote-terminal cells and force a full screen repaint."""
        self._clear_and_repaint()


__all__ = ["SakeApp"]
