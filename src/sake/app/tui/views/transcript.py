"""The transcript view — scrollback stream/tool-event rendering state.

``TranscriptView`` groups the per-turn rendering state that the transcript
scrollback owns: the active assistant Markdown view + stream, the working
spinner, and the live tool-call view map. It is a plain state holder bound to
the controller (which provides ``query_one``/``query`` access to the live
``#transcript`` widget); the actual streaming/tool-event *logic* stays in the
``streaming`` and ``tool_events`` helper modules, which receive the controller
as their ``app`` argument. This class only owns the fields those helpers read
and mutate, so the controller's ``__init__`` is not a flat list of session
internals.

Phase 3 of ``docs/tasks/tui-refactor.md`` (App-as-screen variant: the
``SessionController`` is the screen-equivalent; this view is its transcript
region).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.containers import VerticalScroll
from textual.widgets.markdown import MarkdownStream

from sake.app.tui.tool_views import ToolCallView
from sake.app.tui.turn_state import TurnStateMachine
from sake.app.tui.turn_view import ActivityGroupView, ThinkingBlock, TurnHeader
from sake.app.tui.widgets import ActionSpinner, AssistantMessageView

if TYPE_CHECKING:
    from sake.app.tui.session_controller import SessionController


class TranscriptView:
    """Owns the transcript's per-turn rendering state.

    The controller exposes these fields by delegating to a single
    ``TranscriptView`` instance, so ``app._active_assistant`` /
    ``app._tool_views`` / … (reached via ``__getattr__``) resolve here.
    """

    def __init__(self, controller: SessionController) -> None:
        self._controller = controller
        self._active_assistant: AssistantMessageView | None = None
        self._active_stream: MarkdownStream | None = None
        self._active_spinner: ActionSpinner | None = None
        self._streamed_any = False
        self._turn_had_assistant = False
        self._tool_views: dict[str, ToolCallView] = {}
        self.state_machine = TurnStateMachine()
        self.active_turn_header: TurnHeader | None = None
        self.active_thinking: ThinkingBlock | None = None
        self.active_activity_group: ActivityGroupView | None = None
        self.activity_group_closed = False
        self.last_user_prompt = ""
        self._last_user_images: tuple[Any, ...] = ()

    # The helpers (streaming.py / tool_events.py) read/write these via the
    # controller's ``app.<field>`` duck-typed access, which lands here through
    # the controller's property delegations.

    @property
    def active_assistant(self) -> AssistantMessageView | None:
        return self._active_assistant

    @active_assistant.setter
    def active_assistant(self, value: AssistantMessageView | None) -> None:
        self._active_assistant = value

    @property
    def active_stream(self) -> MarkdownStream | None:
        return self._active_stream

    @active_stream.setter
    def active_stream(self, value: MarkdownStream | None) -> None:
        self._active_stream = value

    @property
    def active_spinner(self) -> ActionSpinner | None:
        return self._active_spinner

    @active_spinner.setter
    def active_spinner(self, value: ActionSpinner | None) -> None:
        self._active_spinner = value

    @property
    def streamed_any(self) -> bool:
        return self._streamed_any

    @streamed_any.setter
    def streamed_any(self, value: bool) -> None:
        self._streamed_any = value

    @property
    def turn_had_assistant(self) -> bool:
        return self._turn_had_assistant

    @turn_had_assistant.setter
    def turn_had_assistant(self, value: bool) -> None:
        self._turn_had_assistant = value

    @property
    def tool_views(self) -> dict[str, ToolCallView]:
        return self._tool_views

    @property
    def last_user_images(self) -> tuple[Any, ...]:
        return self._last_user_images

    @last_user_images.setter
    def last_user_images(self, value: tuple[Any, ...]) -> None:
        self._last_user_images = value

    async def append(self, widget: Any) -> None:
        """Mount one widget at the tail of ``#transcript`` (sole append path)."""
        transcript = self._controller.query_one("#transcript", VerticalScroll)
        await transcript.mount(widget)

    def reset_for_turn(self) -> None:
        """Clear per-turn state at the start of a new agent turn."""
        self._active_assistant = None
        self._streamed_any = False
        self._turn_had_assistant = False
        self.active_turn_header = None
        self.active_thinking = None
        self.active_activity_group = None
        self.activity_group_closed = False

    def clear(self) -> None:
        """Reset all transcript state (used by ``/clear``)."""
        self.state_machine.reset()
        self._active_assistant = None
        self._active_stream = None
        self._active_spinner = None
        self._streamed_any = False
        self._turn_had_assistant = False
        self._tool_views.clear()
        self.active_turn_header = None
        self.active_thinking = None
        self.active_activity_group = None
        self.activity_group_closed = False
        self.last_user_prompt = ""
        self._last_user_images = ()
