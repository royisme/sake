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

import asyncio
from typing import TYPE_CHECKING, Any

from textual.containers import VerticalScroll
from textual.widgets.markdown import MarkdownStream

from sake.app.motion.reveal import RevealBuffer
from sake.app.tui.segment_stream import SegmentStream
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
        self._segment: SegmentStream | None = None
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
        # Held for a whole replay so two replays cannot mix their messages.
        self.replay_lock = asyncio.Lock()

    @property
    def segment(self) -> SegmentStream | None:
        return self._segment

    @segment.setter
    def segment(self, value: SegmentStream | None) -> None:
        self._segment = value

    @property
    def active_assistant(self) -> AssistantMessageView | None:
        segment = self._segment
        return segment.assistant if segment is not None else None

    @active_assistant.setter
    def active_assistant(self, value: AssistantMessageView | None) -> None:
        if self._segment is not None:
            self._segment.assistant = value

    @property
    def active_stream(self) -> MarkdownStream | None:
        segment = self._segment
        return segment.stream if segment is not None else None

    @active_stream.setter
    def active_stream(self, value: MarkdownStream | None) -> None:
        if value is None:
            if self._segment is not None:
                self._segment.stream = None
            return
        if self._segment is None:
            self._segment = SegmentStream(value, None, owner=self._controller)
        else:
            self._segment.stream = value

    @property
    def reveal_buffer(self) -> RevealBuffer | None:
        segment = self._segment
        return segment.buffer if segment is not None else None

    @reveal_buffer.setter
    def reveal_buffer(self, value: RevealBuffer | None) -> None:
        if self._segment is not None:
            self._segment.buffer = value

    @property
    def reveal_task(self) -> Any | None:
        segment = self._segment
        return segment.pump_task if segment is not None else None

    @reveal_task.setter
    def reveal_task(self, value: Any | None) -> None:
        if self._segment is not None:
            self._segment.pump_task = value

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

    def _seal_segment(self) -> None:
        segment = self._segment
        if segment is not None:
            # Seal stops the pump synchronously; schedule_close finishes the
            # async stream stop so no Textual task outlives this reset.
            segment.seal()
            segment.schedule_close()
        self._segment = None

    def reset_for_turn(self) -> None:
        """Clear per-turn state at the start of a new agent turn."""
        self._seal_segment()
        self._streamed_any = False
        self._turn_had_assistant = False
        self.active_turn_header = None
        self.active_thinking = None
        self.active_activity_group = None
        self.activity_group_closed = False

    def clear(self) -> None:
        """Reset all transcript state (used by ``/clear``)."""
        self.state_machine.reset()
        self._seal_segment()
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
