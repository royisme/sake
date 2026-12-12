"""TUI view regions — state holders grouped by screen region.

Phase 3 of ``docs/tasks/tui-refactor.md`` (App-as-screen variant): the
``SessionController`` is the screen-equivalent; these view objects own the
per-region state the controller delegates to.

- ``transcript.TranscriptView`` — scrollback stream/tool-event rendering state.
- ``dock.DockView`` — fixed composer/completion/picker/status region, including
  composer/slash message handling.
- ``sidebar.SidebarView`` — right-side task panel region.
"""

from sake.app.tui.views.dock import DockView
from sake.app.tui.views.sidebar import SidebarView
from sake.app.tui.views.transcript import TranscriptView

__all__ = ["DockView", "SidebarView", "TranscriptView"]
