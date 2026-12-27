"""TUI chrome helpers: CSS, welcome banner, status widgets, and exit copy."""

from typing import Any

from textual.containers import Vertical, VerticalScroll
from textual.widgets import Static

from sake.app.tui.blocks import TaskTree, WelcomeBox
from sake.app.tui.motion.welcome import (
    SakeMode,
    settled_welcome,
    welcome_sequence,
)
from sake.app.tui.theme import theme_for_app
from sake.app.tui.views.sidebar.task import render_run_summary, run_summary_wanted
from sake.app.welcome import goodbye_banner

NARROW_WIDTH = 80

APP_CSS = """
#session-bar {
    height: 1;
    background: $panel;
    padding: 0 2;
}

#transcript {
    height: 1fr;
    padding: 1 3 0 2;
    background: $background;
}

#body {
    height: 1fr;
}

#main-col {
    width: 1fr;
    height: 1fr;
}

#sidebar {
    width: auto;
    min-width: 24;
    height: 1fr;
    display: none;
    border-left: solid $primary;
}

MessageView {
    margin-bottom: 1;
}

MessageView.user {
    background: $boost;
    color: $foreground;
    padding: 0 2;
    margin: 0 0 1 2;
    border: none;
}

MessageView.system {
    color: $text-muted;
    border-left: tall $border;
    padding: 0 1;
    margin: 0 0 1 2;
}

AssistantMessageView {
    max-width: 100;
    margin: 1 0 1 2;
    padding: 0;
}

.role-tag {
    text-style: bold;
    margin-top: 1;
    padding: 0 1;
}
.role-tag.role-user {
    color: $foreground;
}
.role-tag.role-assistant {
    color: $secondary;
}
.role-tag.role-system {
    color: $text-muted;
}
#transcript > .role-tag:first-child {
    margin-top: 0;
}

TurnDivider, TurnHeader {
    height: auto;
    padding: 0 1;
}

ThinkingBlock {
    height: auto;
    padding: 0 1;
    margin-left: 2;
}

ThinkingBlock:focus {
    background: $surface;
}

ActivityGroupView {
    height: auto;
    padding: 0 1;
    margin: 0 0 0 2;
}

ActivityGroupView:focus {
    background: $surface;
}

#context-warn {
    display: none;
    height: auto;
    padding: 0 1;
    margin: 0 2 0 2;
    background: $warning 15%;
}

#dock {
    height: auto;
    max-height: 100%;
}

#turn-status {
    height: 1;
    padding: 0 2;
}

#welcome {
    border: none;
    background: transparent;
    width: 100%;
    height: 1fr;
    content-align: center middle;
    text-align: left;
    padding: 1;
}

#attachment-bar {
    height: auto;
    margin: 0 1;
    padding: 0 1;
    display: none;
    align: left middle;
}

.attachment-chip {
    width: auto;
    height: 1;
    padding: 0 1;
    margin-right: 1;
    background: $panel;
    color: $text;
}

.attachment-chip:hover {
    background: $accent;
    color: $text;
}

.attachment-hint {
    width: auto;
    height: 1;
    color: $text-muted;
}

#input-bar {
    height: auto;
    border: round $border;
    background: $surface;
    margin: 0 2;
    padding: 0 1;
    align: left middle;
}

#input-bar:focus-within {
    border: round $primary;
}

#input-bar.-busy {
    border: round $border;
}

#input-bar.-busy:focus-within {
    border: round $secondary;
}

#prompt-caret {
    width: 2;
    color: $text-muted;
    text-style: bold;
    content-align: center middle;
}

#input-bar:focus-within #prompt-caret {
    color: $primary;
}

#input-bar.-busy #prompt-caret {
    color: $text-muted;
}

#input-bar.-busy:focus-within #prompt-caret {
    color: $secondary;
}

#prompt-input {
    border: none;
    background: transparent;
    height: 1;
    padding: 0;
    width: 1fr;
}

#prompt-input:focus {
    border: none;
    background: transparent;
}

#goal-bar {
    height: auto;
    color: $text-muted;
    padding: 0 1;
    display: none;
}

#task-tree {
    height: auto;
    color: $text-muted;
    padding: 1;
}

#run-summary {
    height: auto;
    color: $text-muted;
    padding: 1;
    display: none;
}

#key-hints {
    height: 1;
    padding: 0 2;
    color: $text-muted;
}

#status-line {
    height: 1;
    background: $panel;
    color: $text-muted;
    padding: 0 2;
}

Screen.-narrow #session-bar {
    padding: 0 1;
}

Screen.-narrow #transcript {
    padding: 0 1;
}

Screen.-narrow #welcome {
    padding: 0;
}

Screen.-narrow #attachment-bar {
    margin: 0;
    padding: 0 1;
}

Screen.-narrow #input-bar {
    margin: 0 1;
    padding: 0 1;
}

Screen.-narrow #key-hints {
    padding: 0 1;
}

Screen.-narrow #status-line {
    padding: 0 1;
}

Screen.-narrow #context-warn {
    margin: 0 1;
}

Screen.-narrow #sidebar {
    display: none;
}
"""

CTRL_C_INTERRUPT_WINDOW = 2.0


def has_conversation_history(runtime: Any) -> bool:
    """Return True if the active tape branch already contains chat turns."""
    return any(
        entry.kind_value in ("user", "assistant")
        for entry in runtime.record.tape.lineage()
    )


def _welcome_accent(app: Any) -> str:
    return theme_for_app(app).get("agent_identity") or "cyan"


def _is_dark(app: Any) -> bool:
    return theme_for_app(app).mode == "dark"


def _is_narrow(app: Any, width: int | None = None) -> bool:
    if width is None:
        root = getattr(app, "app", app)
        size = getattr(root, "size", None)
        width = getattr(size, "width", 0)
    return isinstance(width, int) and 0 < width < NARROW_WIDTH


def _viewport_dims(
    app: Any, width: int | None = None, height: int | None = None
) -> tuple[int | None, int | None]:
    root = getattr(app, "app", app)
    size = getattr(root, "size", None)
    resolved_w = width if width is not None else getattr(size, "width", None)
    resolved_h = height if height is not None else getattr(size, "height", None)
    return (
        resolved_w if isinstance(resolved_w, int) and resolved_w > 0 else None,
        resolved_h if isinstance(resolved_h, int) and resolved_h > 0 else None,
    )


def play_welcome(
    app: Any,
    *,
    mode: SakeMode = "pour",
    width: int | None = None,
    height: int | None = None,
) -> None:
    """Play the finite ``open`` (first-trust) or ``pour`` (returning) animation."""
    root = getattr(app, "app", app)
    root._welcome_mode = mode
    resolved_w, resolved_h = _viewport_dims(app, width, height)
    seq = welcome_sequence(
        mode,
        accent=_welcome_accent(app),
        width=resolved_w,
        height=resolved_h,
        dark=_is_dark(app),
    )
    box = app.query_one("#welcome", WelcomeBox)
    if len(seq.frames) <= 1:
        box.stop(seq.final_frame or (seq.frames[0] if seq.frames else ""))
        return
    box.start(seq)


def show_welcome_banner(
    app: Any,
    *,
    mode: SakeMode | None = None,
    width: int | None = None,
    height: int | None = None,
) -> None:
    """Render the settled sake pixel emblem (or minimal wordmark on tiny screens)."""
    root = getattr(app, "app", app)
    resolved_mode: SakeMode = mode or getattr(root, "_welcome_mode", "pour")
    root._welcome_mode = resolved_mode
    resolved_w, resolved_h = _viewport_dims(app, width, height)
    styled = settled_welcome(
        resolved_mode,
        accent=_welcome_accent(app),
        width=resolved_w,
        height=resolved_h,
        dark=_is_dark(app),
    )
    app.query_one("#welcome", WelcomeBox).update(styled)


def refresh_welcome_banner(
    app: Any, *, width: int | None = None, height: int | None = None
) -> None:
    """Re-render the welcome emblem on resize if it is mounted and settled."""
    root = getattr(app, "app", app)
    if getattr(root, "_welcome_mode", None) is None:
        return
    boxes = list(root.query("#welcome"))
    if not boxes or not isinstance(boxes[0], WelcomeBox):
        return
    if getattr(boxes[0], "_timer", None) is not None:
        return
    show_welcome_banner(app, width=width, height=height)


def settle_welcome(app: Any) -> None:
    """Skip remaining welcome animation frames on the user's first keystroke."""
    root = getattr(app, "app", app)
    for widget in root.query("#welcome"):
        if isinstance(widget, WelcomeBox):
            widget.settle()


def clear_welcome(app: Any) -> None:
    """Remove the intro banner once the conversation begins."""
    for widget in app.query("#welcome"):
        if isinstance(widget, WelcomeBox):
            widget.stop()
        widget.remove()


def goodbye_message(app: Any) -> str:
    """Build the exit panel from the current session metadata."""
    title: str | None = None
    session_id: str | None = None
    if app.runtime is not None and app.runtime.record is not None:
        meta = app.runtime.record.meta
        title = meta.title
        session_id = meta.id
    return goodbye_banner(title, session_id)


def refresh_goal_bar(app: Any) -> None:
    """Show the active goal as a below-editor widget."""
    bar = app.query_one("#goal-bar", Static)
    goal = app.runtime.goal if app.runtime else None
    if goal is not None and goal.status == "active":
        bar.update(f"◐ {goal.objective}")
        bar.display = True
    else:
        bar.display = False


def refresh_task_tree(app: Any, *, width: int | None = None) -> None:
    """Show the active run summary and task tree in the shared sidebar."""
    sidebar = app.query_one("#sidebar", Vertical)
    summary = app.query_one("#run-summary", Static)
    tree = app.query_one("#task-tree", TaskTree)
    show_run = False
    if app.host is not None and app.app.active_session_id is not None:
        snapshot = app.host.snapshot(app.app.active_session_id)
        show_run = run_summary_wanted(snapshot)
        summary.update(render_run_summary(snapshot) if show_run else "")
        summary.display = show_run
    runtime = app.runtime
    show_tasks = False
    if runtime is not None and not runtime.tasks.is_empty():
        show_tasks = True
        header, children = runtime.tasks.tree_lines()
        tree.update_children(header, children)
    else:
        tree.update_children("", [])
    sidebar.display = (show_run or show_tasks) and not _is_narrow(app, width)


async def goodbye_exit(app: Any) -> None:
    """Shared exit point for /quit and idle Ctrl+C."""
    await app._append_message("system", app._goodbye_message())
    app.exit()


def anchor_transcript(app: Any) -> None:
    """Enable shell-style tail-follow for the transcript."""
    app.query_one("#transcript", VerticalScroll).anchor()
