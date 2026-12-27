"""TUI chrome helpers: CSS, welcome banner, status widgets, and exit copy."""

import contextlib
from typing import Any

from textual.containers import VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Static

from sake.app.tui import welcome_view
from sake.app.tui.blocks import WelcomeBox
from sake.app.tui.key_hints import SHORTCUTS_HELP
from sake.app.tui.motion.welcome import SakeMode
from sake.app.tui.styles import APP_CSS
from sake.app.tui.views.dock import DockView
from sake.app.tui.views.sidebar.task import render_run_summary, run_summary_wanted
from sake.app.tui.views.sidebar.workspace import WorkspaceSidebar
from sake.app.welcome import goodbye_banner

NARROW_WIDTH = 80


def _refocus_input_after_modal(root: Any) -> None:
    with contextlib.suppress(NoMatches, Exception):
        root.query_one("#dock", DockView).focus_input()


def show_shortcuts_help(app: Any) -> None:
    """Open the shortcuts modal screen, or append help text on stub apps."""
    root = getattr(app, "app", app)
    push_screen = getattr(root, "push_screen", None)
    screen_stack = getattr(root, "screen_stack", None)
    if callable(push_screen) and isinstance(screen_stack, list):
        from sake.app.tui.screens.modals.shortcuts import ShortcutsModal

        if len(screen_stack) > 1 or any(
            isinstance(screen, ShortcutsModal) for screen in screen_stack
        ):
            return
        push_screen(
            ShortcutsModal(),
            lambda _result=None: _refocus_input_after_modal(root),
        )
        return
    coro = app._append_message("system", SHORTCUTS_HELP)
    run_worker = getattr(app, "run_worker", None)
    if callable(run_worker):
        run_worker(coro, exclusive=False)
    else:
        coro.close()


__all__ = [
    "APP_CSS",
    "CTRL_C_INTERRUPT_WINDOW",
    "NARROW_WIDTH",
    "anchor_transcript",
    "clear_welcome",
    "goodbye_exit",
    "goodbye_message",
    "has_conversation_history",
    "play_welcome",
    "refresh_goal_bar",
    "refresh_task_tree",
    "refresh_welcome_banner",
    "settle_welcome",
    "show_shortcuts_help",
    "show_welcome_banner",
]


CTRL_C_INTERRUPT_WINDOW = 2.0


def has_conversation_history(runtime: Any) -> bool:
    """Return True if the active tape branch already contains chat turns."""
    return any(
        entry.kind_value in ("user", "assistant")
        for entry in runtime.record.tape.lineage()
    )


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
    """Play the finite ``open`` (first-trust) or ``pour`` (returning) banner."""
    welcome_view.play_welcome(
        app, mode=mode, width=width, height=height, dims_fn=_viewport_dims
    )


def show_welcome_banner(
    app: Any,
    *,
    mode: SakeMode | None = None,
    width: int | None = None,
    height: int | None = None,
) -> None:
    """Render the settled sake welcome banner for the current viewport size."""
    welcome_view.show_welcome_banner(
        app, mode=mode, width=width, height=height, dims_fn=_viewport_dims
    )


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
    """Update sidebar data without changing its visibility, page, or focus."""
    try:
        sidebar = app.query_one("#sidebar", WorkspaceSidebar)
    except Exception:
        return
    root = getattr(app, "app", app)
    sidebar.bind_session(getattr(root, "active_session_id", None))
    resolved_width = width or getattr(getattr(root, "size", None), "width", 0) or 0
    if resolved_width:
        sidebar.apply_viewport_width(resolved_width)
    show_run = False
    run_summary = ""
    host = getattr(app, "host", None)
    active_session_id = getattr(root, "active_session_id", None)
    if host is not None and active_session_id is not None:
        snapshot = host.snapshot(active_session_id)
        show_run = run_summary_wanted(snapshot)
        run_summary = render_run_summary(snapshot) if show_run else ""
    runtime = app.runtime
    tasks: list[Any] = []
    header = ""
    children: list[str] = []
    if runtime is not None and not runtime.tasks.is_empty():
        tasks = list(runtime.tasks.tasks)
        header, children = runtime.tasks.tree_lines()
    sidebar.refresh_content(
        tasks=tasks,
        tree_header=header,
        tree_children=children,
        run_summary=run_summary,
        show_run_summary=show_run,
    )


async def goodbye_exit(app: Any) -> None:
    """Shared exit point for /quit and idle Ctrl+C."""
    await app._append_message("system", app._goodbye_message())
    app.exit()


def anchor_transcript(app: Any) -> None:
    """Enable shell-style tail-follow for the transcript."""
    app.query_one("#transcript", VerticalScroll).anchor()
