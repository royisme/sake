"""Per-session sidebar state kept apart from the widget tree."""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from sake.app.tui.views.sidebar import overview as _ov
from sake.app.tui.views.sidebar import picker as _picker
from sake.app.tui.views.sidebar import preview as _pv
from sake.app.tui.views.sidebar.layout import SidebarMode

if TYPE_CHECKING:
    from sake.app.tui.views.sidebar.providers import SidebarData

TabKind = Literal["task", "agent", "file", "diff", "shell"]


@dataclass
class SidebarTab:
    """One opened sidebar document tab."""

    tab_id: str
    kind: TabKind
    title: str
    target: str
    scroll_y: float = 0.0
    search_query: str = ""
    search_match_index: int = 0
    pre_search_scroll_y: float = 0.0
    search_jumped: bool = False


@dataclass
class SidebarState:
    """Mutable sidebar state for one session."""

    mode: SidebarMode = "hidden"
    last_open_mode: Literal["overview", "expanded"] = "overview"
    last_visible_mode: SidebarMode = "overview"
    collapsed_groups: set[str] = field(default_factory=set)
    selected_key: str | None = None
    selected_task_id: str | None = None
    selected_index: int = 0
    tabs: list[SidebarTab] = field(default_factory=list)
    active_tab_id: str | None = None
    page: str = "overview"
    session_id: str | None = None
    picker_open: bool = False
    picker_query: str = ""
    picker_index: int = 0
    search_active: bool = False

    def copy(self) -> SidebarState:
        """Return an independent copy for session switching."""
        copied = replace(self)
        copied.collapsed_groups = set(self.collapsed_groups)
        copied.tabs = [replace(tab) for tab in self.tabs]
        return copied

    def open_tab(self, kind: TabKind, target: str, title: str) -> SidebarTab:
        """Open or focus the tab for ``(kind, target)``."""
        for tab in self.tabs:
            if tab.kind == kind and tab.target == target:
                self.active_tab_id = tab.tab_id
                self.page = "detail"
                return tab
        tab = SidebarTab(
            tab_id=f"{kind}:{target}",
            kind=kind,
            title=title,
            target=target,
        )
        self.tabs.append(tab)
        self.active_tab_id = tab.tab_id
        self.page = "detail"
        return tab

    def active_tab(self) -> SidebarTab | None:
        """Return the active tab, if any."""
        return next(
            (tab for tab in self.tabs if tab.tab_id == self.active_tab_id), None
        )

    def close_tab(self, tab_id: str) -> SidebarTab | None:
        """Close one tab and activate its neighbour."""
        index = next(
            (i for i, tab in enumerate(self.tabs) if tab.tab_id == tab_id), None
        )
        if index is None:
            return self.active_tab()
        was_active = self.active_tab_id == tab_id
        self.tabs.pop(index)
        if not self.tabs:
            self.active_tab_id = None
            self.page = "overview"
            return None
        if was_active:
            neighbour = self.tabs[min(index, len(self.tabs) - 1)]
            self.active_tab_id = neighbour.tab_id
        return self.active_tab()


def turn_facts(
    controller: Any, tasks: list[Any], baseline: tuple[int, Any]
) -> tuple[bool, bool, list[str], tuple[int, Any]]:
    """Return prior-turn flag, touched flag, extra paths, next baseline."""
    state_machine = None
    with contextlib.suppress(AttributeError, TypeError):
        state_machine = getattr(
            getattr(controller, "_transcript", None), "state_machine", None
        )
    extra: list[str] = []
    turn_count = 0
    has_prior = False
    if state_machine is not None:
        turn_count = int(getattr(state_machine, "turn_count", 0) or 0)
        current = getattr(state_machine, "current_turn", None)
        extra = list(getattr(current, "files_written", []) or [])
        has_prior = turn_count > 1 or bool(getattr(state_machine, "history", []))
    signature = tuple((str(t.id), str(t.status)) for t in tasks)
    next_baseline = baseline if baseline[0] == turn_count else (turn_count, signature)
    return has_prior, signature != next_baseline[1], extra, next_baseline


def bind_session_state(sb: Any, session_id: str | None) -> None:
    """Swap ``sb`` to ``session_id``'s isolated sidebar state."""
    from textual.css.query import NoMatches as _NM
    from textual.widgets import Static as _Static

    from sake.app.tui.views.sidebar import preview as _preview
    from sake.app.tui.views.sidebar.providers import SidebarData

    if session_id == sb._state.session_id:
        return
    _picker.save_scroll(sb)
    if sb._state.session_id is not None:
        sb._session_states[sb._state.session_id] = sb._state.copy()
    restored = sb._session_states.get(session_id or "")
    sb._state = restored.copy() if restored is not None else SidebarState()
    sb._state.session_id = session_id
    sb._tasks = []
    sb._data = SidebarData()
    sb._data_signature = None
    sb._preview_cache = {}
    sb._change_status = {}
    sb._turn_baseline = (-1, ())
    sb._refresh_gen += 1
    sb._session_gen = getattr(sb, "_session_gen", 0) + 1
    sb._rendered_tab_id = None
    sb._preview_gen = getattr(sb, "_preview_gen", 0) + 1
    with contextlib.suppress(Exception):
        if sb.is_mounted:
            _ov.set_title(sb, "Workspace")
            with contextlib.suppress(_NM):
                sb.query_one("#sidebar-detail-text", _Static).update("")
                host = sb.query_one("#sidebar-preview-host")
                host.remove_children()
            _preview.close_search_quiet(sb)
            _picker.close_picker(sb)
            _picker.render_tabbar(sb)
            _ov.render_task_rows(sb)
            render_count(sb)
            _ov.render_overview(sb)
            _ov.apply_page(sb)
            _pv.render_hints(sb)
    sb.apply_viewport_width(sb._app_width() or sb._viewport_width)
    tab = sb._state.active_tab()
    if tab is not None and sb.is_mounted:
        _ov.set_title(sb, tab.title)
        if tab.kind == "task":
            task = _ov.task_by_id(sb, tab.target)
            if task is not None:
                _preview.render_task_detail(sb, task)
        else:
            sb.run_worker(_preview.load_preview(sb, tab), exclusive=False)
        _picker.restore_scroll_deferred(sb, tab)


async def collect_sidebar_data(
    runtime: Any,
    controller: Any,
    workspace: Path,
    tasks: list[Any],
    *,
    session_id: str | None,
    has_prior_turns: bool,
    touched_this_turn: bool,
    extra_paths: Any = (),
    fetch_git: bool = True,
) -> SidebarData:
    from sake.app.tui.views.sidebar.providers import (
        GitChanges,
        SidebarData,
        collect_agents,
        collect_session_files,
        collect_shell_records,
        fetch_git_changes,
    )

    errors: list[str] = []
    if fetch_git:
        try:
            changes = await fetch_git_changes(workspace)
        except (OSError, TimeoutError) as exc:
            changes = GitChanges(True, error=str(exc))
    else:
        changes = GitChanges(False)
    swarm = None
    host = getattr(controller, "host", None) or getattr(runtime, "host", None)
    for service in getattr(host, "services", ()) or ():
        if hasattr(service, "roster") and hasattr(service, "board"):
            swarm = service
            break
    try:
        agents = collect_agents(runtime, swarm_service=swarm, session_id=session_id)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        errors.append(f"Agents unavailable: {exc}")
        agents = ()
    try:
        files = collect_session_files(
            runtime, tuple(extra_paths or ()), workspace=workspace
        )
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        errors.append(f"Files unavailable: {exc}")
        files = ()
    try:
        shells = collect_shell_records(controller, runtime)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        errors.append(f"Shell unavailable: {exc}")
        shells = ()
    return SidebarData(
        tasks=tuple(tasks),
        agents=agents,
        changes=changes,
        files=files,
        shells=shells,
        errors=tuple(errors),
    )


def schedule_data_refresh(sb, *, force: bool = False) -> None:
    if not sb.is_mounted:
        return
    if not force and sb._refresh_task is not None and not sb._refresh_task.done():
        return
    if (
        not force
        and sb._data.changes is not None
        and time.monotonic() - sb._last_fetch < 0.8
    ):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    sb._refresh_gen += 1
    sb._refresh_task = loop.create_task(collect_data(sb, sb._refresh_gen))


async def collect_data(sb, generation: int) -> None:
    has_prior, touched, extra, baseline = turn_facts(
        sb._controller(), sb._tasks, sb._turn_baseline
    )
    sb._turn_baseline = baseline
    data = await collect_sidebar_data(
        sb._runtime(),
        sb._controller(),
        sb._workspace_path(),
        sb._tasks,
        session_id=sb._state.session_id,
        has_prior_turns=has_prior,
        touched_this_turn=touched,
        extra_paths=extra,
        fetch_git=sb.mode != "hidden",
    )
    if generation != sb._refresh_gen:
        return
    sb._last_fetch = time.monotonic()
    sb._data = data
    sb._change_status = (
        {c.rel_path: c.status for c in data.changes.items} if data.changes else {}
    )
    render_count(sb)
    _ov.render_overview(sb)
    if sb._state.picker_open:
        sb._render_picker()
    tab = sb.active_tab
    if tab is not None and tab.kind in ("agent", "shell"):
        sb.run_worker(
            _pv.load_preview(sb, tab, preserve_live_scroll=True), exclusive=False
        )


def task_summary(sb: Any) -> Any:
    from sake.app.tui.views.sidebar.providers import summarize_tasks

    has_prior, touched, _extra, _baseline = turn_facts(
        sb._controller(), sb._tasks, sb._turn_baseline
    )
    return summarize_tasks(
        sb._tasks, has_prior_turns=has_prior, touched_this_turn=touched
    )


def render_count(sb: Any) -> None:
    from textual.css.query import NoMatches
    from textual.widgets import Static

    with contextlib.suppress(NoMatches):
        count = sb.query_one("#task-count", Static)
        if not sb._tasks:
            count.update("")
            count.display = False
            return
        count.update(task_summary(sb).label)
        count.display = True


def _ledger_items(runtime: Any) -> list[Any]:
    ledger = getattr(runtime, "tasks", None) if runtime is not None else None
    tasks = getattr(ledger, "tasks", ledger) if ledger is not None else None
    return list(tasks) if tasks else []


def task_counts(runtime: Any) -> tuple[int, int, int]:
    """Return ``(done, abandoned, total)`` from the runtime task ledger."""
    items = _ledger_items(runtime)
    done = sum(1 for t in items if getattr(t, "status", None) == "done")
    abandoned = sum(1 for t in items if getattr(t, "status", None) == "abandoned")
    return done, abandoned, len(items)


def task_signature(runtime: Any) -> tuple[tuple[str, str], ...]:
    """Snapshot of ledger ``(id, status)`` pairs for change detection."""
    return tuple(
        (str(getattr(t, "id", "")), str(getattr(t, "status", "")))
        for t in _ledger_items(runtime)
    )


__all__ = [
    "SidebarState",
    "SidebarTab",
    "TabKind",
    "bind_session_state",
    "collect_data",
    "collect_sidebar_data",
    "render_count",
    "schedule_data_refresh",
    "task_counts",
    "task_signature",
    "task_summary",
    "turn_facts",
]
