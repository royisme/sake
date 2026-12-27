"""Read-only preview rendering and in-page search helpers."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.markdown import Markdown as RichMarkdown
from rich.syntax import Syntax as RichSyntax
from rich.text import Text
from textual.containers import HorizontalScroll, Vertical
from textual.css.query import NoMatches
from textual.widgets import Input, Static

from sake.app.tui.views.sidebar import overview as _ov
from sake.app.tui.views.sidebar.search import (
    find_matches,
    highlighted_text,
    line_of_offset,
)

SOURCE_SUFFIXES = frozenset(
    {".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".sh"}
) | frozenset({".css", ".java", ".c", ".h", ".cpp", ".rb", ".toml"})
MARKDOWN_SUFFIXES = {".md", ".markdown"}
JSON_SUFFIXES = {".json"}
YAML_SUFFIXES = {".yaml", ".yml"}


@dataclass(frozen=True)
class PreviewContent:
    kind: str
    title: str
    text: str
    error: str | None = None
    truncated: bool = False


def suffix_of(target: str) -> str:
    return Path(target).suffix.lower()


def format_json_text(text: str) -> str | None:
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return json.dumps(parsed, indent=2, ensure_ascii=False)


def diff_text(content: str) -> Text:
    result = Text()
    for line in content.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            style = "green"
        elif line.startswith("-") and not line.startswith("---"):
            style = "red"
        elif line.startswith("@@"):
            style = "dim"
        else:
            style = ""
        result.append(line + "\n", style=style or None)
    return result


def code_theme_for(sb: Any) -> str:
    with contextlib.suppress(Exception):
        app = sb.app
        dark = getattr(getattr(app, "current_theme", None), "dark", None)
        if dark is False:
            return "ansi_light"
        if dark is True:
            return "ansi_dark"
        name = str(getattr(app, "theme", "") or "")
        if "paper" in name or "light" in name:
            return "ansi_light"
    return "ansi_dark"


def build_preview_widget(
    content: PreviewContent,
    *,
    target: str = "",
    formatted: bool = False,
    search_query: str = "",
    search_index: int = 0,
    code_theme: str = "ansi_dark",
) -> Vertical:
    if content.error:
        error = Static(
            f"{content.error}\n\nEsc 返回", id="sidebar-preview-error", markup=False
        )
        return Vertical(error, id="sidebar-preview-pane")
    text = content.text
    suffix = suffix_of(target or content.title)
    if search_query:
        matches = find_matches(text, search_query)
        active = search_index % len(matches) if matches else 0
        found = Static(
            highlighted_text(text, search_query, active=active),
            id="sidebar-preview-text",
            markup=False,
        )
        return Vertical(found, id="sidebar-preview-pane")
    widget: Any
    if content.kind == "diff":
        widget = Static(diff_text(text), id="sidebar-preview-text", markup=False)
    elif content.kind in ("shell", "task", "agent"):
        widget = Static(text, id="sidebar-preview-text", markup=False)
    elif suffix in MARKDOWN_SUFFIXES:
        widget = Static(
            RichMarkdown(text, code_theme=code_theme, hyperlinks=False),
            id="sidebar-preview-text",
            markup=False,
        )
        widget.styles.height = "auto"
    elif suffix in SOURCE_SUFFIXES:
        rendered = RichSyntax(
            text, suffix.lstrip("."), line_numbers=True, word_wrap=False
        )
        inner = Static(rendered, id="sidebar-preview-text", markup=False)
        widget = HorizontalScroll(inner, id="sidebar-preview-hscroll")
    elif suffix in JSON_SUFFIXES:
        shown = format_json_text(text) if formatted else None
        if formatted and shown is None:
            shown = "格式化失败：无效的 JSON，已显示原文\n" + text  # noqa: RUF001
        widget = Static(
            shown if shown is not None else text,
            id="sidebar-preview-text",
            markup=False,
        )
    elif suffix in YAML_SUFFIXES:
        shown = "YAML 预览不支持格式化，已显示原文\n" + text if formatted else text  # noqa: RUF001
        widget = Static(shown, id="sidebar-preview-text", markup=False)
    else:
        widget = Static(text, id="sidebar-preview-text", markup=False)
    children = [widget]
    if content.truncated:
        children.append(
            Static("… truncated", id="sidebar-preview-truncated", markup=False)
        )
    return Vertical(*children, id="sidebar-preview-pane")


def task_detail_text(task: Any) -> str:
    parent = getattr(task, "parent_id", None) or "-"
    return f"{task.id}\nParent: {parent}\nStatus: {task.status}\n{task.summary}"


def render_task_detail(sb: Any, task: Any) -> None:
    text = task_detail_text(task)
    with contextlib.suppress(NoMatches):
        widget = sb.query_one("#sidebar-detail-text", Static)
        tab = sb.active_tab
        if sb._state.search_active and tab is not None and tab.search_query:
            widget.update(
                highlighted_text(text, tab.search_query, active=tab.search_match_index)
            )
        else:
            widget.update(text)
    sb._rendered_tab_id = f"task:{task.id}"
    _ov.set_title(sb, f"{task.id} {task.summary}")


def _restore(sb: Any, tab: Any) -> None:
    from sake.app.tui.views.sidebar.picker import restore_scroll

    restore_scroll(sb, tab)


def render_cached_preview(sb: Any, tab: Any, *, restore: bool = False) -> None:
    content = sb._preview_cache.get(tab.tab_id)
    with contextlib.suppress(NoMatches):
        host = sb.query_one("#sidebar-preview-host", Vertical)
        detail_text = sb.query_one("#sidebar-detail-text", Static)
        if tab.kind == "task":
            host.display = False
            detail_text.display = True
            return
        detail_text.display = False
        host.display = True
        generation = getattr(sb, "_preview_gen", 0) + 1
        sb._preview_gen = generation
        host.remove_children()
        if content is None:
            return
        formatted = tab.tab_id in sb._formatted
        query = tab.search_query if sb._state.search_active else ""
        index = tab.search_match_index

        attempts = [0]

        def mount_later() -> None:
            if generation != getattr(sb, "_preview_gen", 0):
                return
            if host.children and attempts[0] < 20:
                attempts[0] += 1
                host.remove_children()
                sb.call_after_refresh(mount_later)
                return
            sb._rendered_tab_id = tab.tab_id
            host.mount(
                build_preview_widget(
                    content,
                    target=tab.target,
                    formatted=formatted,
                    search_query=query,
                    search_index=index,
                    code_theme=code_theme_for(sb),
                )
            )
            if restore:
                if tab.scroll_y > 0:
                    sb.call_after_refresh(
                        lambda: sb.call_after_refresh(lambda: _restore(sb, tab))
                    )
                else:
                    sc = sb._scroll_widget()
                    if sc is not None and sc.scroll_y != 0:
                        sc.scroll_to(y=0, animate=False)

        sb.call_after_refresh(mount_later)


async def fetch_preview(sb: Any, tab: Any) -> PreviewContent:
    from sake.app.tui.views.sidebar.providers import access_roots_for, load_git_diff
    from sake.app.tui.views.sidebar.security import read_safe_preview

    workspace = sb._workspace_path()
    roots = access_roots_for(sb._runtime())
    if tab.kind == "file":
        result = read_safe_preview(workspace, tab.target, access_roots=roots)
        return PreviewContent(
            "file", tab.title, result.content, result.error, result.truncated
        )
    if tab.kind == "diff":
        diff = await load_git_diff(
            workspace,
            tab.target,
            sb._change_status.get(tab.target, "M"),
            access_roots=roots,
        )
        return PreviewContent("diff", tab.title, diff.content, diff.error)
    if tab.kind == "agent":
        agent = next((a for a in sb._data.agents if a.agent_id == tab.target), None)
        if agent is None:
            return PreviewContent(
                "agent", tab.title, "", f"Agent not available: {tab.target}"
            )
        elapsed = f"{agent.elapsed_s:.1f}s" if agent.elapsed_s is not None else "-"
        text = (
            f"{agent.name}\nRole: {agent.role or '-'}\n"
            f"Status: {agent.status}\nElapsed: {elapsed}\n{agent.detail}"
        )
        return PreviewContent("agent", tab.title, text)
    if tab.kind == "shell":
        shell = next((s for s in sb._data.shells if s.shell_id == tab.target), None)
        if shell is None:
            return PreviewContent(
                "shell", tab.title, "", f"Shell record not available: {tab.target}"
            )
        text = (
            f"$ {shell.command}\nStatus: {shell.status}\n"
            f"Exit: {shell.exit_code}\nDuration: {shell.duration_s}\n\n{shell.output}"
        )
        return PreviewContent("shell", tab.title, text)
    return PreviewContent(tab.kind, tab.title, "", "Unknown preview")


async def load_preview(
    sb: Any, tab: Any, *, preserve_live_scroll: bool = False
) -> None:
    if tab.kind == "task":
        return
    session_id = sb._state.session_id
    session_gen = getattr(sb, "_session_gen", 0)
    content = await fetch_preview(sb, tab)
    if (
        sb._state.session_id != session_id
        or getattr(sb, "_session_gen", 0) != session_gen
    ):
        return
    previous = sb._preview_cache.get(tab.tab_id)
    sb._preview_cache[tab.tab_id] = content
    active = sb.active_tab
    if (
        previous is not None
        and previous.text == content.text
        and previous.error == content.error
        and getattr(sb, "_rendered_tab_id", None) == tab.tab_id
    ):
        return
    if active is not None and active.tab_id == tab.tab_id:
        rendered = getattr(sb, "_rendered_tab_id", None) == tab.tab_id
        sc = sb._scroll_widget() if preserve_live_scroll and rendered else None
        if sc is not None and sc.max_scroll_y > 0:
            tab.scroll_y = float(sc.scroll_y)
        render_cached_preview(sb, tab, restore=True)
        render_hints(sb)


def tab_plain_text(sb: Any, tab: Any) -> str:
    if tab.kind == "task":
        task = _ov.task_by_id(sb, tab.target)
        return task_detail_text(task) if task is not None else ""
    content = sb._preview_cache.get(tab.tab_id)
    return content.text if content else ""


def open_search(sb: Any) -> None:
    tab = sb.active_tab
    if tab is None or sb._state.picker_open:
        return
    sc = sb._scroll_widget()
    tab.pre_search_scroll_y = float(sc.scroll_y) if sc is not None else tab.scroll_y
    tab.search_jumped = False
    sb._state.search_active = True
    with contextlib.suppress(NoMatches):
        box = sb.query_one("#sidebar-search-input", Input)
        box.display = True
        if tab.search_query:
            box.value = tab.search_query
        box.focus()
    render_hints(sb)


def close_search_quiet(sb: Any) -> None:
    sb._state.search_active = False
    with contextlib.suppress(Exception):
        if sb.is_mounted:
            sb.query_one("#sidebar-search-input", Input).display = False


def close_search(sb: Any) -> None:
    tab = sb.active_tab
    scroll = sb._scroll_widget()
    if tab is not None:
        tab.search_query = ""
        tab.search_match_index = 0
        if not tab.search_jumped:
            tab.scroll_y = tab.pre_search_scroll_y
        elif scroll is not None and scroll.scroll_y > 0:
            tab.scroll_y = float(scroll.scroll_y)
    with contextlib.suppress(NoMatches):
        sb.query_one("#sidebar-search-input", Input).clear()
    if tab is not None:
        if tab.kind == "task":
            task = _ov.task_by_id(sb, tab.target)
            if task is not None:
                render_task_detail(sb, task)
            if scroll is not None:
                sb.call_after_refresh(
                    lambda: sb.call_after_refresh(lambda: _restore(sb, tab))
                )
        else:
            render_cached_preview(sb, tab, restore=True)
    sb._hold_focus = True
    _ov.focus_detail(sb)
    close_search_quiet(sb)
    if tab is not None:
        from sake.app.tui.views.sidebar.picker import restore_scroll_deferred

        restore_scroll_deferred(sb, tab)
    render_hints(sb)


def apply_search(sb: Any, value: str) -> None:
    tab = sb.active_tab
    if tab is None:
        return
    tab.search_query = value
    tab.search_match_index = 0
    if tab.kind == "task":
        task = _ov.task_by_id(sb, tab.target)
        if task is not None:
            render_task_detail(sb, task)
    else:
        render_cached_preview(sb, tab)
    render_hints(sb)


def next_match(sb: Any) -> None:
    tab = sb.active_tab
    if tab is None or not tab.search_query:
        return
    text = tab_plain_text(sb, tab)
    matches = find_matches(text, tab.search_query)
    if not matches:
        render_hints(sb)
        return
    tab.search_match_index = (tab.search_match_index + 1) % len(matches)
    if tab.kind == "task":
        task = _ov.task_by_id(sb, tab.target)
        if task is not None:
            render_task_detail(sb, task)
    else:
        render_cached_preview(sb, tab)
    scroll = sb._scroll_widget()
    if scroll is not None:
        width = max(8, (scroll.content_size.width or 40) - 2)
        from sake.app.tui.views.sidebar.picker import display_line

        row = display_line(text, matches[tab.search_match_index], width)
        tab.search_jumped = True
        tab.scroll_y = float(row)

        from sake.app.tui.views.sidebar.picker import scroll_to_row_deferred

        scroll_to_row_deferred(sb, float(row))
    render_hints(sb)


def scroll_percent(sb: Any) -> int:
    scroll = sb._scroll_widget()
    if scroll is None or scroll.max_scroll_y <= 0:
        return 100
    return round(100 * scroll.scroll_y / scroll.max_scroll_y)


def render_hints(sb: Any) -> None:

    with contextlib.suppress(NoMatches):
        hints = sb.query_one("#sidebar-hints", Static)
        if sb._state.picker_open:
            hints.update("Enter 打开 · Esc 取消")
        elif sb._state.search_active:
            tab = sb.active_tab
            running = ""
            if tab is not None and tab.search_query:
                total = len(find_matches(tab_plain_text(sb, tab), tab.search_query))
                current = (tab.search_match_index % total) + 1 if total else 0
                running = f"   {current}/{total}"
            hints.update(f"Esc 退出搜索 · Enter 下一处{running}")
        elif sb.page == "detail":
            tab = sb.active_tab
            fmt = ""
            if (
                tab is not None
                and tab.kind == "file"
                and suffix_of(tab.target) in JSON_SUFFIXES | YAML_SUFFIXES
            ):
                fmt = " · f 格式化"
            hints.update(f"Esc 返回 · / 搜索{fmt}   {scroll_percent(sb)}%")
        elif sb._outer_width() < 36:
            hints.update("Enter 打开 · Esc 返回")
        else:
            hints.update("Enter 打开 · Esc 返回 · ↑↓ 移动")


__all__ = [
    "PreviewContent",
    "apply_search",
    "build_preview_widget",
    "close_search",
    "close_search_quiet",
    "code_theme_for",
    "diff_text",
    "fetch_preview",
    "find_matches",
    "format_json_text",
    "highlighted_text",
    "line_of_offset",
    "load_preview",
    "next_match",
    "open_search",
    "render_cached_preview",
    "render_hints",
    "render_task_detail",
    "scroll_percent",
    "suffix_of",
    "tab_plain_text",
    "task_detail_text",
]
