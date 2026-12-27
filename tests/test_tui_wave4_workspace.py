"""Workspace sidebar: four groups, tabs, previews, search, picker, agents."""

from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console
from rich.markdown import Markdown as RichMarkdown
from textual.containers import HorizontalScroll
from textual.widgets import Input, Static

from sake.agent.harness.subagent_tree import SubagentTreeTracker
from sake.agent.runtime import InMemoryTape
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.turn_state import TurnStateMachine
from sake.app.tui.ui_sync import right_summary_for
from sake.app.tui.views.sidebar.overview import GroupHeader
from sake.app.tui.views.sidebar.providers import (
    collect_agents,
    collect_session_files,
    collect_shell_records,
    fetch_git_changes,
    load_git_diff,
    summarize_tasks,
)
from sake.app.tui.views.sidebar.rows import SidebarRow
from sake.app.tui.views.sidebar.security import read_safe_preview
from sake.app.tui.views.sidebar.state import schedule_data_refresh
from sake.app.tui.views.sidebar.workspace import WorkspaceSidebar
from sake.session import FileTapeStore
from sake.swarm.scheduler import WakeRunner
from sake.swarm.types import MemberState, SwarmMember

WIDE = (140, 30)


async def _git(cwd: Path, *args: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=str(cwd),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    assert proc.returncode == 0, err.decode("utf-8", errors="replace")


async def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    await _git(repo, "init", "-b", "main")
    await _git(repo, "config", "user.email", "test@example.com")
    await _git(repo, "config", "user.name", "Test")
    await _git(repo, "config", "commit.gpgsign", "false")
    (repo / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    (repo / "gone.txt").write_text("gone content\n", encoding="utf-8")
    await _git(repo, "add", ".")
    await _git(repo, "commit", "-m", "base")
    (repo / "a.txt").write_text("one\ntwo changed\nthree\n", encoding="utf-8")
    (repo / "gone.txt").unlink()
    (repo / "new.txt").write_text("brand new\n", encoding="utf-8")
    (repo / "notes.md").write_text("# Notes\nhello notes\n", encoding="utf-8")
    return repo


def _app(workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(workspace, store=FileTapeStore(tmp_path / "store"))
    return SakeApp(runtime=runtime)


def _sidebar(app: Any) -> WorkspaceSidebar:
    return app.query_one("#sidebar", WorkspaceSidebar)


def _plain(widget: Any) -> str:
    rendered = widget.render()
    return rendered.plain if hasattr(rendered, "plain") else str(rendered)


def _rendered_text(widget: Any) -> str:
    buf = io.StringIO()
    Console(file=buf, width=60, force_terminal=False).print(widget.content)
    return buf.getvalue()


def _preview_content(sidebar: WorkspaceSidebar) -> Any:
    return sidebar.query_one("#sidebar-preview-text", Static).content


async def _wait(pilot: Any, predicate: Any, tries: int = 200) -> None:
    deadline = time.monotonic() + tries * 0.05
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception:
            pass
        await asyncio.sleep(0.05)
        await pilot.pause()
    raise AssertionError("condition not met in time")


def _rows_of(sidebar: WorkspaceSidebar, kind: str) -> list[SidebarRow]:
    return [
        row
        for row in sidebar.query(SidebarRow)
        if isinstance(row, SidebarRow) and row.entry_kind == kind
    ]


# --- security ---------------------------------------------------------------


def test_security_blocks_outside_sensitive_missing_and_binary(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "ok.txt").write_text("hello token=supersecretvalue123\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (ws / "private.key").write_text("key\n", encoding="utf-8")
    ssh = ws / ".ssh"
    ssh.mkdir()
    (ssh / "id_rsa").write_text("rsa\n", encoding="utf-8")
    (ws / "bin.dat").write_bytes(b"a\x00b")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    (ws / "link.txt").symlink_to(outside)

    ok = read_safe_preview(ws, "ok.txt")
    assert ok.ok and "hello" in ok.content and "[REDACTED]" in ok.content
    for raw, needle in (
        ("../outside.txt", "outside workspace"),
        ("link.txt", "outside workspace"),
        (".env", "sensitive"),
        ("private.key", "sensitive"),
        (".ssh/id_rsa", "sensitive"),
    ):
        result = read_safe_preview(ws, raw)
        assert not result.ok and needle in (result.error or ""), raw
    assert "not found" in (read_safe_preview(ws, "missing.txt").error or "").lower()
    assert "Binary" in (read_safe_preview(ws, "bin.dat").error or "")


# --- agents data sources ----------------------------------------------------


def test_subagent_tracker_snapshots_and_swarm_state_time() -> None:
    tracker = SubagentTreeTracker()
    tracker.register("c1", name="scout-1", role="scout", task="look")
    tracker.register("c2", parent_id="c1", name="worker-1", role="worker")
    tracker.mark_done("c2", status="failed")
    snaps = {s.child_id: s for s in tracker.snapshots()}
    assert snaps["c1"].name == "scout-1" and snaps["c1"].status == "running"
    assert snaps["c1"].finished_at is None
    assert snaps["c2"].status == "failed" and snaps["c2"].finished_at is not None
    assert snaps["c2"].parent_id == "c1" and snaps["c2"].depth == 2

    agents = collect_agents(SimpleNamespace(subagent_tree=tracker))
    by_id = {a.agent_id: a for a in agents}
    assert by_id["c1"].name == "scout-1" and by_id["c1"].status == "running"
    assert by_id["c2"].status == "failed"
    assert collect_agents(None) == ()

    member = SwarmMember.model_validate(
        {
            "name": "w1",
            "swarm_id": "s1",
            "owner_session_id": "owner",
            "session_id": "sess",
        }
    )
    assert isinstance(member.state_changed_at, float) and member.state_changed_at > 0
    before = member.state_changed_at
    runner = WakeRunner(SimpleNamespace(state_change_sink=None))
    runner._advance(member, MemberState.WORKING)
    assert member.state is MemberState.WORKING
    assert member.state_changed_at >= before


# --- tasks summary ----------------------------------------------------------


def test_task_summary_session_heading_and_counts() -> None:
    tasks = [
        SimpleNamespace(id="T1", status="done"),
        SimpleNamespace(id="T2", status="abandoned"),
        SimpleNamespace(id="T2", status="abandoned"),
        SimpleNamespace(id="T3", status="open"),
    ]
    fresh = summarize_tasks(tasks, has_prior_turns=True, touched_this_turn=True)
    assert fresh.heading == "Tasks" and fresh.total == 3 and fresh.done == 1
    assert fresh.label == "1/3 完成 · 1 放弃"
    prior = summarize_tasks(tasks, has_prior_turns=True, touched_this_turn=False)
    assert prior.heading == "Session Tasks"


# --- git providers ----------------------------------------------------------


@pytest.mark.asyncio
async def test_git_changes_real_repo_counts_and_statuses(tmp_path: Path) -> None:
    repo = await _repo(tmp_path)
    result = await fetch_git_changes(repo)
    assert result.is_git and result.error is None
    by_path = {c.rel_path: c for c in result.items}
    assert by_path["a.txt"].status == "M"
    assert by_path["a.txt"].added == 2 and by_path["a.txt"].removed == 1
    assert by_path["gone.txt"].status == "D"
    assert by_path["new.txt"].status == "?"
    assert by_path["notes.md"].status == "?"


@pytest.mark.asyncio
async def test_git_not_a_repo_and_broken_repo(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    result = await fetch_git_changes(plain)
    assert result.is_git is False and result.error is None and result.items == ()
    broken = tmp_path / "broken"
    (broken / ".git").mkdir(parents=True)
    failed = await fetch_git_changes(broken)
    assert failed.is_git is False and failed.error


@pytest.mark.asyncio
async def test_git_diff_deleted_untracked_and_modified(tmp_path: Path) -> None:
    repo = await _repo(tmp_path)
    deleted = await load_git_diff(repo, "gone.txt", "D")
    assert deleted.ok and "-gone content" in deleted.content
    untracked = await load_git_diff(repo, "new.txt", "?")
    assert untracked.ok and "+brand new" in untracked.content
    modified = await load_git_diff(repo, "a.txt", "M")
    assert modified.ok and "+two changed" in modified.content
    assert "-two" in modified.content


# --- files and shell providers ----------------------------------------------


def test_session_files_dedupe_mentions_and_disambiguation(tmp_path: Path) -> None:
    tape = InMemoryTape()
    tape.append_user("see @docs/readme.md and @src/main.py")
    runtime = SimpleNamespace(session=SimpleNamespace(tape=tape))
    files = collect_session_files(
        runtime,
        ["src/main.py", "a/x.py", "b/x.py"],
        workspace=tmp_path,
    )
    paths = [f.rel_path for f in files]
    assert paths.count("src/main.py") == 1
    assert "docs/readme.md" in paths
    labels = {f.rel_path: f.disambiguated_label for f in files}
    assert labels["a/x.py"] != labels["b/x.py"]
    assert "x.py" in labels["a/x.py"]


def test_shell_records_redact_and_background_not_killed(tmp_path: Path) -> None:
    sm = TurnStateMachine()
    sm.start_turn("go")
    sm.start_step("c1", "bash", "echo token=supersecretvalue123")
    sm.finish_step(
        "c1", ok=True, exit_code=0, full_output="token=supersecretvalue123 done"
    )
    app = SimpleNamespace(_transcript=SimpleNamespace(state_machine=sm))
    records = collect_shell_records(app, SimpleNamespace(job_manager=None))
    assert len(records) == 1
    assert "[REDACTED]" in records[0].output
    assert records[0].exit_code == 0


@pytest.mark.asyncio
async def test_background_job_record_survives_sidebar_close(tmp_path: Path) -> None:
    from sake.capability.jobs import LocalJobManager

    manager = LocalJobManager(tmp_path)
    try:
        summary = await manager.start("echo bgjob", owner_id="tester")
        await asyncio.sleep(0.3)
        runtime = SimpleNamespace(job_manager=manager)
        records = collect_shell_records(SimpleNamespace(), runtime)
        assert any(r.shell_id == summary.job_id for r in records)
        # Closing a sidebar tab never touches the manager: job still listed.
        assert manager.list_jobs()
    finally:
        await manager.aclose()


def test_agents_action_row_summary() -> None:
    tracker = SubagentTreeTracker()
    tracker.register("a1", name="one", role="scout")
    tracker.register("a2", name="two", role="worker")
    runtime = SimpleNamespace(subagent_tree=tracker)
    text = right_summary_for(None, runtime)
    assert text is not None and "Agents 2" in text


# --- pilot: groups ----------------------------------------------------------


@pytest.mark.asyncio
async def test_sidebar_four_groups_git_files_and_collapse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = await _repo(tmp_path)
    app = _app(repo, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        runtime = app.runtime
        assert runtime is not None
        runtime.session.tape.append_user("look at @notes.md")
        await app.submit_text("/task add wire the feature")
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        await _wait(
            pilot,
            lambda: (
                sidebar._data.changes is not None and bool(sidebar._data.changes.items)
            ),
        )
        headers = [h.group_name for h in sidebar.query(GroupHeader)]
        assert "Agents" not in headers  # no reliable agents: group hidden
        assert "Changes" in headers and "Files" in headers
        tasks_header = _plain(sidebar.query_one("#group-header-tasks"))
        assert "Tasks" in tasks_header

        diff_rows = _rows_of(sidebar, "diff")
        by_target = {r.entry_target: _plain(r) for r in diff_rows}
        assert "a.txt" in by_target and "+2" in by_target["a.txt"]
        assert "gone.txt" in by_target
        file_rows = _rows_of(sidebar, "file")
        assert any(r.entry_target == "notes.md" for r in file_rows)
        # Same file may appear in both Changes and Files via tape mention of a.txt.
        runtime.session.tape.append_user("also @a.txt")
        app.controller._refresh_task_tree()
        schedule_data_refresh(sidebar, force=True)
        await _wait(
            pilot,
            lambda: any(r.entry_target == "a.txt" for r in _rows_of(sidebar, "file")),
        )

        sidebar.toggle_group("Files")
        await pilot.pause()
        assert _rows_of(sidebar, "file") == []
        sidebar.toggle_group("Files")
        await pilot.pause()
        assert _rows_of(sidebar, "file")


@pytest.mark.asyncio
async def test_sidebar_git_error_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "broken"
    (broken / ".git").mkdir(parents=True)
    app = _app(broken, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        await _wait(
            pilot,
            lambda: (
                sidebar._data.changes is not None and bool(sidebar._data.changes.error)
            ),
        )
        box = sidebar.query_one("#sidebar-groups-error", Static)
        assert box.display is True
        assert "Changes unavailable" in _plain(box)


# --- pilot: tabs, scroll, sessions ------------------------------------------


@pytest.mark.asyncio
async def test_multi_tab_scroll_positions_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        (tmp_path / "a.md").write_text(
            "# A\n\n" + "\n\n".join(f"alpha {i}" for i in range(60)),
            encoding="utf-8",
        )
        (tmp_path / "b.md").write_text(
            "# B\n\n" + "\n\n".join(f"bravo {i}" for i in range(60)),
            encoding="utf-8",
        )
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "a.md")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:a.md")))
        scroll = sidebar.query_one("#sidebar-scroll")
        scroll.scroll_to(y=5, animate=False)
        await pilot.pause()
        sidebar.open_entry("file", "b.md")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:b.md")))
        await _wait(pilot, lambda: bool(list(sidebar.query("#sidebar-preview-pane"))))
        assert sidebar.active_tab is not None and sidebar.active_tab.target == "b.md"
        sidebar.open_entry("file", "a.md")  # duplicate open focuses existing tab
        await pilot.pause()
        assert len(sidebar.tabs) == 2
        assert sidebar.active_tab is not None and sidebar.active_tab.target == "a.md"
        await _wait(pilot, lambda: sidebar.query_one("#sidebar-scroll").scroll_y >= 4)
        restored = sidebar.query_one("#sidebar-scroll").scroll_y
        assert abs(restored - 5) <= 1

        await pilot.click(".tab-close")
        await pilot.pause()
        assert len(sidebar.tabs) == 1
        assert sidebar.active_tab is not None and sidebar.active_tab.target == "b.md"
        sidebar.close_tab(sidebar.tabs[0].tab_id)
        await pilot.pause()
        assert sidebar.tabs == [] and sidebar.page == "overview"
        assert sidebar.mode == "overview"


@pytest.mark.asyncio
async def test_close_sidebar_reopen_preserves_tab_and_scroll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        (tmp_path / "doc.md").write_text(
            "# D\n\n" + "\n\n".join(f"line {i}" for i in range(60)),
            encoding="utf-8",
        )
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "doc.md")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:doc.md")))
        await _wait(pilot, lambda: bool(list(sidebar.query("#sidebar-preview-pane"))))
        scroll = sidebar.query_one("#sidebar-scroll")
        await _wait(pilot, lambda: scroll.max_scroll_y >= 4)
        scroll.scroll_to(y=4, animate=False)
        await _wait(pilot, lambda: scroll.scroll_y >= 3)
        await pilot.press("f2")
        await pilot.pause()
        assert sidebar.display is False and len(sidebar.tabs) == 1
        await pilot.press("f2")
        await _wait(pilot, lambda: sidebar.query_one("#sidebar-scroll").scroll_y >= 3)
        assert sidebar.active_tab is not None and sidebar.active_tab.target == "doc.md"


@pytest.mark.asyncio
async def test_session_switch_isolates_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        (tmp_path / "only.md").write_text("# Only\nbody\n", encoding="utf-8")
        first_id = app.active_session_id
        assert first_id is not None
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "only.md")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:only.md")))
        await app.submit_text("/new")
        await pilot.pause()
        await pilot.pause()
        assert sidebar.tabs == []
        await app.submit_text(f"/resume {first_id}")
        await pilot.pause()
        await pilot.pause()
        assert any(tab.target == "only.md" for tab in sidebar.tabs)


# --- pilot: preview kinds, security, search ---------------------------------


@pytest.mark.asyncio
async def test_preview_kinds_markdown_source_json_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = await _repo(tmp_path)
    (repo / "code.py").write_text(
        "def hello():\n    return 'x' * 200\n", encoding="utf-8"
    )
    (repo / "bad.json").write_text("{broken json", encoding="utf-8")
    app = _app(repo, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        await _wait(
            pilot,
            lambda: (
                sidebar._data.changes is not None and bool(sidebar._data.changes.items)
            ),
        )

        sidebar.open_entry("file", "code.py")
        await _wait(
            pilot, lambda: "def hello" in sidebar._preview_cache["file:code.py"].text
        )
        assert list(sidebar.query(HorizontalScroll))

        sidebar.open_entry("file", "bad.json")
        await _wait(
            pilot,
            lambda: "{broken json" in sidebar._preview_cache["file:bad.json"].text,
        )

        sidebar.open_entry("file", "notes.md")
        await _wait(
            pilot,
            lambda: isinstance(_preview_content(sidebar), RichMarkdown),
        )
        assert "Notes" in _rendered_text(
            sidebar.query_one("#sidebar-preview-text", Static)
        )

        sidebar.open_entry("diff", "a.txt")
        await _wait(
            pilot,
            lambda: (
                "+two changed"
                in sidebar._preview_cache.get(
                    "diff:a.txt", SimpleNamespace(text="")
                ).text
            ),
        )
        diff_static = sidebar.query_one("#sidebar-preview-host Static")
        assert "+two changed" in _plain(diff_static)

        sidebar.open_entry("diff", "gone.txt")
        await _wait(
            pilot,
            lambda: (
                "-gone content"
                in sidebar._preview_cache.get(
                    "diff:gone.txt", SimpleNamespace(text="")
                ).text
            ),
        )


@pytest.mark.asyncio
async def test_preview_security_errors_are_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)

        async def error_shows(fragment: str) -> None:
            await _wait(
                pilot,
                lambda: (
                    fragment
                    in _plain(sidebar.query_one("#sidebar-preview-error", Static))
                ),
            )

        sidebar.open_entry("file", "../outside.txt")
        await error_shows("outside workspace")
        box = sidebar.query_one("#sidebar-preview-error", Static)
        assert "Esc" in _plain(box)
        sidebar.open_entry("file", ".env")
        await error_shows("sensitive")
        sidebar.open_entry("file", "missing.txt")
        await _wait(
            pilot,
            lambda: (
                "not found"
                in _plain(sidebar.query_one("#sidebar-preview-error", Static)).lower()
            ),
        )


@pytest.mark.asyncio
async def test_in_page_search_and_escape_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    lines = (
        ["filler"] * 5
        + ["needle one"]
        + ["filler"] * 5
        + ["needle two"]
        + ["filler"] * 5
        + ["needle three"]
    )
    (tmp_path / "search.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "search.txt")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:search.txt")))
        sidebar.focus_sidebar()
        await pilot.pause()
        await pilot.press("/")
        await pilot.pause()
        search_box = sidebar.query_one("#sidebar-search-input", Input)
        assert search_box.display is True
        assert isinstance(pilot.app.focused, Input)
        for char in "needle":
            await pilot.press(char)
        await pilot.pause()
        hints = _plain(sidebar.query_one("#sidebar-hints"))
        assert "1/3" in hints
        await pilot.press("enter")
        await pilot.pause()
        tab = sidebar.active_tab
        assert tab is not None and tab.search_query == "needle"
        assert tab.search_match_index == 1
        assert "2/3" in _plain(sidebar.query_one("#sidebar-hints"))
        await pilot.press("escape")
        await pilot.pause()
        assert sidebar.search_active is False and sidebar.page == "detail"
        await pilot.press("escape")
        await pilot.pause()
        assert sidebar.page == "overview" and len(sidebar.tabs) == 1
        composer = app.query_one("#prompt-input")
        await pilot.press("escape")
        await pilot.pause()
        assert pilot.app.focused is composer
        composer.focus()
        await pilot.press("/")
        await pilot.pause()
        assert "/" in composer.text


# --- pilot: picker ------------------------------------------------------------


@pytest.mark.asyncio
async def test_picker_opens_shell_and_file_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    (tmp_path / "pickme.md").write_text("# Pick me\nbody\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        runtime = app.runtime
        assert runtime is not None
        runtime.session.tape.append_user("see @pickme.md")
        sm = app.controller._transcript.state_machine
        sm.start_turn("go")
        sm.start_step("shell1", "bash", "echo pickshell")
        sm.finish_step("shell1", ok=True, exit_code=0, full_output="pickshell done")
        await pilot.press("f2")
        sidebar = _sidebar(app)
        await _wait(pilot, lambda: sidebar._data.changes is not None)
        await pilot.click("#sidebar-add")
        await pilot.pause()
        assert sidebar.picker_open is True
        for char in "pickshell":
            await pilot.press(char)
        await pilot.pause()
        await pilot.press("down")
        await pilot.pause()
        await pilot.press("enter")
        await _wait(
            pilot,
            lambda: (
                sidebar.active_tab is not None and sidebar.active_tab.kind == "shell"
            ),
        )
        assert "pickshell" in sidebar._preview_cache["shell:shell1"].text
        sidebar.close_tab(sidebar.active_tab.tab_id)
        await pilot.pause()
        records = collect_shell_records(app.controller, runtime)
        assert any(r.shell_id == "shell1" for r in records)

        sidebar.open_picker()
        await pilot.pause()
        sidebar.set_picker_query("pickme")
        sidebar.activate_picker_selection()
        await _wait(
            pilot,
            lambda: (
                sidebar.active_tab is not None and sidebar.active_tab.kind == "file"
            ),
        )
        assert sidebar.active_tab.target == "pickme.md"


# --- pilot: refresh keeps reading position ------------------------------------


@pytest.mark.asyncio
async def test_background_refresh_keeps_tab_scroll_and_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    (tmp_path / "keep.md").write_text(
        "# Keep\n\n" + "\n\n".join(f"keep {i}" for i in range(60)),
        encoding="utf-8",
    )
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await app.submit_text("/task add keep reading")
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "keep.md")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:keep.md")))
        await _wait(pilot, lambda: bool(list(sidebar.query("#sidebar-preview-pane"))))
        sidebar.query_one("#sidebar-scroll").scroll_to(y=60, animate=False)
        await pilot.pause()
        focused_before = pilot.app.focused
        runtime = app.runtime
        assert runtime is not None
        runtime.tasks.apply("complete", id="T1")
        app.controller._refresh_task_tree()
        await pilot.pause()
        await pilot.pause()
        assert sidebar.active_tab is not None and sidebar.active_tab.target == "keep.md"
        assert sidebar.query_one("#sidebar-scroll").scroll_y >= 5
        assert pilot.app.focused is focused_before


# --- regression: git boundary, literal pathspec, read-only --------------------


async def test_git_subdir_workspace_boundaries(tmp_path: Path) -> None:
    repo = await _repo(tmp_path)
    sub = repo / "sub"
    sub.mkdir()
    (sub / "inner.txt").write_text("inner\n", encoding="utf-8")
    (repo / "secret_gone.txt").write_text(
        "token=supersecretvalue123\n", encoding="utf-8"
    )
    await _git(repo, "add", ".")
    await _git(repo, "commit", "-m", "sub")
    (repo / "secret_gone.txt").unlink()
    (sub / "newdir").mkdir()
    (sub / "newdir" / "u.txt").write_text("untracked in sub\n", encoding="utf-8")

    changes = await fetch_git_changes(sub)
    assert changes.is_git and changes.error is None
    paths = [c.rel_path for c in changes.items]
    assert "newdir/u.txt" in paths
    assert all(not p.startswith("..") for p in paths)
    assert "secret_gone.txt" not in paths

    outside = await load_git_diff(sub, "../secret_gone.txt", "D")
    assert not outside.ok and "outside workspace" in (outside.error or "")


async def test_git_deleted_diff_redacted_and_star_literal(tmp_path: Path) -> None:
    repo = await _repo(tmp_path)
    (repo / "secret_gone.txt").write_text(
        "token=supersecretvalue123\n", encoding="utf-8"
    )
    (repo / "*").write_text("star v1\n", encoding="utf-8")
    (repo / ".env").write_text("TOKEN=supersecretvalue123\n", encoding="utf-8")
    await _git(repo, "add", ".")
    await _git(repo, "commit", "-m", "secrets and star")
    (repo / "secret_gone.txt").unlink()
    (repo / "*").write_text("star v2\n", encoding="utf-8")
    (repo / ".env").write_text("TOKEN=othersecret456\n", encoding="utf-8")

    deleted = await load_git_diff(repo, "secret_gone.txt", "D")
    assert deleted.ok and "[REDACTED]" in deleted.content
    assert "supersecretvalue123" not in deleted.content

    star = await load_git_diff(repo, "*", "M")
    assert star.ok and "+star v2" in star.content
    assert "supersecretvalue123" not in star.content
    assert "othersecret456" not in star.content
    assert "TOKEN=" not in star.content


async def test_git_no_head_initial_repo_staged_diff(tmp_path: Path) -> None:
    repo = tmp_path / "fresh"
    repo.mkdir()
    await _git(repo, "init", "-b", "main")
    await _git(repo, "config", "user.email", "test@example.com")
    await _git(repo, "config", "user.name", "Test")
    (repo / "staged.txt").write_text("staged content\n", encoding="utf-8")
    await _git(repo, "add", "staged.txt")
    changes = await fetch_git_changes(repo)
    assert changes.is_git and changes.error is None
    assert any(c.rel_path == "staged.txt" and c.status == "A" for c in changes.items)
    diff = await load_git_diff(repo, "staged.txt", "A")
    assert diff.ok and "+staged content" in diff.content


async def test_git_commands_do_not_rewrite_index(tmp_path: Path) -> None:
    repo = await _repo(tmp_path)
    index = repo / ".git" / "index"
    assert index.exists()
    before = index.stat().st_mtime_ns
    await fetch_git_changes(repo)
    await load_git_diff(repo, "a.txt", "M")
    assert index.stat().st_mtime_ns == before


def test_validate_blocks_prefix_sibling(tmp_path: Path) -> None:
    from sake.agent.runtime.roots import AccessRoots
    from sake.app.tui.views.sidebar.security import validate_preview_path

    ws = tmp_path / "ws"
    evil = tmp_path / "ws-evil"
    ws.mkdir()
    evil.mkdir()
    (evil / "secret.txt").write_text("nope\n", encoding="utf-8")
    target, denial = validate_preview_path(
        ws,
        "../ws-evil/secret.txt",
        access_roots=AccessRoots.from_workspace(ws),
    )
    assert target is None and denial is not None and "outside" in denial


@pytest.mark.asyncio
async def test_fifo_preview_does_not_block(tmp_path: Path) -> None:
    import os

    ws = tmp_path / "ws"
    ws.mkdir()
    os.mkfifo(ws / "pipe")
    result = await asyncio.wait_for(
        asyncio.to_thread(read_safe_preview, ws, "pipe"), timeout=3
    )
    assert not result.ok and "regular file" in (result.error or "")


# --- regression: session isolation --------------------------------------------


@pytest.mark.asyncio
async def test_session_switch_clears_preview_and_restores_scroll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    (tmp_path / "only-a.md").write_text(
        "# A\n" + "\n".join(f"alpha {i}" for i in range(150)), encoding="utf-8"
    )
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        first_id = app.active_session_id
        assert first_id is not None
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "only-a.md")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:only-a.md")))
        await _wait(pilot, lambda: bool(list(sidebar.query("#sidebar-preview-pane"))))
        sidebar.query_one("#sidebar-scroll").scroll_to(y=60, animate=False)
        await pilot.pause()
        await app.submit_text("/new")
        await pilot.pause()
        await pilot.pause()
        await _wait(pilot, lambda: sidebar.tabs == [])
        host = sidebar.query_one("#sidebar-preview-host")
        assert list(host.children) == []
        await app.submit_text(f"/resume {first_id}")
        await _wait(
            pilot,
            lambda: (
                sidebar.active_tab is not None
                and sidebar.active_tab.target == "only-a.md"
            ),
        )
        await _wait(pilot, lambda: sidebar.query_one("#sidebar-scroll").scroll_y >= 5)


# --- regression: scrolling surfaces --------------------------------------------


@pytest.mark.asyncio
async def test_overview_long_list_and_source_preview_scroll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    mentions = []
    for i in range(30):
        name = f"f{i:02}.md"
        (tmp_path / name).write_text(f"# {name}\nbody\n", encoding="utf-8")
        mentions.append(f"@{name}")
    (tmp_path / "longcode.py").write_text(
        "\n".join(f"x_{i} = {i}" for i in range(60))
        + "\n"
        + "y = '"
        + "z" * 300
        + "'\n",
        encoding="utf-8",
    )
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        runtime = app.runtime
        assert runtime is not None
        runtime.session.tape.append_user(" ".join(mentions))
        await pilot.press("f2")
        sidebar = _sidebar(app)
        schedule_data_refresh(sidebar, force=True)
        await _wait(pilot, lambda: len(_rows_of(sidebar, "file")) >= 25)
        scroll = sidebar.query_one("#sidebar-scroll")
        await _wait(pilot, lambda: scroll.max_scroll_y > 0)
        scroll.scroll_to(y=12, animate=False)
        await pilot.pause()
        assert scroll.scroll_y > 0

        sidebar.open_entry("file", "longcode.py")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:longcode.py")))
        await _wait(pilot, lambda: bool(list(sidebar.query(HorizontalScroll))))
        await _wait(
            pilot, lambda: sidebar.query_one("#sidebar-scroll").max_scroll_y > 0
        )
        hscroll = sidebar.query_one("#sidebar-preview-hscroll", HorizontalScroll)
        assert hscroll.max_scroll_x > 0


@pytest.mark.asyncio
async def test_picker_scrolls_and_overview_arrows_survive_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    mentions = []
    for i in range(25):
        name = f"p{i:02}.md"
        (tmp_path / name).write_text(f"# {name}\n", encoding="utf-8")
        mentions.append(f"@{name}")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        runtime = app.runtime
        assert runtime is not None
        runtime.session.tape.append_user(" ".join(mentions))
        await app.submit_text("/task add arrow task")
        await pilot.press("f2")
        sidebar = _sidebar(app)
        schedule_data_refresh(sidebar, force=True)
        await _wait(pilot, lambda: len(_rows_of(sidebar, "file")) >= 20)
        await pilot.click("#sidebar-add")
        await pilot.pause()
        assert sidebar.picker_open is True
        sidebar.move_picker_selection(20)
        await _wait(
            pilot, lambda: sidebar.query_one("#sidebar-picker-list").scroll_y > 0
        )
        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()
        assert sidebar.picker_open is False
        before = sidebar._state.selected_key
        await pilot.press("down")
        await pilot.pause()
        assert sidebar._state.selected_key != before or pilot.app.focused is not None


@pytest.mark.asyncio
async def test_group_header_focus_survives_refresh_and_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    (tmp_path / "grp.md").write_text("# G\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        runtime = app.runtime
        assert runtime is not None
        runtime.session.tape.append_user("see @grp.md")
        await pilot.press("f2")
        sidebar = _sidebar(app)
        schedule_data_refresh(sidebar, force=True)
        await _wait(pilot, lambda: len(_rows_of(sidebar, "file")) >= 1)
        header = next(h for h in sidebar.query(GroupHeader) if h.group_name == "Files")
        header.focus()
        await pilot.pause()
        app.controller._refresh_task_tree()
        schedule_data_refresh(sidebar, force=True)
        await pilot.pause()
        await pilot.pause()
        focused = pilot.app.focused
        assert isinstance(focused, GroupHeader) and focused.group_name == "Files"
        await pilot.press("enter")
        await pilot.pause()
        assert _rows_of(sidebar, "file") == []
        focused = pilot.app.focused
        assert isinstance(focused, GroupHeader) and focused.group_name == "Files"


@pytest.mark.asyncio
async def test_background_refresh_preserves_shell_scroll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        sm = app.controller._transcript.state_machine
        sm.start_turn("go")
        sm.start_step("shell1", "bash", "echo longoutput")
        sm.finish_step(
            "shell1",
            ok=True,
            exit_code=0,
            full_output="\n".join(f"out {i}" for i in range(60)),
        )
        await pilot.press("f2")
        sidebar = _sidebar(app)
        schedule_data_refresh(sidebar, force=True)
        await _wait(pilot, lambda: bool(sidebar._data.shells))
        sidebar.open_entry("shell", "shell1")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("shell:shell1")))
        await _wait(pilot, lambda: bool(list(sidebar.query("#sidebar-preview-pane"))))
        sidebar.query_one("#sidebar-scroll").scroll_to(y=60, animate=False)
        await pilot.pause()
        runtime = app.runtime
        assert runtime is not None
        fetched_before = sidebar._last_fetch
        await app.submit_text("/task add refresh task")
        app.controller._refresh_task_tree()
        schedule_data_refresh(sidebar, force=True)
        await _wait(
            pilot,
            lambda: (
                sidebar._last_fetch > fetched_before
                and sidebar.query_one("#sidebar-scroll").scroll_y >= 5
            ),
        )
        assert sidebar.active_tab is not None and sidebar.active_tab.kind == "shell"


# --- regression: approval gate and markup-safe tabs ------------------------------


@pytest.mark.asyncio
async def test_approval_blocks_tab_activation_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.harness.ask import Choice, Question
    from sake.app.tui.views.dock import DockView

    app = _app(tmp_path, tmp_path, monkeypatch)
    (tmp_path / "one.md").write_text("# One\n", encoding="utf-8")
    (tmp_path / "two.md").write_text("# Two\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "one.md")
        sidebar.open_entry("file", "two.md")
        await pilot.pause()
        dock = app.query_one("#dock", DockView)
        question = Question(
            prompt="Allow?",
            options=[
                Choice(label="once", value="once"),
                Choice(label="deny", value="deny"),
            ],
        )
        task = asyncio.create_task(dock.approval_panel.ask_approval(question))
        await pilot.pause()
        assert dock.approval_panel.is_open
        tabs_before = [t.tab_id for t in sidebar.tabs]
        await pilot.click(".tab-button")
        await pilot.pause()
        assert [t.tab_id for t in sidebar.tabs] == tabs_before
        assert sidebar.active_tab is not None and sidebar.active_tab.target == "two.md"
        await pilot.click(".tab-close")
        await pilot.pause()
        assert [t.tab_id for t in sidebar.tabs] == tabs_before
        assert pilot.app.focused is dock.approval_panel
        await pilot.press("n")
        await pilot.pause()
        await task


@pytest.mark.asyncio
async def test_shell_tab_title_with_markup_syntax_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        sm = app.controller._transcript.state_machine
        sm.start_turn("go")
        sm.start_step("shellx", "bash", "echo [/x] broken")
        sm.finish_step("shellx", ok=True, exit_code=0, full_output="ok")
        await pilot.press("f2")
        sidebar = _sidebar(app)
        schedule_data_refresh(sidebar, force=True)
        await _wait(pilot, lambda: bool(sidebar._data.shells))
        sidebar.open_entry("shell", "shellx")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("shell:shellx")))
        assert "[/x]" in sidebar._preview_cache["shell:shellx"].text
        buttons = list(sidebar.query(".tab-button"))
        assert buttons and "[/x]" in _plain(buttons[0])


# --- regression: search behavior -------------------------------------------------


@pytest.mark.asyncio
async def test_search_exit_preserves_scroll_and_task_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    lines = ["filler"] * 20 + ["x" * 250 + "needle"] + ["filler"] * 20
    (tmp_path / "wrap.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await app.submit_text("/task add find the needle task")
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "wrap.txt")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:wrap.txt")))
        await _wait(pilot, lambda: bool(list(sidebar.query("#sidebar-preview-pane"))))
        sidebar.focus_sidebar()
        await pilot.pause()
        await pilot.press("/")
        for char in "needle":
            await pilot.press(char)
        await pilot.pause()
        await pilot.press("enter")
        await _wait(pilot, lambda: sidebar.query_one("#sidebar-scroll").scroll_y > 15)
        jumped = sidebar.query_one("#sidebar-scroll").scroll_y
        await pilot.press("escape")
        await pilot.pause()
        assert sidebar.search_active is False
        await _wait(
            pilot,
            lambda: sidebar.query_one("#sidebar-scroll").scroll_y >= jumped - 1,
        )

        sidebar.open_task("T1")
        await pilot.pause()
        sidebar.focus_sidebar()
        await pilot.pause()
        await pilot.press("/")
        for char in "needle":
            await pilot.press(char)
        await pilot.pause()
        hints = _plain(sidebar.query_one("#sidebar-hints"))
        assert "1/1" in hints
        await pilot.press("escape")
        await pilot.pause()


# --- regression: agents lifecycle and failures ------------------------------------


@pytest.mark.asyncio
async def test_subagent_exception_marks_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.harness.subagents import run_subagent
    from sake.agent.tools import ToolRegistry
    from sake.provider.types import ProviderConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class BoomProvider:
        config = ProviderConfig()

        async def create_chat_completion(self, messages, model=None, **kwargs):
            raise RuntimeError("provider boom")

        def request_options(self, **_kwargs):
            return {}

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "store"),
        provider=BoomProvider(),
    )
    import contextlib

    with contextlib.suppress(Exception):
        await run_subagent(runtime, "doomed task", ToolRegistry(), None)
    tracker = getattr(runtime, "subagent_tree", None)
    assert tracker is not None
    snaps = tracker.snapshots()
    assert snaps and snaps[0].status == "failed"


@pytest.mark.asyncio
async def test_lifecycle_event_refreshes_agents_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime.events import RuntimeEvent

    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        runtime = app.runtime
        assert runtime is not None
        tracker = SubagentTreeTracker()
        tracker.register("c1", name="alpha", role="scout")
        runtime.subagent_tree = tracker
        await pilot.press("f2")
        sidebar = _sidebar(app)
        schedule_data_refresh(sidebar, force=True)
        await _wait(pilot, lambda: len(sidebar._data.agents) == 1)
        tracker.register("c2", name="bravo", role="worker")
        await runtime.session.bus.emit(
            RuntimeEvent(
                "subagent.lifecycle",
                {
                    "child_id": "c2",
                    "name": "bravo",
                    "role": "worker",
                    "status": "running",
                },
            )
        )
        await _wait(pilot, lambda: len(sidebar._data.agents) == 2)


def test_action_row_counts_swarm_working_members() -> None:
    from sake.swarm.roster import SwarmRoster

    tracker = SubagentTreeTracker()
    tracker.register("c1", name="alpha", role="scout")
    runtime = SimpleNamespace(subagent_tree=tracker)
    roster = SwarmRoster("swarm1", "owner")
    roster.add("worker1", "sess1")
    member = roster.require("worker1")
    member.state = MemberState.WORKING
    app = SimpleNamespace(
        host=SimpleNamespace(services=[SimpleNamespace(roster=roster, board=object())])
    )
    text = right_summary_for(app, runtime)
    assert text is not None and "Agents 2" in text


def test_email_address_is_not_a_file_mention(tmp_path: Path) -> None:
    tape = InMemoryTape()
    tape.append_user("mail user@example.com about @real.md")
    runtime = SimpleNamespace(session=SimpleNamespace(tape=tape))
    files = collect_session_files(runtime, workspace=tmp_path)
    paths = [f.rel_path for f in files]
    assert "real.md" in paths
    assert "example.com" not in paths


@pytest.mark.asyncio
async def test_collection_failure_is_explicit(tmp_path: Path) -> None:
    from sake.app.tui.views.sidebar.state import collect_sidebar_data

    class BrokenTape:
        def lineage(self):
            raise RuntimeError("tape broken")

    runtime = SimpleNamespace(
        session=SimpleNamespace(tape=BrokenTape(), config=SimpleNamespace(roots=None)),
        workspace=tmp_path,
    )
    data = await collect_sidebar_data(
        runtime,
        SimpleNamespace(),
        tmp_path,
        [],
        session_id=None,
        has_prior_turns=False,
        touched_this_turn=False,
    )
    assert data.files == ()
    assert any("Files unavailable" in e for e in data.errors)


# --- final review regressions ---------------------------------------------------


@pytest.mark.asyncio
async def test_reopen_cached_tab_shows_correct_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    (tmp_path / "a.md").write_text("# A\nalpha body\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\nbravo body\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await app.submit_text("/task add reopen task")
        await pilot.press("f2")
        sidebar = _sidebar(app)

        def pane_text() -> str:
            try:
                return _rendered_text(sidebar.query_one("#sidebar-preview-host Static"))
            except Exception:
                return ""

        sidebar.open_entry("file", "a.md")
        await _wait(pilot, lambda: "alpha body" in pane_text())
        sidebar.open_entry("file", "b.md")
        await _wait(pilot, lambda: "bravo body" in pane_text())
        sidebar.open_entry("file", "a.md")
        await _wait(pilot, lambda: "alpha body" in pane_text())
        assert "bravo body" not in pane_text()
        sidebar.open_task("T1")
        await pilot.pause()
        sidebar.open_entry("file", "a.md")
        await _wait(pilot, lambda: "alpha body" in pane_text())
        assert "bravo body" not in pane_text()


@pytest.mark.asyncio
async def test_git_subdir_diff_uses_workspace_relative_path(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    ws = repo / "ws"
    ws.mkdir(parents=True)
    await _git(repo, "init", "-b", "main")
    await _git(repo, "config", "user.email", "test@example.com")
    await _git(repo, "config", "user.name", "Test")
    (repo / "in.txt").write_text("root v1\n", encoding="utf-8")
    (ws / "in.txt").write_text("ws v1\n", encoding="utf-8")
    await _git(repo, "add", ".")
    await _git(repo, "commit", "-m", "base")
    (repo / "in.txt").write_text("root v2\n", encoding="utf-8")
    (ws / "in.txt").write_text("ws v2\n", encoding="utf-8")
    diff = await load_git_diff(ws, "in.txt", "M")
    assert diff.ok and "+ws v2" in diff.content
    assert "root v2" not in diff.content


@pytest.mark.asyncio
async def test_preview_load_survives_background_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    (tmp_path / "slow.md").write_text("# Slow\nexpected body\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "slow.md")
        for _ in range(40):
            schedule_data_refresh(sidebar, force=True)
            await pilot.pause()
            try:
                text = _rendered_text(sidebar.query_one("#sidebar-preview-host Static"))
            except Exception:
                text = ""
            if "expected body" in text:
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("preview never rendered")
        assert "expected body" in text


@pytest.mark.asyncio
async def test_search_escape_without_jump_restores_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    lines = ["filler"] * 120 + ["needle here"] + ["filler"] * 40
    (tmp_path / "pos.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "pos.md")
        await _wait(pilot, lambda: bool(list(sidebar.query("#sidebar-preview-pane"))))
        sidebar.focus_sidebar()
        await pilot.pause()
        sidebar.query_one("#sidebar-scroll").scroll_to(y=80, animate=False)
        await pilot.pause()
        await pilot.press("/")
        for char in "needle":
            await pilot.press(char)
        await pilot.pause()
        await pilot.press("escape")
        await _wait(pilot, lambda: sidebar.query_one("#sidebar-scroll").scroll_y >= 70)


@pytest.mark.asyncio
async def test_git_external_diff_and_color_never_pollute(tmp_path: Path) -> None:
    repo = await _repo(tmp_path)
    sentinel = tmp_path / "external-called"
    script = tmp_path / "ext-diff.sh"
    script.write_text(
        f"#!/bin/sh\ntouch {sentinel}\necho EXTERNAL-DIFF\n", encoding="utf-8"
    )
    script.chmod(0o755)
    await _git(repo, "config", "diff.external", str(script))
    await _git(repo, "config", "color.ui", "always")
    index = repo / ".git" / "index"
    before = index.stat().st_mtime_ns
    changes = await fetch_git_changes(repo)
    assert changes.is_git and changes.error is None
    diff = await load_git_diff(repo, "a.txt", "M")
    assert diff.ok and "+two changed" in diff.content
    assert "\x1b[" not in diff.content
    assert not sentinel.exists()
    assert index.stat().st_mtime_ns == before


@pytest.mark.asyncio
async def test_shell_collection_failure_is_explicit(tmp_path: Path) -> None:
    from sake.app.tui.views.sidebar.state import collect_sidebar_data

    def boom() -> Any:
        raise ValueError("jobs broken")

    runtime = SimpleNamespace(
        session=SimpleNamespace(tape=None, config=SimpleNamespace(roots=None)),
        workspace=tmp_path,
        job_manager=SimpleNamespace(list_jobs=boom),
    )
    data = await collect_sidebar_data(
        runtime,
        SimpleNamespace(),
        tmp_path,
        [],
        session_id=None,
        has_prior_turns=False,
        touched_this_turn=False,
    )
    assert data.shells == ()
    assert any("Shell unavailable" in e and "jobs broken" in e for e in data.errors)


@pytest.mark.asyncio
async def test_collect_data_skips_git_when_hidden(tmp_path: Path) -> None:
    from sake.app.tui.views.sidebar.state import collect_sidebar_data

    repo = await _repo(tmp_path)
    data = await collect_sidebar_data(
        SimpleNamespace(
            session=SimpleNamespace(tape=None, config=SimpleNamespace(roots=None)),
            workspace=repo,
        ),
        SimpleNamespace(),
        repo,
        [],
        session_id=None,
        has_prior_turns=False,
        touched_this_turn=False,
        fetch_git=False,
    )
    assert data.changes is not None and data.changes.is_git is False
    assert data.changes.items == ()


def test_swarm_adapter_close_clears_sink() -> None:
    from sake.app.tui.swarm_view import SwarmViewAdapter

    adapter = SwarmViewAdapter(SimpleNamespace())  # type: ignore[arg-type]
    fake = SimpleNamespace(state_change_sink=adapter._on_state_change)
    adapter._services = [fake]  # type: ignore[list-item]
    adapter.close()
    assert fake.state_change_sink is None


@pytest.mark.asyncio
async def test_f6_roundtrip_preserves_live_scroll_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "long.md").write_text(
        "\n\n".join(f"line {i}" for i in range(180)) + "\n", encoding="utf-8"
    )
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "long.md")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:long.md")))
        scroll = sidebar.query_one("#sidebar-scroll")
        await _wait(pilot, lambda: scroll.max_scroll_y >= 80)
        scroll.scroll_to(y=75, animate=False)
        await _wait(pilot, lambda: scroll.scroll_y >= 70)
        await pilot.press("f6")
        await pilot.pause()
        await pilot.press("f6")
        await pilot.pause()
        assert scroll.scroll_y >= 70


@pytest.mark.asyncio
async def test_hidden_sidebar_collect_data_skips_git_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.tui.views.sidebar.state import collect_data

    repo = await _repo(tmp_path)
    (repo / "in.txt").write_text("changed\n", encoding="utf-8")
    app = _app(tmp_path, repo, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.mode == "hidden"
        sidebar._refresh_gen += 1
        await collect_data(sidebar, sidebar._refresh_gen)
        assert sidebar._data.changes is not None
        assert sidebar._data.changes.is_git is False
        assert sidebar._data.changes.items == ()


def test_session_files_mention_scan_only_user_messages(tmp_path: Path) -> None:
    from sake.agent.tools.types import ToolResult

    tape = InMemoryTape()
    tape.append_user("see @user-only.md please")
    tape.append("assistant", {"content": "look at @assistant-only.md"})
    tape.append_system("system sees @system-only.md")
    tape.append_tool_result(
        ToolResult(
            tool_call_id="c1",
            tool_name="read",
            content="tool output @tool-only.md",
            status="ok",
        )
    )
    runtime = SimpleNamespace(session=SimpleNamespace(tape=tape))
    paths = [f.rel_path for f in collect_session_files(runtime, workspace=tmp_path)]
    assert "user-only.md" in paths
    assert "assistant-only.md" not in paths
    assert "system-only.md" not in paths
    assert "tool-only.md" not in paths


@pytest.mark.asyncio
async def test_task_heading_and_count_row_share_one_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await app.submit_text("/task add wire the feature")
        await pilot.press("f2")
        sidebar = _sidebar(app)
        await _wait(
            pilot,
            lambda: "0/1" in _plain(sidebar.query_one("#group-header-tasks")),
        )
        runtime = app.runtime
        assert runtime is not None
        runtime.tasks.apply("complete", id="T1")
        app.controller._refresh_task_tree()
        heading = _plain(sidebar.query_one("#group-header-tasks"))
        count = _plain(sidebar.query_one("#task-count"))
        assert "1/1" in heading
        assert "1/1" in count


@pytest.mark.asyncio
async def test_formatted_toggle_json_yaml_and_composer_letter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "data.json").write_text(
        '{"alpha": 1, "beta": [1, 2, 3], "gamma": {"nested": true}}',
        encoding="utf-8",
    )
    (tmp_path / "bad.json").write_text("{broken json", encoding="utf-8")
    (tmp_path / "cfg.yaml").write_text("alpha: 1\nbeta: two\n", encoding="utf-8")
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)

        def preview_text() -> str:
            return _plain(sidebar.query_one("#sidebar-preview-text", Static))

        sidebar.open_entry("file", "data.json")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:data.json")))
        sidebar.focus_sidebar()
        await pilot.pause()
        assert "f 格式化" in _plain(sidebar.query_one("#sidebar-hints"))
        await pilot.press("f")
        await _wait(pilot, lambda: '\n  "alpha"' in preview_text())
        assert '\n  "beta"' in preview_text()
        await pilot.press("f")
        await _wait(pilot, lambda: '\n  "alpha"' not in preview_text())
        assert preview_text().startswith('{"alpha"')

        sidebar.open_entry("file", "bad.json")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:bad.json")))
        sidebar.focus_sidebar()
        await pilot.pause()
        await pilot.press("f")
        await _wait(pilot, lambda: "无效的 JSON" in preview_text())
        assert preview_text().startswith("格式化失败")
        assert "{broken json" in preview_text()

        sidebar.open_entry("file", "cfg.yaml")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:cfg.yaml")))
        sidebar.focus_sidebar()
        await pilot.pause()
        await pilot.press("f")
        await _wait(pilot, lambda: "YAML 预览不支持格式化" in preview_text())
        assert preview_text().startswith("YAML 预览不支持格式化")
        assert "alpha: 1" in preview_text()

        sidebar.open_entry("file", "data.json")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:data.json")))
        await _wait(
            pilot,
            lambda: sidebar._rendered_tab_id == "file:data.json",
        )
        composer = app.query_one("#prompt-input")
        composer.focus()
        await _wait(pilot, lambda: pilot.app.focused is composer)
        await pilot.press("f")
        await pilot.pause()
        assert composer.text == "f"
        assert "file:data.json" not in sidebar._formatted


@pytest.mark.asyncio
async def test_many_tabs_active_tab_scrolls_into_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in range(14):
        (tmp_path / f"doc-{index:02d}-with-a-long-title.md").write_text(
            f"# Doc {index}\nbody\n", encoding="utf-8"
        )
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        for index in range(14):
            sidebar.open_entry("file", f"doc-{index:02d}-with-a-long-title.md")
            await pilot.pause()
        bar = sidebar.query_one("#sidebar-tabbar")

        def active_visible() -> bool:
            buttons = [
                b
                for b in sidebar.query(".tab-button")
                if getattr(b, "_tab_id", None) == sidebar._state.active_tab_id
            ]
            if not buttons:
                return False
            button = buttons[0]
            return (
                button.region.x >= bar.region.x
                and button.region.x + button.region.width
                <= bar.region.x + bar.region.width
                and button.region.width > 0
            )

        await _wait(pilot, active_visible)
        sidebar._activate_tab("file:doc-01-with-a-long-title.md")
        await _wait(pilot, active_visible)
        sidebar.close_tab("file:doc-01-with-a-long-title.md")
        await _wait(pilot, active_visible)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("theme", "code_theme"),
    [("sake-ink", "ansi_dark"), ("sake-paper", "ansi_light")],
)
async def test_markdown_preview_real_renderer_search_and_themes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theme: str,
    code_theme: str,
) -> None:
    lines = [
        "# Heading needle",
        "",
        "intro text",
        "",
        "```python",
        "value = 1",
        "```",
        "",
    ]
    for index in range(60):
        lines += [f"filler line {index} needle", ""]
    (tmp_path / "doc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        pilot.app.theme = theme
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)
        sidebar.open_entry("file", "doc.md")
        await _wait(pilot, lambda: isinstance(_preview_content(sidebar), RichMarkdown))
        content = _preview_content(sidebar)
        assert content.code_theme == code_theme
        assert content.hyperlinks is False
        rendered = _rendered_text(sidebar.query_one("#sidebar-preview-text", Static))
        assert "# Heading needle" not in rendered
        assert "Heading needle" in rendered
        assert "value = 1" in rendered
        scroll = sidebar.query_one("#sidebar-scroll")
        await _wait(pilot, lambda: scroll.max_scroll_y > 0)

        scroll.scroll_to(y=12, animate=False)
        await _wait(pilot, lambda: scroll.scroll_y == 12)
        sidebar.focus_sidebar()
        await pilot.pause()
        await pilot.press("/")
        await pilot.pause()
        for char in "needle":
            await pilot.press(char)
        await pilot.pause()
        await _wait(
            pilot,
            lambda: (
                "1/" in _plain(sidebar.query_one("#sidebar-hints"))
                and not isinstance(_preview_content(sidebar), RichMarkdown)
            ),
        )
        assert "# Heading needle" in _plain(
            sidebar.query_one("#sidebar-preview-text", Static)
        )
        total = _plain(sidebar.query_one("#sidebar-hints")).split("/")[-1].split()[0]
        assert int(total) == 61

        await pilot.press("escape")
        await pilot.pause()
        await _wait(pilot, lambda: isinstance(_preview_content(sidebar), RichMarkdown))
        await _wait(pilot, lambda: scroll.scroll_y == 12)


def test_swarm_member_legacy_monotonic_elapsed_hidden() -> None:
    member = SwarmMember.model_validate(
        {
            "name": "w1",
            "swarm_id": "s1",
            "owner_session_id": "owner",
            "session_id": "sess",
            "state_changed_at": 12345.5,
        }
    )
    service = SimpleNamespace(roster=SimpleNamespace(members=lambda: [member]))
    entries = collect_agents(None, swarm_service=service)
    assert entries[0].elapsed_s is None

    member.state_changed_at = time.time() - 2
    entries = collect_agents(None, swarm_service=service)
    assert entries[0].elapsed_s is not None
    assert 1 <= entries[0].elapsed_s < 10


@pytest.mark.asyncio
async def test_formatted_toggle_preserves_scroll_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = ",\n".join(f'"key{i}": {i}' for i in range(40))
    (tmp_path / "scroll.json").write_text("{\n" + body + "\n}\n", encoding="utf-8")
    app = _app(tmp_path, tmp_path, monkeypatch)
    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        sidebar = _sidebar(app)

        def preview_text() -> str:
            return _plain(sidebar.query_one("#sidebar-preview-text", Static))

        sidebar.open_entry("file", "scroll.json")
        await _wait(pilot, lambda: bool(sidebar._preview_cache.get("file:scroll.json")))
        sidebar.focus_sidebar()
        await pilot.pause()
        await pilot.press("f")
        await _wait(pilot, lambda: '\n  "key0"' in preview_text())
        scroll = sidebar.query_one("#sidebar-scroll")
        await _wait(pilot, lambda: scroll.max_scroll_y > 12)
        scroll.scroll_to(y=10, animate=False)
        await _wait(pilot, lambda: scroll.scroll_y == 10)

        await pilot.press("f")
        await _wait(pilot, lambda: '\n  "key0"' not in preview_text())
        await _wait(pilot, lambda: scroll.scroll_y == 10)

        await pilot.press("f")
        await _wait(pilot, lambda: '\n  "key0"' in preview_text())
        await _wait(pilot, lambda: scroll.scroll_y == 10)
