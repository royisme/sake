"""Custom status line: settings, command input and output, and the TUI row."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from sake import config
from sake.agent.runtime.tape import TapeEntryKind
from sake.app.build import build_app_runtime
from sake.app.commands.statusline_cmd import handle_statusline
from sake.app.tui import SakeApp, ui_sync
from sake.app.tui.status_line import StatusLine, parse_output, run_command
from sake.app.tui.status_line_data import build_payload
from sake.app.tui.statusbar import StatusBar, StatusBarData
from sake.session import FileTapeStore
from sake.statusline_config import StatusLinePrefs


def _app(tmp_path: Path, *, trusted: bool = True) -> SakeApp:
    store = FileTapeStore(tmp_path / "sessions")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    runtime = build_app_runtime(workspace, store=store, trusted=trusted)
    return SakeApp(runtime=runtime, workspace=workspace, store=store, trusted=trusted)


def _save(command: str | None, **extra: Any) -> None:
    prefs = StatusLinePrefs(command=command, **extra)
    config.save_prefs(config.Prefs(status_line=prefs))


async def _until(pilot: Any, check: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not check():
        assert time.monotonic() < deadline, "timed out"
        await pilot.pause(0.05)


def _shown(app: SakeApp) -> str:
    line = app.query_one(StatusLine)
    return str(line.render()) if line.display else ""


def _bar(app: SakeApp) -> StatusBarData:
    return app.query_one("#status-line", StatusBar)._data


def test_a_claude_code_block_loads_and_scopes_merge(tmp_path: Path) -> None:
    block = {"type": "command", "command": "a", "padding": 2, "refreshInterval": 5}
    (config.config_dir() / "settings.json").write_text(
        json.dumps({"statusLine": block})
    )
    assert config.load_prefs().status_line == StatusLinePrefs(
        command="a", padding=2, refresh_interval=5
    )
    config.save_project_prefs(
        tmp_path, config.Prefs(status_line=StatusLinePrefs(command="b"))
    )
    merged = config.effective_prefs(tmp_path).status_line
    assert merged == StatusLinePrefs(command="b", padding=2, refresh_interval=5)
    with pytest.raises(ValidationError):
        StatusLinePrefs(refresh_interval=0)


def test_output_keeps_colors_links_and_rows() -> None:
    text = parse_output("\x1b[31mred\x1b[0m\n\x1b]8;;https://x.dev\alink\x1b]8;;\a\n\n")
    assert text.plain == "red\nlink"
    styles = [str(span.style) for span in text.spans]
    assert "color(1)" in styles[0]
    assert "link https://x.dev" in styles[1]
    assert not parse_output(" \n\n")
    assert len(parse_output("x\n" * 50).plain.splitlines()) == 10


async def test_payload_follows_claude_code_names(tmp_path: Path) -> None:
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "s"), trusted=True
    )
    data = StatusBarData(
        pwd="~",
        model="acme/m-1",
        ctx_used=250_000,
        ctx_pct=25.4,
        ctx_window=1_000_000,
        reasoning="high",
        branch="main",
    )
    payload = build_payload(runtime, data, duration_s=1.5)
    assert payload["context_window"]["current_usage"] is None
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 60},
    }
    runtime.record.tape.append(TapeEntryKind.USAGE, {"usage": usage})
    payload = json.loads(json.dumps(build_payload(runtime, data, duration_s=1.5)))
    assert payload["model"] == {"id": "acme/m-1", "display_name": "m-1"}
    assert payload["workspace"]["current_dir"] == str(tmp_path)
    assert payload["cost"]["total_duration_ms"] == 1500
    assert payload["effort"] == {"level": "high"}
    assert payload["exceeds_200k_tokens"] is True
    assert payload["sake"]["git_branch"] == "main"
    window = payload["context_window"]
    assert (window["used_percentage"], window["remaining_percentage"]) == (25, 75)
    assert window["current_usage"] == {
        "input_tokens": 40,
        "output_tokens": 7,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 60,
    }
    runtime.record.tape.append(TapeEntryKind.COMPACTION, {"content": "summary"})
    assert build_payload(runtime, data)["context_window"]["current_usage"] is None


async def test_cancelling_kills_what_the_command_started(tmp_path: Path) -> None:
    command = "(sleep 1; touch late) & touch started; wait"
    task = asyncio.create_task(
        run_command(command, "{}", cwd=tmp_path, columns=80, lines=24)
    )
    while not (tmp_path / "started").exists():
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(1.2)
    assert not (tmp_path / "late").exists()


async def test_line_replaces_branch_and_context_until_removed(tmp_path: Path) -> None:
    app = _app(tmp_path)
    async with app.run_test(size=(90, 30)) as pilot:
        assert _shown(app) == ""
        ui_sync.sync_chrome(app.controller)
        app.query_one("#status-line", StatusBar).update(
            StatusBarData(pwd="", branch="main", bg_jobs=1)
        )
        # Saving the file is enough; nothing else has to happen in the session.
        _save('echo "w=$COLUMNS"; grep -o \'"session_id": "[^"]*"\'', padding=3)
        await _until(pilot, lambda: "w=90" in _shown(app))
        assert app.runtime is not None
        assert app.runtime.record.meta.id in _shown(app)
        line = app.query_one(StatusLine)
        assert line.size.height == 2
        assert line.styles.margin.left == 3
        assert line.region.bottom == app.query_one("#footer").region.y
        assert (_bar(app).branch, _bar(app).bg_jobs) == (None, 1)

        _save(None)
        await _until(pilot, lambda: _shown(app) == "")
        assert _bar(app).branch == "main"


async def test_line_reruns_on_changes_and_on_a_timer(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    app = _app(tmp_path)
    _save(f"echo x >> {runs}; wc -l < {runs}")

    def count() -> int:
        return len(runs.read_text().splitlines()) if runs.exists() else 0

    async with app.run_test() as pilot:
        await _until(pilot, lambda: _shown(app).strip() == str(count()) != "0")
        # Startup keeps changing the snapshot, e.g. when git status arrives; on a
        # busy machine that can still start a run after the first output shows.
        before = 0
        while count() != before:
            before = count()
            await pilot.pause(1.5)
        for _ in range(3):
            ui_sync.sync_chrome(app.controller)
        await pilot.pause(0.5)
        assert count() == before
        assert app.runtime is not None
        for title in ("one", "two", "three"):
            app.runtime.record.meta.title = title
            ui_sync.sync_chrome(app.controller)
        await _until(pilot, lambda: count() > before)
        await pilot.pause(0.5)
        assert count() == before + 1
        _save(f"echo x >> {runs}; wc -l < {runs}", refresh_interval=1)
        await _until(pilot, lambda: count() >= before + 3)


async def test_failures_and_untrusted_folders_say_so(tmp_path: Path) -> None:
    app = _app(tmp_path)
    _save("echo boom >&2; exit 3")
    async with app.run_test() as pilot:
        await _until(pilot, lambda: "failed (exit 3): boom" in _shown(app))
        # A half-saved file must not drop the line or crash the app.
        (config.config_dir() / "settings.json").write_text("{")
        await pilot.pause(1.2)
        assert "boom" in _shown(app)
        _save("echo partial; exit 1")
        await _until(pilot, lambda: _shown(app) == "partial")


async def test_untrusted_folder_never_runs_the_command(tmp_path: Path) -> None:
    app = _app(tmp_path, trusted=False)
    _save(f"touch {tmp_path / 'ran'}")
    async with app.run_test() as pilot:
        await _until(pilot, lambda: "not trusted" in _shown(app))
        await pilot.pause(0.5)
    assert not (tmp_path / "ran").exists()


async def test_statusline_command(tmp_path: Path) -> None:
    router: Any = SimpleNamespace(
        runtime=SimpleNamespace(workspace=tmp_path), frontend="tui", picker=None
    )

    async def run(line: str = "") -> Any:
        return await handle_statusline(router, line.split())

    assert "No custom status line." in (await run()).message
    prompt = (await run("show model {name}")).prompt
    assert "show model {name}" in prompt
    assert str(config.config_dir() / "statusline.sh") in prompt

    _save("global-cmd", padding=1)
    config.save_project_prefs(
        tmp_path, config.Prefs(status_line=StatusLinePrefs(command="mine"))
    )
    assert "(project): mine" in (await run()).message
    assert "global-cmd" in (await run("clear")).message
    assert "removed" in (await run("delete")).message
    assert "No custom" in (await run("off")).message
    router.frontend = "inline"
    assert "only available" in (await run("show model")).message
