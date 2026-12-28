"""Custom status line: a row above the footer filled by the user's own command."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from rich.text import Text
from textual.css.query import NoMatches
from textual.timer import Timer
from textual.widgets import Static

from sake import config
from sake.app.tui.status_line_data import build_payload
from sake.app.tui.statusbar import StatusBar, StatusBarData
from sake.app.tui.theme import theme_for_app
from sake.statusline_config import StatusLinePrefs

DEBOUNCE_S = 0.3
_TICK_S = 1.0
_MAX_ROWS = 10


def parse_output(output: str) -> Text:
    """Turn command output into styled rows, keeping ANSI colors and OSC 8 links."""
    # Rich only knows the ESC-backslash terminator; scripts often end links with BEL.
    rows = output.replace("\a", "\x1b\\").expandtabs(4).strip("\r\n").splitlines()
    if not any(row.strip() for row in rows):
        return Text()
    return Text.from_ansi("\n".join(rows[:_MAX_ROWS]))


def _failure(code: int | None, stderr: str) -> str:
    lines = stderr.strip().splitlines()
    return f"Status line command failed (exit {code})" + (
        f": {lines[-1]}" if lines else ""
    )


async def run_command(
    command: str, payload: str, *, cwd: Path, columns: int, lines: int
) -> tuple[int | None, str, str]:
    """Run ``command`` in a shell; cancelling kills it and everything it started."""
    process = await asyncio.create_subprocess_shell(
        command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
        env={**os.environ, "COLUMNS": str(columns), "LINES": str(lines)},
        start_new_session=True,
    )
    try:
        out, err = await process.communicate(payload.encode())
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGKILL)
            else:  # pragma: no cover
                process.kill()
        await process.wait()
        raise
    return (
        process.returncode,
        out.decode(errors="replace"),
        err.decode(errors="replace"),
    )


class StatusLine(Static):
    """Rows printed by the configured command; hidden while there are none.

    The command runs when the session snapshot changes, 300 ms after the last
    change, and on ``refresh_interval``. A newer change replaces a running one.
    """

    DEFAULT_CSS = """
    StatusLine {
        display: none;
        height: auto;
        padding: 0 2;
        color: $text-muted;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    Screen.-narrow StatusLine { padding: 0 1; }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", **kwargs)
        self._prefs = StatusLinePrefs()
        self._stamp: object = None
        self._runtime: Any = None
        self._data = StatusBarData(pwd="")
        self._seen: object = None
        self._session_started: dict[str, float] = {}
        self._last_run = 0.0
        self._debounce: Timer | None = None
        self._job: asyncio.Task[None] | None = None

    def on_mount(self) -> None:
        self.set_interval(_TICK_S, self._tick)

    async def on_unmount(self) -> None:
        if self._job is not None:
            self._job.cancel()
            await asyncio.wait([self._job])

    def sync(self, runtime: Any, data: StatusBarData) -> None:
        """Take the latest session snapshot and run the command if it changed."""
        self._runtime, self._data = runtime, data
        meta = runtime.record.meta
        self._session_started.setdefault(meta.id, time.monotonic())
        self._reload()
        seen = (replace(data, state_elapsed_s=None), meta.id, meta.title, self.app.size)
        if seen == self._seen:
            return
        self._seen = seen
        if self._prefs.active:
            if self._debounce is not None:
                self._debounce.stop()
            self._debounce = self.set_timer(DEBOUNCE_S, self._start_command)

    def _tick(self) -> None:
        if self._runtime is None:
            return
        self._reload()
        every = self._prefs.refresh_interval
        idle = self._job is None or self._job.done()
        if (
            self._prefs.active
            and every
            and idle
            # Ticks land a little early or late; do not skip a whole one for that.
            and time.monotonic() - self._last_run >= every - _TICK_S / 2
        ):
            self._start_command()

    def _reload(self) -> None:
        """Pick up edited settings; an unreadable file keeps the last good ones."""
        workspace = self._runtime.workspace
        stamp: list[object] = [workspace]
        for folder in (config.config_dir(), config.project_dir(workspace)):
            try:
                stat = (folder / "settings.json").stat()
            except OSError:
                stamp.append(None)
            else:
                stamp.append((stat.st_mtime_ns, stat.st_size))
        if stamp == self._stamp:
            return
        self._stamp = stamp
        try:
            prefs = config.effective_prefs(workspace).status_line or StatusLinePrefs()
        except (OSError, ValueError):
            return
        changed, self._prefs = prefs.command != self._prefs.command, prefs
        self.styles.margin = (0, prefs.padding or 0)
        if changed:
            self._start_command()

    def _trusted(self) -> bool:
        trusted = getattr(self.app, "trusted", None)
        if trusted is None:
            trusted = config.trust_decision(self._runtime.workspace)
        return trusted is True

    def _start_command(self) -> None:
        if self._debounce is not None:
            self._debounce.stop()
            self._debounce = None
        if self._job is not None:
            self._job.cancel()
            self._job = None
        if not self._prefs.active:
            self._show(Text())
        elif not self._trusted():
            self._show_problem("Status line is off: this folder is not trusted")
        else:
            self._last_run = time.monotonic()
            self._job = asyncio.create_task(self._execute(self._prefs.command or ""))

    async def _execute(self, command: str) -> None:
        started = self._session_started[self._runtime.record.meta.id]
        payload = build_payload(
            self._runtime, self._data, duration_s=time.monotonic() - started
        )
        size = self.app.size
        try:
            code, out, err = await run_command(
                command,
                json.dumps(payload),
                cwd=Path(self._runtime.workspace),
                columns=size.width,
                lines=size.height,
            )
        except OSError as exc:
            self._show_problem(f"Status line command failed: {exc}")
            return
        text = parse_output(out)
        if not text and code != 0:
            self._show_problem(_failure(code, err))
        else:
            self._show(text)

    def _show_problem(self, message: str) -> None:
        self._show(
            Text(message, style=theme_for_app(self.app).get("yellow")), own=False
        )

    def _show(self, text: Text, *, own: bool = True) -> None:
        self.update(text)
        self.display = bool(text)
        with contextlib.suppress(NoMatches):
            bar = self.screen.query_one("#status-line", StatusBar)
            bar.set_custom_active(own and bool(text))


__all__ = ["StatusLine", "parse_output", "run_command"]
