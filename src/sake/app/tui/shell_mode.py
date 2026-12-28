"""``!`` shell mode: run the user's own command and keep its output in context.

The command goes through the active ``bash`` tool, so sandboxing and remote
backends apply, but it skips the approval gate because the user typed it. The
command and output land on the tape as one USER entry; no model call is made
until the user sends their next prompt.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from typing import TYPE_CHECKING, Any

from textual.widgets import Static

from sake.agent.tools import ToolExecutionError
from sake.agent.tools.types import ToolContext, ToolTimeoutError
from sake.app.tui.render import role_tag

if TYPE_CHECKING:
    from sake.app.tui.views.dock import DockView

SHELL_TIMEOUT_S = 600.0
_PREVIEW_LINES = 20
_LIVE_CHARS = 8_000
_SETTLE_POLL_S = 0.2
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


def clean_output(text: str) -> str:
    """Drop ANSI escapes and carriage-return overwrites from command output."""
    lines = _ANSI_RE.sub("", text).replace("\r\n", "\n").split("\n")
    return "\n".join(line.rsplit("\r", 1)[-1] for line in lines).rstrip()


def tail_preview(output: str, *, limit: int = _PREVIEW_LINES) -> str:
    """Return the last ``limit`` lines, saying how many were left out."""
    lines = output.split("\n")
    hidden = len(lines) - limit
    if hidden <= 0:
        return output
    return "\n".join([f"… {hidden} earlier lines", *lines[-limit:]])


def shell_entry_text(command: str, output: str) -> str:
    """Format a finished command as the user message the model reads."""
    return (
        f"! {command}\n\n"
        "(I ran this shell command myself. Its output is below.)\n"
        f"{output or '(no output)'}"
    )


def shell_command_of(payload: dict[str, Any]) -> str | None:
    """Return the command when a USER payload records a ``!`` run."""
    shell = payload.get("shell")
    command = shell.get("command") if isinstance(shell, dict) else None
    return command if isinstance(command, str) else None


async def mount_shell_block(app: Any, command: str, output: str = "") -> Static:
    """Append a ``! command`` block and return its output widget."""
    transcript = app._transcript
    await transcript.append(role_tag("user", badge="shell"))
    await transcript.append(
        Static(f"! {command}", markup=False, classes="shell-command")
    )
    body = Static(tail_preview(output), markup=False, classes="shell-output")
    await transcript.append(body)
    return body


async def replay_shell_entry(app: Any, payload: dict[str, Any]) -> bool:
    """Mount a recorded ``!`` run; return False for ordinary user entries."""
    command = shell_command_of(payload)
    if command is None:
        return False
    shell = payload["shell"]
    await mount_shell_block(app, command, str(shell.get("output") or "(no output)"))
    return True


async def _execute(tool: Any, command: str, body: Static) -> str:
    live = ""

    async def on_update(chunk: str, _meta: dict[str, Any] | None = None) -> None:
        nonlocal live
        live = (live + chunk)[-_LIVE_CHARS:]
        if body.is_mounted:
            body.update(tail_preview(clean_output(live)))

    arguments = tool.input_model(cmd=command, timeout_seconds=SHELL_TIMEOUT_S)
    context = ToolContext(
        tool_call_id="user-shell", on_update=on_update, cancel_event=asyncio.Event()
    )
    try:
        result = await tool.handler(arguments, context)
    except asyncio.CancelledError:
        return f"{clean_output(live)}\n(stopped by the user)".strip()
    except ToolTimeoutError as exc:
        return clean_output(f"{exc.partial_output or ''}\n{exc}").strip()
    except ToolExecutionError as exc:
        return clean_output(str(exc))
    return clean_output(result.content)


def shell_running(app: Any) -> bool:
    """Whether a ``!`` command is still running."""
    task = getattr(app, "_shell_task", None)
    return task is not None and not task.done()


def cancel_shell(app: Any) -> bool:
    """Stop the running ``!`` command, if there is one."""
    if not shell_running(app):
        return False
    app._shell_task.cancel()
    return True


async def stop_shell(app: Any) -> None:
    """Stop the running command and wait until its process is gone."""
    if cancel_shell(app):
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await app._shell_task


async def run_shell(app: Any, command: str) -> None:
    """Run ``command``, stream it to the transcript, and record it on the tape."""
    from sake.app.tui import turns

    runtime = app.runtime
    tool = runtime.session.tools.get("bash")
    app._clear_welcome()
    body = await mount_shell_block(app, command, "Running…")
    output = await _execute(tool, command, body)
    if body.is_mounted:
        body.update(tail_preview(output or "(no output)"))
    while turns.is_running(app):
        # A scheduled turn may have started meanwhile; a USER entry must not
        # land between one of its tool calls and the matching result.
        await asyncio.sleep(_SETTLE_POLL_S)
    entry = {
        "content": shell_entry_text(command, output),
        "shell": {"command": command, "output": output},
    }
    runtime.record.tape.append("user", entry)


def submit_shell(dock: DockView) -> None:
    """Start the composer's shell command when nothing else is running."""
    from sake.app.tui import chrome, turns

    controller, composer = dock._controller, dock.composer
    command = composer.pastes.expand(composer.text).strip()
    if controller is None or not command:
        return
    if controller.runtime is None:
        dock.app.notify("Still starting up — try again.", severity="warning")
        return
    if turns.is_running(controller) or shell_running(controller):
        dock.key_hints.show_notice("Wait for the current run to finish, or stop it")
        return
    if "bash" not in controller.runtime.session.tools.names():
        dock.app.notify("Shell commands are not available here.", severity="warning")
        return
    composer.clear_after_submit()
    chrome.anchor_transcript(controller)
    task = asyncio.create_task(run_shell(controller, command))
    controller._shell_task = task

    def _finished(done: asyncio.Task[None]) -> None:
        with contextlib.suppress(Exception):
            dock.key_hints.set_shell_running(False)
        if not done.cancelled() and (error := done.exception()) is not None:
            dock.app.notify(
                f"Shell command failed: {error}", severity="error", markup=False
            )

    task.add_done_callback(_finished)
    dock.key_hints.set_shell_running(True)


__all__ = [
    "cancel_shell",
    "clean_output",
    "mount_shell_block",
    "replay_shell_entry",
    "run_shell",
    "shell_command_of",
    "shell_entry_text",
    "shell_running",
    "stop_shell",
    "submit_shell",
    "tail_preview",
]
