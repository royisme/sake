"""``/statusline``: show, describe, or remove the custom status line."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake import config
from sake.app.commands.settings_catalog import BY_KEY, Scope, lookup, store
from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter

_CLEAR_WORDS = frozenset({"clear", "delete", "remove", "off"})
_COMMAND = BY_KEY["status_line.command"]

_SETUP_PROMPT = """\
Set up my sake status line. What I want it to show: {request}

How it works: sake runs a shell command, sends it session JSON on stdin, and shows \
its stdout in a row above the footer. Several lines, ANSI colors and OSC 8 links all \
work. COLUMNS holds the terminal width; keep each line 4 columns narrower.

JSON fields (values may be null before the first reply, so give fallbacks):
- model.id, model.display_name, effort.level (absent without reasoning)
- workspace.current_dir, workspace.project_dir, session_id, session_name, version
- cost.total_cost_usd, cost.total_duration_ms
- context_window.used_percentage, .remaining_percentage, .context_window_size, \
.total_input_tokens, .total_output_tokens
- sake.git_branch, sake.git_dirty, sake.permission_mode, sake.turn_state, \
sake.provider, sake.background_jobs, sake.session_input_tokens, \
sake.session_output_tokens, sake.cache_hit_percentage

Current command: {current}

Steps:
1. Write the script to {script} and make it executable. If a script is already \
there, read it first and change only what I asked for. Check that any tool it needs, \
such as jq, is installed. Keep it fast, because it runs often.
2. Test it by piping sample JSON into it, including one with null values.
3. In {settings}, set "status_line": {{"command": "{script}"}}. Create the file if it \
is missing and keep every other key. Add "refresh_interval": <seconds> only if it \
shows a clock or other data that changes on its own.
sake picks up the change by itself. Do not touch other files in that folder."""


def _status(router: SlashCommandRouter) -> str:
    value, source = lookup(router.runtime.workspace, _COMMAND)
    if source == "default":
        head = "No custom status line."
    else:
        head = f"Status line command ({source}): {value}"
    return (
        f"{head}\n"
        "/statusline <what to show>  has the model write one for you\n"
        "/statusline clear  goes back to the built-in one\n"
        "/config set status_line.command <command>  sets your own command"
    )


def _clear(router: SlashCommandRouter) -> str:
    workspace = router.runtime.workspace
    _value, source = lookup(workspace, _COMMAND)
    if source == "default":
        return "No custom status line to remove."
    # Remove the one in use, wherever it is stored.
    scope: Scope = "project" if source == "project" else "global"
    store(workspace, _COMMAND, None, scope)
    value, left = lookup(workspace, _COMMAND)
    if left != "default":
        return f"Removed this project's status line. The {left} one now shows: {value}"
    return "Custom status line removed."


async def handle_statusline(
    router: SlashCommandRouter, args: list[str]
) -> CommandResult:
    """Run ``/statusline [<what to show> | clear]``."""
    if router.frontend != "tui":
        return CommandResult("The status line is only available in the TUI.")
    if not args:
        return CommandResult(_status(router))
    if len(args) == 1 and args[0].lower() in _CLEAR_WORDS:
        return CommandResult(_clear(router))
    home = config.config_dir()
    value, source = lookup(router.runtime.workspace, _COMMAND)
    return CommandResult(
        "",
        prompt=_SETUP_PROMPT.format(
            request=" ".join(args),
            current=value if source != "default" else "none",
            script=home / "statusline.sh",
            settings=home / "settings.json",
        ),
    )
