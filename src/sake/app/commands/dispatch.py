"""Built-in slash-command dispatch table (single source of truth)."""

from __future__ import annotations

from typing import Literal, NamedTuple

CommandGroup = Literal["core", "workflow", "advanced"]


class CommandEntry(NamedTuple):
    """One built-in command's surface in the dispatch table."""

    signature: str
    method: str
    description: str = ""
    group: CommandGroup = "advanced"
    hidden: bool = False
    alias_of: str | None = None
    requires_args: bool = False
    tui_only: bool = False
    inline_only: bool = False
    subcommands: tuple[str, ...] = ()


# Old names that still run but are no longer offered.
RENAMED: dict[str, str] = {"reasoning": "effort"}

COMMANDS: dict[str, CommandEntry] = {
    "provider": CommandEntry(
        "/provider [list | add | models | window | refresh | remove]",
        "_cmd_provider",
        "Manage providers, model allowlists, and context windows",
        group="advanced",
        subcommands=("list", "add", "models", "window", "refresh", "remove"),
    ),
    "login": CommandEntry(
        "/login [<provider> <kind> <api-key> <model> [base-url]]",
        "_cmd_login",
        "Configure provider authentication",
        group="core",
    ),
    "switch": CommandEntry(
        "/switch [<provider> [model]]",
        "_cmd_switch",
        "Switch provider and model",
        group="core",
        hidden=True,
        alias_of="model",
    ),
    "model": CommandEntry(
        "/model [<provider>@<model> | <model> | refresh]",
        "_cmd_model",
        "Switch model or refresh catalog",
        group="core",
        subcommands=("refresh",),
    ),
    "models": CommandEntry(
        "/models",
        "_cmd_models",
        "Alias for /model",
        group="core",
        hidden=True,
        alias_of="model",
    ),
    "roles": CommandEntry(
        "/roles",
        "_cmd_roles",
        "Assign models to role slots",
        group="core",
    ),
    "effort": CommandEntry(
        "/effort [low|medium|high|xhigh|max|none|auto|status]",
        "_cmd_effort",
        "Set how hard the model thinks",
        group="core",
        subcommands=(
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
            "none",
            "auto",
            "status",
        ),
    ),
    "mode": CommandEntry(
        "/mode [auto|plan|accept_edits|ask|bypass]",
        "_cmd_mode",
        "Show or switch the permission mode",
        group="core",
        subcommands=("auto", "plan", "accept_edits", "ask", "bypass"),
    ),
    "new": CommandEntry(
        "/new",
        "_cmd_new",
        "Start a new blank session",
        group="core",
    ),
    "clear": CommandEntry(
        "/clear",
        "_cmd_clear",
        "Clear transcript and start a fresh session",
        group="core",
    ),
    "resume": CommandEntry(
        "/resume [<session-id>]",
        "_cmd_resume",
        "Resume a saved session",
        group="core",
    ),
    "sessions": CommandEntry(
        "/sessions",
        "_cmd_sessions",
        "Browse and switch saved sessions",
        group="core",
    ),
    "profile": CommandEntry(
        "/profile [name]",
        "_cmd_profile",
        "Switch agent persona (starts a new session)",
        group="workflow",
    ),
    "checkpoint": CommandEntry(
        "/checkpoint [label]",
        "_cmd_checkpoint",
        "Mark the current point for rewind",
        group="advanced",
    ),
    "rewind": CommandEntry(
        "/rewind [<entry-id|label>]",
        "_cmd_rewind",
        "Restore an earlier checkpoint or turn",
        group="core",
    ),
    "undo": CommandEntry(
        "/undo [<entry-id|label>]",
        "_cmd_rewind",
        "Alias for /rewind",
        group="core",
        hidden=True,
        alias_of="rewind",
    ),
    "rename": CommandEntry(
        "/rename <title>",
        "_cmd_rename",
        "Rename the current session",
        group="core",
        requires_args=True,
    ),
    "export": CommandEntry(
        "/export",
        "_cmd_export",
        "Export the transcript as markdown",
        group="advanced",
    ),
    "fork": CommandEntry(
        "/fork",
        "_cmd_fork",
        "Fork the session into a new one",
        group="advanced",
    ),
    "editor": CommandEntry(
        "/editor",
        "_cmd_editor",
        "Edit input in $EDITOR",
        group="workflow",
    ),
    "compact": CommandEntry(
        "/compact [focus]",
        "_cmd_compact",
        "Manually compact the session context",
        group="core",
    ),
    "handoff": CommandEntry(
        "/handoff <name> [summary] | /handoff list",
        "_cmd_handoff",
        "Mark a named phase handoff boundary on the tape",
        group="workflow",
        subcommands=("list",),
    ),
    "doctor": CommandEntry(
        "/doctor",
        "_cmd_doctor",
        "Run environment diagnostics",
        group="advanced",
    ),
    "audit": CommandEntry(
        "/audit",
        "_cmd_audit",
        "Show session audit log",
        group="advanced",
    ),
    "context": CommandEntry(
        "/context",
        "_cmd_context",
        "Show context-window usage breakdown",
        group="core",
    ),
    "add-dir": CommandEntry(
        "/add-dir [<path> | --clear]",
        "_cmd_add_dir",
        "Grant read-only access to an external file or directory",
        group="advanced",
        subcommands=("--clear",),
    ),
    "memory": CommandEntry(
        "/memory [search <query> | add [--global] <slug> <fact...> | "
        "forget [--global] <slug> | reindex | audit [--fix] | "
        "review [adopt <id> [--overwrite] | discard <id>] | "
        "dream [--force | --apply]]",
        "_cmd_memory",
        "Show, search, edit, audit, review, consolidate, or rebuild memory",
        group="workflow",
        subcommands=(
            "search",
            "add",
            "forget",
            "reindex",
            "audit",
            "review",
            "dream",
        ),
    ),
    "goal": CommandEntry(
        "/goal [<objective> | clear | pause | resume | complete | gate <cmd>]",
        "_cmd_goal",
        "Set or manage the session goal",
        group="workflow",
        subcommands=("clear", "pause", "resume", "complete", "gate"),
    ),
    "run": CommandEntry(
        "/run [pause | resume | cancel]",
        "_cmd_run",
        "Show or control the host-level run lifecycle",
        group="advanced",
        subcommands=("pause", "resume", "cancel"),
    ),
    "compose": CommandEntry(
        "/compose [<task> | off]",
        "_cmd_compose",
        "Switch to/from compose orchestrator mode",
        group="advanced",
        subcommands=("off",),
    ),
    "task": CommandEntry(
        "/task [list | add | start | done | abandon | rename] ...",
        "_cmd_task",
        "Manage the task tree",
        group="workflow",
        subcommands=("list", "add", "start", "done", "abandon", "rename"),
    ),
    "subagent": CommandEntry(
        "/subagent [<name> [model <spec> | on | off] [--project]]",
        "_cmd_subagent",
        "View and configure named sub-agent definitions",
        group="advanced",
    ),
    "swarm": CommandEntry(
        "/swarm [<goal> | status | board | stop]",
        "_cmd_swarm",
        "Activate a swarm, or query/stop the active one",
        group="advanced",
        requires_args=True,
        subcommands=("status", "board", "stop"),
    ),
    "skills": CommandEntry(
        "/skills",
        "_cmd_skills",
        "List available skills",
        group="workflow",
    ),
    "skill": CommandEntry(
        "/skill [<enable|disable> <name>]",
        "_cmd_skill",
        "Enable or disable a skill",
        group="workflow",
        subcommands=("enable", "disable"),
    ),
    "reload": CommandEntry(
        "/reload",
        "_cmd_reload",
        "Reload skills, commands, and memory",
        group="workflow",
    ),
    "mcp": CommandEntry(
        "/mcp [tools [server] | connect|reconnect|disconnect <name> "
        "| enable|disable <server> | reload]",
        "_cmd_mcp",
        "List and manage MCP servers",
        group="workflow",
        subcommands=(
            "tools",
            "connect",
            "reconnect",
            "disconnect",
            "enable",
            "disable",
            "reload",
        ),
    ),
    "feedback": CommandEntry(
        "/feedback <good|bad> [note] [--hint <h>] [--entry <id>]",
        "_cmd_feedback",
        "Record out-of-band feedback for this session",
        group="advanced",
        requires_args=True,
        subcommands=("good", "bad"),
    ),
    "stats": CommandEntry(
        "/stats [session-id|--all]",
        "_cmd_stats",
        "Show trace, token, cost, and tool statistics",
        group="advanced",
    ),
    "cache": CommandEntry(
        "/cache [--all]",
        "_cmd_cache",
        "Show prompt-cache hit ratio, coverage, and estimated savings",
        group="advanced",
        subcommands=("--all",),
    ),
    "evolve": CommandEntry(
        "/evolve <diagnose|list|monitor|run|approve|reject|rollback>",
        "_cmd_evolve",
        "Diagnose failures and manage self-iteration proposals",
        group="advanced",
        requires_args=True,
        subcommands=(
            "diagnose",
            "list",
            "monitor",
            "run",
            "approve",
            "reject",
            "rollback",
        ),
    ),
    "theme": CommandEntry(
        "/theme [name]",
        "_cmd_theme",
        "Show or switch the color theme",
        group="core",
        tui_only=True,
    ),
    "expand": CommandEntry(
        "/expand [index]",
        "_cmd_expand",
        "Expand the latest tool output",
        group="advanced",
        inline_only=True,
    ),
    "changelog": CommandEntry(
        "/changelog",
        "_cmd_changelog",
        "Show recent changes",
        group="advanced",
    ),
    "codemode": CommandEntry(
        "/codemode [off|on|only|status]",
        "_cmd_codemode",
        "Toggle Code Mode (run_code orchestration)",
        group="advanced",
        subcommands=("off", "on", "only", "status"),
    ),
    "context-mode": CommandEntry(
        "/context-mode [off|on|stats|purge]",
        "_cmd_context_mode",
        "Toggle Context Mode (FTS5 tool-output index)",
        group="advanced",
        subcommands=("off", "on", "stats", "purge"),
    ),
    "config": CommandEntry(
        "/config [list | get <key> | set [--project] <key> <value> "
        "| unset [--project] <key>]",
        "_cmd_config",
        "Show and change settings",
        group="core",
        subcommands=("list", "get", "set", "unset"),
    ),
    "voice": CommandEntry(
        "/voice [setup | use <name> | remove <name> | mode [clean | article] | "
        "prompt [reset] <clean | article> | on | off | retry | status]",
        "_cmd_voice",
        "Set up and control voice input",
        group="core",
        tui_only=True,
        subcommands=(
            "setup",
            "use",
            "remove",
            "mode",
            "prompt",
            "on",
            "off",
            "retry",
            "status",
        ),
    ),
    "statusline": CommandEntry(
        "/statusline [<what to show> | clear]",
        "_cmd_statusline",
        "Customize the status line",
        group="core",
        tui_only=True,
        subcommands=("clear",),
    ),
    "help": CommandEntry(
        "/help [all | <command>]",
        "_cmd_help",
        "Show available commands",
        group="core",
    ),
    "sidebar": CommandEntry(
        "/sidebar [open|close]",
        "_cmd_sidebar",
        "Toggle workspace sidebar",
        group="core",
        tui_only=True,
        subcommands=("open", "close"),
    ),
    "quit": CommandEntry(
        "/quit",
        "_cmd_quit",
        "Quit sake",
        group="core",
    ),
}
