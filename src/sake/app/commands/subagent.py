"""``/subagent`` — control-plane command to view and configure named sub-agent defs.

Grammar::

    /subagent                              — list ALL agents (incl. disabled)
    /subagent <name>                       — show that agent's settings
    /subagent <name> model <spec>          — set model (``inherit`` clears to None)
    /subagent <name> on                    — enable the agent
    /subagent <name> off                   — disable the agent

Mutating forms accept an optional trailing ``--project`` flag to write the
workspace's ``.sake/agents/`` dir instead of the user ``~/.sake/agents/`` dir.

Persistence reuses the existing agent ``.md`` override files; reload is applied
via ``router.runtime.reload_extensions()``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

from sake.agent.agents import AgentDef, AgentRegistry, write_agent_def
from sake.app.commands.types import CommandResult
from sake.config import config_dir

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter


def _build_registry(router: SlashCommandRouter) -> tuple[AgentRegistry, Path, Path]:
    """Load a fresh registry and return (registry, user_dir, project_dir)."""
    user_dir = config_dir() / "agents"
    project_dir = Path(router.runtime.workspace) / ".sake" / "agents"
    reg = AgentRegistry.load(user_dir, project_dir)
    return reg, user_dir, project_dir


def _model_display(defn: AgentDef) -> str:
    return defn.model if defn.model is not None else "inherit"


def _tools_display(defn: AgentDef) -> str:
    if defn.tools is None:
        return "all"
    return str(len(defn.tools))


def _format_list(defs: list[AgentDef]) -> str:
    if not defs:
        return "(no agents)"
    lines: list[str] = []
    for d in defs:
        state = "on" if d.enabled else "off"
        lines.append(
            f"{d.name:<20}  [{state}]  model={_model_display(d)}"
            f"  tools={_tools_display(d)}"
        )
    return "\n".join(lines)


def _format_detail(defn: AgentDef) -> str:
    prompt_preview = (
        defn.prompt[:80] + "..." if len(defn.prompt) > 80 else defn.prompt or "(none)"
    )
    lines = [
        f"name:    {defn.name}",
        f"enabled: {'yes' if defn.enabled else 'no'}",
        f"model:   {_model_display(defn)}",
        f"tools:   {', '.join(defn.tools) if defn.tools is not None else '(all)'}",
        f"prompt:  {prompt_preview}",
    ]
    return "\n".join(lines)


async def handle_subagent(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Handle ``/subagent`` and its subcommands."""
    reg, user_dir, project_dir = _build_registry(router)

    # /subagent — list all
    if not args:
        return CommandResult(_format_list(reg.all_definitions()))

    name = args[0]

    # /subagent <name> — show detail
    if len(args) == 1:
        defn = reg.get(name)
        if defn is None:
            valid = ", ".join(reg.names()) or "(none)"
            return CommandResult(f"Unknown agent '{name}'. Known agents: {valid}")
        return CommandResult(_format_detail(defn))

    # Strip --project flag from remaining args
    use_project = "--project" in args
    rest = [a for a in args[1:] if a != "--project"]

    # /subagent <name> on|off
    if rest == ["on"] or rest == ["off"]:
        defn = reg.get(name)
        if defn is None:
            return CommandResult(f"Unknown agent '{name}'.")
        enabled = rest[0] == "on"
        updated = dataclasses.replace(defn, enabled=enabled)
        target_dir = project_dir if use_project else user_dir
        write_agent_def(target_dir, updated)
        router.runtime.reload_extensions()
        # Verify the change took effect in the freshly-loaded registry.
        new_reg, _, _ = _build_registry(router)
        new_defn = new_reg.get(name)
        if new_defn is None or new_defn.enabled != enabled:
            scope = "user" if use_project else "project"
            suggestion = "--project" if not use_project else "user dir"
            return CommandResult(
                "Warning: the change may be shadowed. "
                f"Check {scope} dir override; "
                f"use {suggestion} to target the right scope."
            )
        state = "enabled" if enabled else "disabled"
        return CommandResult(f"Agent '{name}' {state}.")

    # /subagent <name> model <spec>
    if len(rest) == 2 and rest[0] == "model":
        spec = rest[1]
        defn = reg.get(name)
        if defn is None:
            return CommandResult(f"Unknown agent '{name}'.")
        new_model: str | None = None if spec == "inherit" else spec
        updated = dataclasses.replace(defn, model=new_model)
        target_dir = project_dir if use_project else user_dir
        write_agent_def(target_dir, updated)
        router.runtime.reload_extensions()
        # Verify the change took effect.
        new_reg, _, _ = _build_registry(router)
        new_defn = new_reg.get(name)
        if new_defn is None or new_defn.model != new_model:
            scope = "user" if use_project else "project"
            suggestion = "--project" if not use_project else "user dir"
            return CommandResult(
                "Warning: the change may be shadowed. "
                f"Check {scope} dir override; "
                f"use {suggestion} to target the right scope."
            )
        display = new_model if new_model is not None else "inherit"
        return CommandResult(f"Agent '{name}' model set to {display}.")

    return CommandResult(
        "Usage: /subagent [<name> [model <spec> | on | off] [--project]]"
    )
