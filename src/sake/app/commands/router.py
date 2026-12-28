"""Slash-command router — the single parsing, gating, and dispatch entry."""

from __future__ import annotations

import logging

from sake import auth
from sake.agent.harness import AgentSession, AskUser, auto_deny
from sake.agent.harness import memory_maintenance as _mm
from sake.app.commands.add_dir import handle_add_dir
from sake.app.commands.cache import cache_view
from sake.app.commands.catalog import FrontendKind
from sake.app.commands.compose import handle_compose
from sake.app.commands.config_cmd import handle_config
from sake.app.commands.context import context_view
from sake.app.commands.dispatch import COMMANDS, RENAMED
from sake.app.commands.effects import (
    ClearSessionEffect,
    ExpandToolEffect,
    NewSessionEffect,
    OpenEditorEffect,
    OpenLoginWizardEffect,
    ResumeSessionEffect,
    SwitchProfileEffect,
    SwitchThemeEffect,
    apply_headless_effect,
)
from sake.app.commands.effort_cmd import handle_effort
from sake.app.commands.evolve import handle_evolve
from sake.app.commands.export import export_markdown
from sake.app.commands.feedback import handle_feedback, handle_stats
from sake.app.commands.goal import handle_goal
from sake.app.commands.handoff import handle_handoff
from sake.app.commands.help_cmd import format_help
from sake.app.commands.interactive_cmds import (
    handle_rewind,
    handle_skill,
)
from sake.app.commands.mcp_cmd import handle_mcp
from sake.app.commands.mode_cmd import handle_mode
from sake.app.commands.models_cmd import (
    available_models,
    handle_model,
    handle_models,
    pick_model_for_profile,
)
from sake.app.commands.modes import handle_codemode, handle_context_mode
from sake.app.commands.picker import ChoicePicker
from sake.app.commands.provider_cmd import handle_provider, handle_switch
from sake.app.commands.roles_cmd import handle_roles
from sake.app.commands.run import handle_run
from sake.app.commands.session_cmds import (
    handle_checkpoint,
    handle_fork,
    handle_rename,
)
from sake.app.commands.sidebar_cmd import handle_sidebar
from sake.app.commands.statusline_cmd import handle_statusline
from sake.app.commands.subagent import handle_subagent
from sake.app.commands.swarm import handle_swarm, swarm_gate
from sake.app.commands.task import handle_task
from sake.app.commands.types import CommandResult
from sake.app.commands.voice_cmd import handle_voice
from sake.app.extensions.skills import find_skill, load_skill_prompt
from sake.app.welcome import format_changelog_view
from sake.provider.exceptions import LlmError
from sake.session import SessionRecord

_log = logging.getLogger(__name__)

__all__ = ["CommandResult", "SlashCommandRouter"]


class SlashCommandRouter:
    """Route slash commands to app services and declarative frontend effects."""

    def __init__(
        self,
        runtime: AgentSession,
        ask_user: AskUser = auto_deny,
        *,
        host: object | None = None,
        active_session_id: str | None = None,
        frontend: FrontendKind = "headless",
        picker: ChoicePicker | None = None,
    ) -> None:
        self.runtime = runtime
        self.ask_user = ask_user
        self.host = host
        self.active_session_id = active_session_id
        self.frontend: FrontendKind = frontend
        self.picker = picker

    def _has_interactive_frontend(self) -> bool:
        return self.frontend in ("tui", "inline")

    async def run(self, line: str) -> CommandResult:
        """Run one slash command line."""
        tokens = line.strip().split(maxsplit=1)
        command = tokens[0][1:] if tokens and tokens[0].startswith("/") else ""
        args = tokens[1].split() if len(tokens) > 1 else []
        if (gated := swarm_gate(self, command, args)) is not None:
            return gated
        if command.startswith("skill:"):
            return self._invoke_skill(
                command[len("skill:") :], tokens[1] if len(tokens) > 1 else ""
            )
        entry = COMMANDS.get(command)
        if entry is not None:
            return await getattr(self, entry.method)(args)
        template = self.runtime.commands.get(command)
        if template is not None:
            return CommandResult("", prompt=template.expand(args))
        if (current := RENAMED.get(command)) is not None:
            return await getattr(self, COMMANDS[current].method)(args)
        return CommandResult(f"Unknown command: /{command}. Run /help.")

    async def _cmd_help(self, args: list[str]) -> CommandResult:
        text = format_help(
            args, frontend=self.frontend, custom_commands=self.runtime.commands
        )
        return CommandResult(text)

    async def _cmd_quit(self, _args: list[str]) -> CommandResult:
        return CommandResult("bye", should_quit=True)

    async def _cmd_theme(self, args: list[str]) -> CommandResult:
        if self.frontend == "tui":
            name = args[0] if args else None
            return CommandResult("", effect=SwitchThemeEffect(name=name))
        return CommandResult("Themes are only available in the interactive TUI.")

    async def _cmd_editor(self, _args: list[str]) -> CommandResult:
        if self._has_interactive_frontend():
            return CommandResult("", effect=OpenEditorEffect())
        return CommandResult("Editor is only available in the interactive TUI/Inline.")

    async def _cmd_expand(self, args: list[str]) -> CommandResult:
        if self.frontend != "inline":
            return CommandResult("/expand is only available in --inline mode.")
        idx: int | None = None
        if args:
            try:
                idx = int(args[0])
            except ValueError:
                return CommandResult("Usage: /expand [index]")
        return CommandResult("", effect=ExpandToolEffect(index=idx))

    async def _cmd_sidebar(self, args: list[str]) -> CommandResult:
        return handle_sidebar(self, args)

    async def _cmd_provider(self, args: list[str]) -> CommandResult:
        return await handle_provider(self, args)

    async def _cmd_model(self, args: list[str]) -> CommandResult:
        return await handle_model(self, args)

    async def _cmd_effort(self, args: list[str]) -> CommandResult:
        return await handle_effort(self, args)

    async def _cmd_models(self, args: list[str]) -> CommandResult:
        return await handle_models(self, args)

    async def _cmd_roles(self, args: list[str]) -> CommandResult:
        return await handle_roles(self, args)

    async def _available_models(self, profile: str) -> list[str]:
        return await available_models(self, profile)

    async def _cmd_skills(self, _args: list[str]) -> CommandResult:
        if not self.runtime.skills:
            return CommandResult(
                "No skills found. Add <name>/SKILL.md under ~/.claude/skills, "
                "~/.agents/skills, ~/.agent/skills, ~/.sake/skills, or "
                "<workspace>/.sake/skills."
            )
        lines = ["Run /skill:<name> [args] to invoke a skill directly.", ""]
        for skill in self.runtime.skills:
            tags = ""
            if skill.hidden:
                tags += "[hidden] "
            if skill.disable_model_invocation:
                tags += "[manual] "
            lines.append(f"  {skill.name}  {tags}{skill.description}".rstrip())
        return CommandResult("\n".join(lines))

    def _invoke_skill(self, name: str, args: str) -> CommandResult:
        if not name:
            return CommandResult("Usage: /skill:<name> [args]")
        skill = find_skill(self.runtime.skills, name)
        if skill is None:
            return CommandResult(
                f"Unknown skill: {name}. Run /skills to list available skills."
            )
        try:
            return CommandResult("", prompt=load_skill_prompt(skill, args))
        except OSError:
            return CommandResult(f"Cannot read skill {name}: {skill.path}")

    async def _cmd_skill(self, args: list[str]) -> CommandResult:
        return await handle_skill(self, args)

    async def _cmd_reload(self, _args: list[str]) -> CommandResult:
        return CommandResult(self.runtime.reload_extensions())

    async def _cmd_mcp(self, args: list[str]) -> CommandResult:
        return await handle_mcp(self, args)

    async def _cmd_sessions(self, _args: list[str]) -> CommandResult:
        if self._has_interactive_frontend():
            return CommandResult("", effect=ResumeSessionEffect(session_id=None))
        sessions = self.runtime.store.list()
        if not sessions:
            return CommandResult("No sessions.")
        return CommandResult(
            "\n".join(
                f"{meta.id}  {meta.title}  {meta.profile or '-'}@{meta.model or '-'}"
                for meta in sessions
            )
        )

    async def _cmd_profile(self, args: list[str]) -> CommandResult:
        if self._has_interactive_frontend():
            name = args[0] if args else None
            return CommandResult("", effect=SwitchProfileEffect(name=name))
        from sake.profile import ProfileRegistry

        registry = ProfileRegistry.discover(self.runtime.workspace)
        names = registry.names()
        if not names:
            return CommandResult("No agent personas found.")
        lines = [f"{'* ' if n == 'coding' else '  '}{n}" for n in names]
        return CommandResult(
            "Available agent personas (* = default):\n" + "\n".join(lines)
        )

    def _start_fresh_session(self) -> SessionRecord:
        record = self.runtime.store.create(
            cwd=self.runtime.workspace,
            profile=self.runtime.profile,
            model=self.runtime.model,
        )
        self.runtime.replace_record(record)
        return record

    def _apply_headless(self, result: CommandResult) -> CommandResult:
        applied = apply_headless_effect(self.runtime, self.host, result)
        assert isinstance(applied, CommandResult)
        self.active_session_id = self.runtime.record.meta.id
        return applied

    async def _cmd_new(self, _args: list[str]) -> CommandResult:
        if self._has_interactive_frontend():
            return CommandResult("", effect=NewSessionEffect())
        if self.host is not None:
            return self._apply_headless(CommandResult("", effect=NewSessionEffect()))
        record = self._start_fresh_session()
        self.active_session_id = record.meta.id
        return CommandResult(f"New session: {record.meta.id}")

    async def _cmd_clear(self, _args: list[str]) -> CommandResult:
        if self._has_interactive_frontend():
            return CommandResult("", effect=ClearSessionEffect())
        if self.host is not None:
            return self._apply_headless(CommandResult("", effect=ClearSessionEffect()))
        record = self._start_fresh_session()
        self.active_session_id = record.meta.id
        return CommandResult("Conversation cleared — fresh session.")

    async def _cmd_resume(self, args: list[str]) -> CommandResult:
        if not args:
            if self._has_interactive_frontend():
                return CommandResult("", effect=ResumeSessionEffect(session_id=None))
            return CommandResult("Usage: /resume <session-id>")
        session_id = args[0]
        if self._has_interactive_frontend():
            return CommandResult("", effect=ResumeSessionEffect(session_id=session_id))
        try:
            record = self.runtime.store.load(session_id)
        except (FileNotFoundError, ValueError):
            return CommandResult(f"Session not found: {session_id}")
        if self.host is not None:
            return self._apply_headless(
                CommandResult("", effect=ResumeSessionEffect(session_id=session_id))
            )
        self.runtime.replace_record(record)
        self.active_session_id = record.meta.id
        return CommandResult(f"Resumed session: {record.meta.id}")

    async def _cmd_checkpoint(self, args: list[str]) -> CommandResult:
        return handle_checkpoint(self, args)

    async def _cmd_rewind(self, args: list[str]) -> CommandResult:
        return await handle_rewind(self, args)

    def _resolve_rewind_target(self, value: str) -> int | None:
        if value.isdigit():
            return int(value)
        return self.runtime.session.tape.resolve_label(value)

    async def _cmd_rename(self, args: list[str]) -> CommandResult:
        return handle_rename(self, args)

    async def _cmd_export(self, _args: list[str]) -> CommandResult:
        return CommandResult(export_markdown(self.runtime))

    async def _cmd_fork(self, _args: list[str]) -> CommandResult:
        return handle_fork(self)

    async def _cmd_compact(self, args: list[str]) -> CommandResult:
        return CommandResult(await self.runtime.compact(focus=" ".join(args)))

    async def _cmd_handoff(self, args: list[str]) -> CommandResult:
        return await handle_handoff(self, args)

    async def _cmd_doctor(self, _args: list[str]) -> CommandResult:
        return CommandResult(self.runtime.doctor())

    async def _cmd_audit(self, _args: list[str]) -> CommandResult:
        return CommandResult(self.runtime.audit())

    async def _cmd_context(self, _args: list[str]) -> CommandResult:
        return CommandResult(context_view(self.runtime))

    async def _cmd_memory(self, args: list[str]) -> CommandResult:
        if not args:
            return CommandResult(await self.runtime.memory_view())
        action, *rest = args
        scope = "global" if rest[:1] == ["--global"] else "project"
        rest = rest[1:] if scope == "global" else rest
        if action == "search" and rest:
            return CommandResult(await self.runtime.memory_search(" ".join(rest)))
        if action == "add" and len(rest) >= 2:
            return CommandResult(
                await self.runtime.memory_add(rest[0], " ".join(rest[1:]), scope=scope)
            )
        if action == "forget" and len(rest) == 1:
            return CommandResult(await self.runtime.memory_forget(rest[0], scope=scope))
        if action == "reindex" and not rest:
            return CommandResult(await self.runtime.memory_reindex())
        if action == "audit" and scope == "project" and rest in ([], ["--fix"]):
            return CommandResult(
                await self.runtime.memory_audit(fix=(rest == ["--fix"]))
            )
        if action == "review" and scope == "project":
            if not rest:
                return CommandResult(await _mm.memory_review_list(self.runtime))
            if rest[0] == "discard" and len(rest) == 2 and not rest[1].startswith("-"):
                return CommandResult(
                    await _mm.memory_review_discard(self.runtime, rest[1])
                )
            if rest[0] == "adopt" and (parsed := _mm.parse_review_adopt_args(rest[1:])):
                cid, overwrite = parsed
                msg = await _mm.memory_review_adopt(
                    self.runtime, cid, overwrite=overwrite
                )
                return CommandResult(msg)
        if (
            action == "dream"
            and scope == "project"
            and rest in ([], ["--apply"], ["--force"])
        ):
            res = await _mm.memory_dream(
                self.runtime, apply=rest == ["--apply"], force=rest == ["--force"]
            )
            return CommandResult(res)
        return CommandResult(f"Usage: {COMMANDS['memory'].signature}")

    async def _cmd_login(self, args: list[str]) -> CommandResult:
        if not args and self._has_interactive_frontend():
            return CommandResult("", effect=OpenLoginWizardEffect())
        if len(args) < 4:
            return CommandResult(
                "Usage: /login <provider> <kind> <api-key> <model> [base-url]"
            )
        name, provider_type, api_key, model, *rest = args
        base_url = rest[0] if rest else None
        try:
            await auth.login(name, provider_type, base_url=base_url, api_key=api_key)
            auth.select_model(name, model)
            self.runtime.switch_provider(
                auth.current_client(), profile=name, model=model
            )
        except LlmError as exc:
            _log.exception(
                "Login failed for profile=%s provider=%s", name, provider_type
            )
            return CommandResult(
                f"Login failed: {exc}. Check the api-key, base-url, and provider type."
            )
        return CommandResult(f"Logged in as {name}@{model}")

    async def _cmd_switch(self, args: list[str]) -> CommandResult:
        return await handle_switch(self, args)

    async def _pick_model(self, profile: str) -> str:
        return await pick_model_for_profile(self, profile)

    async def _cmd_goal(self, args: list[str]) -> CommandResult:
        return await handle_goal(self, args)

    async def _cmd_run(self, args: list[str]) -> CommandResult:
        return await handle_run(self, args)

    async def _cmd_compose(self, args: list[str]) -> CommandResult:
        return await handle_compose(self, args)

    async def _cmd_task(self, args: list[str]) -> CommandResult:
        return await handle_task(self, args)

    async def _cmd_subagent(self, args: list[str]) -> CommandResult:
        return await handle_subagent(self, args)

    async def _cmd_evolve(self, args: list[str]) -> CommandResult:
        return await handle_evolve(self, args)

    async def _cmd_codemode(self, args: list[str]) -> CommandResult:
        return await handle_codemode(self, args)

    async def _cmd_context_mode(self, args: list[str]) -> CommandResult:
        return await handle_context_mode(self, args)

    async def _cmd_swarm(self, args: list[str]) -> CommandResult:
        return await handle_swarm(self, args)

    async def _cmd_feedback(self, args: list[str]) -> CommandResult:
        return await handle_feedback(self, args)

    async def _cmd_stats(self, args: list[str]) -> CommandResult:
        return await handle_stats(self, args)

    async def _cmd_cache(self, args: list[str]) -> CommandResult:
        if args not in ([], ["--all"]):
            return CommandResult("Usage: /cache [--all]")
        return CommandResult(cache_view(self.runtime, lifetime=bool(args)))

    async def _cmd_changelog(self, _args: list[str]) -> CommandResult:
        return CommandResult(format_changelog_view())

    async def _cmd_add_dir(self, args: list[str]) -> CommandResult:
        return await handle_add_dir(self, args)

    async def _cmd_mode(self, args: list[str]) -> CommandResult:
        return await handle_mode(self, args)

    async def _cmd_config(self, args: list[str]) -> CommandResult:
        return await handle_config(self, args)

    async def _cmd_voice(self, args: list[str]) -> CommandResult:
        return await handle_voice(self, args)

    async def _cmd_statusline(self, args: list[str]) -> CommandResult:
        return await handle_statusline(self, args)
