"""Workspace-scoped extensions: commands, skills, and trusted code modules.

Both are discovered under ``<workspace>/.sake/`` and wired in ``app/build.py``.
See ``docs/design/extensibility.md`` for the design and security boundary.
"""

from sake.app.extensions.builtins import BUILTIN_EXTENSIONS
from sake.app.extensions.manager import ExtensionManager, SetupFn
from sake.app.extensions.models import (
    CommandTemplate,
    ExtensionAPI,
    ExtensionContext,
    ExtensionDiagnostic,
    ExtensionLoadResult,
    Skill,
)
from sake.app.extensions.skills import (
    _SkillInput,
    discover_skills,
    find_skill,
    format_skill_payload,
    load_commands,
    load_skill_prompt,
    load_skills,
    loadable_skills,
    make_skill_tool,
    parse_frontmatter,
    skills_menu,
    visible_skills,
)
from sake.app.extensions.tool_factories import (
    SubagentSpawner,
    _TaskInput,
    make_subagent_tool,
    make_task_tool,
)

__all__ = [
    "BUILTIN_EXTENSIONS",
    "CommandTemplate",
    "ExtensionAPI",
    "ExtensionContext",
    "ExtensionDiagnostic",
    "ExtensionLoadResult",
    "ExtensionManager",
    "SetupFn",
    "Skill",
    "SubagentSpawner",
    "_SkillInput",
    "_TaskInput",
    "discover_skills",
    "find_skill",
    "format_skill_payload",
    "load_commands",
    "load_skill_prompt",
    "load_skills",
    "loadable_skills",
    "make_skill_tool",
    "make_subagent_tool",
    "make_task_tool",
    "parse_frontmatter",
    "skills_menu",
    "visible_skills",
]
