"""The settings ``/config`` can show and change, and how each one is stored."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from sake import config

Scope = Literal["global", "project"]
Applies = Literal["now", "reload", "restart"]

_ON_OFF = ("on", "off")
_TRUE = frozenset({"on", "true", "yes", "1"})
_FALSE = frozenset({"off", "false", "no", "0"})

APPLIES_NOTE: dict[Applies, str] = {
    "now": "In effect now.",
    "reload": "Run /reload to apply it.",
    "restart": "Applies the next time sake starts.",
}


@dataclass(frozen=True)
class Setting:
    """One editable setting; a dotted key lives in a nested block."""

    key: str
    summary: str
    default: str
    choices: tuple[str, ...] = ()
    applies: Applies = "restart"
    is_list: bool = False
    global_only: bool = False


SETTINGS: tuple[Setting, ...] = (
    Setting("voice.enabled", "Voice input", "on", _ON_OFF, "now"),
    Setting("voice.service", "Speech service in use", "none", applies="now"),
    Setting("voice.language", "Spoken languages, e.g. zh,en", "detect", applies="now"),
    Setting("voice.revise", "Revise transcripts with a model", "on", _ON_OFF, "now"),
    Setting(
        "voice.mode",
        "clean tidies your words; article writes one from them",
        "clean",
        ("clean", "article"),
        "now",
    ),
    Setting("voice.revise_role", "Role slot for clean mode", "fast", applies="now"),
    Setting(
        "voice.article_role", "Role slot for article mode", "default", applies="now"
    ),
    Setting(
        "voice.vocabulary",
        "Names and terms to recognise, comma-separated",
        "none",
        applies="now",
        is_list=True,
    ),
    Setting("voice.key", "Key that starts and stops recording", "ctrl+g"),
    Setting("voice.recorder", "Custom recorder command", "detect", applies="now"),
    Setting("voice.max_seconds", "Longest recording", "300", applies="now"),
    Setting(
        "prompt_suggestions",
        "Suggest the next prompt",
        "on with a fast model",
        _ON_OFF,
        "reload",
    ),
    Setting("memory_selector", "Pick recalled notes with a model", "off", _ON_OFF),
    Setting(
        "memory_extractor", "Stage notes after each turn", "off", _ON_OFF, "reload"
    ),
    Setting("max_steps", "Step limit per run", "60"),
    Setting("compactor", "Compaction engine", "llm", ("llm", "extract")),
    Setting("compact_mode", "Compaction style", "sake", ("sake", "codex", "claude")),
    Setting("compact_at_context_fraction", "Compact at this share of context", "unset"),
    Setting("idle_compact_at_tokens", "Compact when idle above", "unset"),
    Setting("prune_tool_output", "Drop old tool output", "off", _ON_OFF),
    Setting("codemode", "Code Mode", "off", ("off", "on", "only")),
    Setting("web_tools", "Web search and page reading", "on", _ON_OFF, "reload"),
    Setting("context_mode", "Context Mode", "off", _ON_OFF),
    Setting(
        "copy_on_select",
        "Copy text when you select it",
        "on",
        _ON_OFF,
        "now",
        global_only=True,
    ),
    Setting(
        "status_line.command", "Command that prints the status line", "none", (), "now"
    ),
    Setting(
        "status_line.padding", "Extra space beside the status line", "0", (), "now"
    ),
    Setting(
        "status_line.refresh_interval",
        "Also rerun the status line every N seconds",
        "unset",
        (),
        "now",
    ),
    Setting(
        "theme", "Color theme (/theme previews it)", "sake default", global_only=True
    ),
)
BY_KEY = {setting.key: setting for setting in SETTINGS}
# Everything else in the file is managed by its own command (/model, /roles, ...).


def _load(workspace: Path, scope: Scope) -> config.Prefs:
    if scope == "project":
        return config.load_project_prefs(workspace)
    return config.load_prefs()


def _raw(prefs: config.Prefs, key: str) -> Any:
    """Return the stored value, or ``None`` when this scope leaves it unset."""
    node: Any = prefs
    for part in key.split("."):
        node = getattr(node, part, None)
    return None if node == [] else node


def display(value: Any) -> str:
    """Format a stored value the way ``/config set`` accepts it."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def lookup(workspace: Path, setting: Setting) -> tuple[str, str]:
    """Return ``(value, source)``; source is project, global or default."""
    own = (
        None if setting.global_only else _raw(_load(workspace, "project"), setting.key)
    )
    shared = _raw(_load(workspace, "global"), setting.key)
    if setting.is_list and own and shared:
        return display(list(dict.fromkeys([*shared, *own]))), "global + project"
    if own is not None:
        return display(own), "project"
    if shared is not None:
        return display(shared), "global"
    return setting.default, "default"


def _parse(setting: Setting, text: str) -> Any:
    word = text.strip().lower()
    if setting.choices == _ON_OFF:
        word = "on" if word in _TRUE else "off" if word in _FALSE else word
    if setting.choices and word not in setting.choices:
        raise ValueError(f"Choose one of: {', '.join(setting.choices)}")
    if setting.choices == _ON_OFF and setting.key != "context_mode":
        return word == "on"
    if setting.choices:
        return word
    if setting.is_list:
        return [part.strip() for part in text.split(",") if part.strip()]
    return text.strip()


def _validate(setting: Setting, value: Any) -> None:
    if setting.key == "voice.service":
        services = config.load_auth().voice_services
        if value not in services:
            known = ", ".join(services) or "none yet; run /voice setup"
            raise ValueError(f"Unknown speech service {value!r}. Saved: {known}")
    elif setting.key in ("voice.revise_role", "voice.article_role"):
        from sake.roles import ROLE_SLOTS

        if value not in ROLE_SLOTS:
            raise ValueError(f"Choose one of: {', '.join(ROLE_SLOTS)}")


def store(workspace: Path, setting: Setting, text: str | None, scope: Scope) -> None:
    """Validate and save one setting; ``None`` clears it in ``scope``."""
    if scope == "project" and setting.global_only:
        raise ValueError(f"{setting.key} can only be set globally.")
    value = None if text is None else _parse(setting, text)
    if value is not None:
        _validate(setting, value)
    prefs = _load(workspace, scope)
    data = prefs.model_dump(exclude_none=True)
    *parents, leaf = setting.key.split(".")
    node = data
    for part in parents:
        node = node.setdefault(part, {})
    if value is None:
        node.pop(leaf, None)
    else:
        node[leaf] = value
    try:
        updated = config.Prefs.model_validate(data)
    except ValidationError as exc:
        raise ValueError(exc.errors()[0]["msg"]) from exc
    if scope == "project":
        config.save_project_prefs(workspace, updated)
    else:
        config.save_prefs(updated)
