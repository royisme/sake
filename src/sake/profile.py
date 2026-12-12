"""Agent profile — a directory-backed identity injected over the capability.

A profile is: ``PromptPack (soul.md) + tool allow-list + optional model/role
overrides``, all injected at build time by ``build_app_runtime``. The engine
(harness, runtime, loop) never imports this module.

Two ``profile`` concepts are kept disambiguated by type:

- ``Prefs.profile`` — a provider/auth profile string (unchanged everywhere).
- ``AgentProfile`` — the C-P directory profile (this module).
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AgentProfile:
    """A directory-backed agent profile.

    All override fields default to ``None``, which means "use the system
    default" — so the built-in implicit ``coding`` profile is a no-op and
    today's behaviour is fully preserved when ``profile=None`` is passed to
    ``build_app_runtime``.
    """

    name: str
    workspace: Path
    dir: Path | None = None
    """Profile directory (soul.md / profile.toml).  None → workspace root."""

    tools: frozenset[str] | None = None
    """Tool allow-list; ``None`` → all capability tools enabled."""

    model: str | None = None
    """Model override; ``None`` → use ``Prefs.model``."""

    role_models: Mapping[str, str] | None = None
    """Role-slot overrides; ``None`` → use ``Prefs.role_models``."""

    disabled_skills: frozenset[str] | None = None
    """Skills to disable on top of the Prefs-level set; ``None`` → no
    additional disables beyond what ``Prefs.disabled_skills`` says."""

    @classmethod
    def from_dir(cls, workspace: Path | str) -> AgentProfile:
        """Build a profile from a workspace directory path.

        Preserves the server path semantics: ``name = dir.name``, no
        overrides.  This is the path ``SessionManager`` uses.
        """
        path = Path(workspace).resolve()
        return cls(workspace=path, name=path.name)


def _load_profile_from_dir(
    name: str, workspace: Path, profile_dir: Path
) -> AgentProfile:
    """Load an ``AgentProfile`` from ``profile_dir``, parsing ``profile.toml``."""
    toml_path = profile_dir / "profile.toml"
    tools: frozenset[str] | None = None
    model: str | None = None
    role_models: Mapping[str, str] | None = None
    disabled_skills: frozenset[str] | None = None

    if toml_path.exists():
        with toml_path.open("rb") as fh:
            data = tomllib.load(fh)
        raw_tools = data.get("tools")
        if raw_tools is not None:
            tools = frozenset(str(t) for t in raw_tools)
        raw_model = data.get("model")
        if raw_model is not None:
            model = str(raw_model)
        raw_role_models = data.get("role_models")
        if raw_role_models is not None:
            role_models = {str(k): str(v) for k, v in raw_role_models.items()}
        raw_disabled_skills = data.get("disabled_skills")
        if raw_disabled_skills is not None:
            disabled_skills = frozenset(str(s) for s in raw_disabled_skills)

    return AgentProfile(
        name=name,
        workspace=workspace,
        dir=profile_dir,
        tools=tools,
        model=model,
        role_models=role_models,
        disabled_skills=disabled_skills,
    )


class ProfileRegistry:
    """Discovers and vends ``AgentProfile`` objects.

    Discovery sources (lowest → highest priority on name conflict):

    1. Synthetic built-in ``coding`` = today's no-op profile (``dir=None``,
       no overrides).
    2. Packaged built-in directories under ``src/sake/profiles/<name>/``
       (shipped in the wheel).
    3. Workspace directories under ``<workspace>/.sake/profiles/<name>/``
       (per-project, opt-in by presence).

    Workspace wins over packaged on name conflict; both override the synthetic
    ``coding`` only if a directory literally named ``coding`` exists.
    """

    _SYNTHETIC_CODING = "coding"

    def __init__(self, profiles: dict[str, AgentProfile]) -> None:
        self._profiles = profiles

    @classmethod
    def discover(cls, workspace: Path) -> ProfileRegistry:
        """Build a registry by scanning built-in and workspace profile dirs."""
        profiles: dict[str, AgentProfile] = {}

        # 1. Synthetic built-in default.
        profiles[cls._SYNTHETIC_CODING] = AgentProfile(
            name=cls._SYNTHETIC_CODING,
            workspace=workspace,
        )

        # 2. Packaged built-in profiles.
        builtin_root = Path(__file__).parent / "profiles"
        if builtin_root.is_dir():
            for entry in sorted(builtin_root.iterdir()):
                if entry.is_dir():
                    profiles[entry.name] = _load_profile_from_dir(
                        entry.name, workspace, entry
                    )

        # 3. Workspace profiles — win on conflict.
        ws_root = workspace / ".sake" / "profiles"
        if ws_root.is_dir():
            for entry in sorted(ws_root.iterdir()):
                if entry.is_dir():
                    profiles[entry.name] = _load_profile_from_dir(
                        entry.name, workspace, entry
                    )

        return cls(profiles)

    def get(self, name: str) -> AgentProfile:
        """Return the profile for ``name``; raise ``KeyError`` if unknown."""
        try:
            return self._profiles[name]
        except KeyError as exc:
            msg = f"unknown profile: {name!r}"
            raise KeyError(msg) from exc

    def names(self) -> list[str]:
        """Return all registered profile names, sorted."""
        return sorted(self._profiles)
