"""User state under ``~/.sake/``: global auth/prefs + per-project state.

Layout::

    ~/.sake/                       # SAKE_HOME overrides
      auth.json                    # provider credentials (base_url, api_key), mode 0600
      settings.json                # GLOBAL default prefs (profile + model)
      projects/<encoded-path>/     # per-project state, keyed by resolved workspace
        trust.json                 # this directory's trust decision
        settings.json              # project overrides (disabled_skills, model, ...)
        sessions/                  # one append-only tape per session
      memory/                      # cross-project durable lessons (SAKE_GLOBAL_MEMORY)
      cache/                       # regenerated/derived data (model-list cache, ...)
      compose/<version>/           # extracted bundled compose skills

A single dot-dir holds everything — the same convention codex/hermes use.
Skills/commands live in the workspace's own ``.sake/`` (checked into the repo);
trust + sessions deliberately live OUT of the workspace so a cloned repo cannot
self-trust or leak session transcripts. See ``docs/design/architecture.md``.
"""

import os
import re
import tempfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

from pydantic import AliasChoices, BaseModel, Field, model_validator

from sake.statusline_config import StatusLinePrefs, merge_status_line
from sake.voice_config import VoicePrefs, VoiceService, merge_voice

_CRON_VALIDATION_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)

DEFAULT_SESSION_MAX_STEPS = 60

# Same values as ``ReasoningLevel``, which would pull the provider SDKs in here.
EffortLevel = Literal["none", "low", "medium", "high", "xhigh", "max"]


def config_dir() -> Path:
    """Return the sake home (``~/.sake`` by default), creating it with mode 0o700.

    ``SAKE_HOME`` overrides the path.
    """
    if home := os.environ.get("SAKE_HOME"):
        root = Path(home)
    else:
        root = Path.home() / ".sake"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and os.access(root, os.W_OK):
        root.chmod(0o700)
    return root


def cache_dir() -> Path:
    """Return ``~/.sake/cache``, creating it.

    Holds regenerated/derived data sake writes itself — the model-list TTL
    cache today. Honors ``SAKE_HOME`` via :func:`config_dir`, so all state
    lives under the single dot-dir (the same convention codex/hermes use) rather
    than a second XDG data root.
    """
    # ponytail: single root ~/.sake/ holds everything; no LRU/eviction here —
    # caches are small and a stale entry just triggers one re-fetch.
    path = config_dir() / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def global_memory_dir() -> Path:
    """Return the cross-project memory root (``~/.sake/memory``), creating it.

    ``SAKE_GLOBAL_MEMORY`` overrides the path; otherwise it lives under
    :func:`config_dir`, so ``SAKE_HOME`` isolates it in tests. Layout mirrors the
    per-project store (``lessons/``, ``MEMORY.md``).
    """
    override = os.environ.get("SAKE_GLOBAL_MEMORY")
    path = Path(override) if override else config_dir() / "memory"
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_dir(workspace: Path | str) -> Path:
    """Return ``~/.sake/projects/<encoded-workspace>``, creating it.

    The workspace's resolved absolute path is encoded by replacing separators
    with ``-`` (e.g. ``/Users/roy/proj`` -> ``-Users-roy-proj``), so each
    directory gets a stable, collision-free home for its trust + sessions.
    """
    encoded = str(Path(workspace).resolve()).replace(os.sep, "-")
    path = config_dir() / "projects" / encoded
    path.mkdir(parents=True, exist_ok=True)
    return path


class Profile(BaseModel):
    """One user-named provider configuration.

    ``provider`` is the *type* (openai / anthropic / google); the dict key in
    :class:`Auth` is the user-chosen name (e.g. ``openrouter``, ``local``).
    """

    provider: str
    base_url: str | None = None
    api_key: str | None = None
    models: list[str] = Field(default_factory=list)
    context_window: int | None = None
    model_windows: dict[str, int] = Field(default_factory=dict)


_TOKEN_COUNT_RE = re.compile(r"^\s*(\d+(?:[,_]\d+)*(?:\.\d+)?)\s*([kKmM]?)\s*$")
_TOKEN_MULTIPLIERS: dict[str, int] = {"": 1, "k": 1_000, "m": 1_000_000}


def parse_token_count(raw: str) -> int:
    """Parse a positive token count such as ``'128k'``, ``'1m'``, or ``'200000'``."""
    match = _TOKEN_COUNT_RE.match(raw)
    if match is None:
        msg = f"Invalid token count: {raw!r}"
        raise ValueError(msg)
    number_text, suffix = match.groups()
    normalized = number_text.replace(",", "").replace("_", "")
    if not suffix and "." in normalized:
        msg = f"Token count must be a whole number: {raw!r}"
        raise ValueError(msg)
    scaled = Decimal(normalized) * _TOKEN_MULTIPLIERS[suffix.lower()]
    if scaled <= 0 or scaled != int(scaled):
        msg = f"Token count must be a positive integer: {raw!r}"
        raise ValueError(msg)
    return int(scaled)


def format_token_count(tokens: int) -> str:
    """Format a token count compactly (e.g. ``300_000`` -> ``'300k'``)."""
    if tokens >= 1_000_000:
        if tokens % 1_000_000 == 0:
            return f"{tokens // 1_000_000}m"
        if tokens % 100_000 == 0:
            return f"{tokens / 1_000_000:.1f}m"
        return f"{tokens // 1_000}k"
    if tokens >= 1_000:
        if tokens % 1_000 == 0:
            return f"{tokens // 1_000}k"
        return f"{tokens / 1_000:.1f}k"
    return str(tokens)


class Auth(BaseModel):
    """All saved profiles, keyed by the user-chosen profile name."""

    profiles: dict[str, Profile] = Field(default_factory=dict)
    # auth.json is 0600 while prefs files are not, so the bot token belongs here.
    telegram_bot_token: str | None = None
    voice_services: dict[str, VoiceService] = Field(default_factory=dict)


class JobConfig(BaseModel):
    """Configuration for one scheduled synthetic turn.

    Maps 1-to-1 onto ``sake.host.scheduler.Job``; the host layer stays
    config-free, so the translation happens at the composition root.
    """

    name: str
    session_id: str
    prompt: str
    trigger: Literal["interval", "heartbeat", "cron"] = "interval"
    interval_seconds: float = Field(default=0.0, ge=0)
    source: str = "heartbeat"
    cron: str | None = None
    misfire_policy: Literal["skip", "fire_once"] = "skip"

    @model_validator(mode="after")
    def _validate_schedule(self) -> Self:
        if self.trigger == "cron":
            if not self.cron or not self.cron.strip():
                raise ValueError("cron expression is required when trigger='cron'")
            from sake.host.cron import CronExpression

            CronExpression.parse(self.cron).next_fire(_CRON_VALIDATION_EPOCH)
        elif self.interval_seconds <= 0:
            raise ValueError(
                "interval_seconds must be positive for interval and heartbeat triggers"
            )
        return self


class TelegramPolicy(BaseModel):
    """Channel-level admission policy for the Telegram channel (C-C Slice 3).

    Follows the ``JobConfig`` pattern: stored in prefs, merged in
    :func:`effective_prefs`, overridden by env at the composition root.
    """

    allowed_users: list[int] = Field(default_factory=list)
    group_allowed_chats: list[int] = Field(default_factory=list)
    group_allow_all_members: bool = False
    require_mention: bool = True
    allow_bots: bool = False


class Prefs(BaseModel):
    """Provider selection + per-scope settings.

    Used for both the global defaults and a project's overrides. ``None`` /
    empty fields mean "unset here, fall back" — see :func:`effective_prefs`.
    """

    profile: str | None = None
    model: str | None = None
    # Model-role slots → model spec (``<profile>@<model>`` or bare id). The
    # ``default`` slot is the main ``model`` above; the rest are optional and
    # fall back to it when unset. See :mod:`sake.roles`.
    role_models: dict[str, str] = Field(default_factory=dict)
    disabled_skills: list[str] = Field(default_factory=list)
    idle_compact_at_tokens: int | None = None
    # Optional step cap per loop run. ``None`` inherits global prefs / caller default.
    max_steps: int | None = Field(default=None, ge=1)
    # Compaction strategy knobs (see docs/design/compaction-strategies.md). All
    # ``None`` → harness defaults (LLM compactor, fixed token trigger, no prune).
    compactor: Literal["llm", "extract"] | None = None
    compact_mode: Literal["sake", "codex", "claude"] | None = None
    compact_at_context_fraction: float | None = None
    prune_tool_output: bool | None = None
    # Effort level saved per model id by /effort. Global-only, like the theme.
    model_effort: dict[str, EffortLevel] = Field(default_factory=dict)
    # TUI color theme (a Textual theme name). Global-only: it follows the user's
    # terminal, not the project, so it stays out of effective_prefs.
    theme: str | None = None
    # Copy text as soon as the mouse selects it; unset means on. Global-only too.
    copy_on_select: bool | None = None
    # C-S Slice 2: scheduled synthetic turns. Empty = scheduler off (default).
    # Project value takes priority if non-empty, else global value.
    scheduler_jobs: list[JobConfig] = Field(default_factory=list)
    # C-C Slice 3: Telegram channel admission policy. None = unset; project
    # wins wholesale (no per-field merge) in effective_prefs.
    telegram: TelegramPolicy | None = None
    # Extra skill roots (``~``-expanded; relative paths resolve against the
    # workspace), searched after the global roots. Global + project lists are
    # concatenated (deduped) in :func:`effective_prefs`.
    skill_paths: list[str] = Field(default_factory=list)
    prompt_suggestions: bool | None = None
    memory_selector: bool | None = None
    memory_extractor: bool | None = None
    codemode: Literal["off", "on", "only"] | None = None
    context_mode: Literal["off", "on"] | None = None
    # Web search and page reading; ``None`` means on.
    web_tools: bool | None = None
    voice: VoicePrefs | None = None
    # Claude Code's spelling is accepted so its settings block can be pasted.
    status_line: StatusLinePrefs | None = Field(
        default=None, validation_alias=AliasChoices("status_line", "statusLine")
    )


def global_skills_dir() -> Path:
    """Legacy ``~/.agent/skills`` root; see :func:`global_skills_dirs` for the list.

    Kept for callers that want a single path. Read-only discovery source, never
    created here — absent simply means no global skills. ``SAKE_GLOBAL_SKILLS``
    overrides it.
    """
    override = os.environ.get("SAKE_GLOBAL_SKILLS")
    return Path(override) if override else Path.home() / ".agent" / "skills"


def global_skills_dirs() -> list[Path]:
    """Global skill roots, low-to-high precedence.

    ``SAKE_GLOBAL_SKILLS`` replaces the whole list with that one directory (test
    isolation). Otherwise: the Agent Skills standard ``~/.claude/skills`` and
    ``~/.agents/skills``, the legacy ``~/.agent/skills``, then ``~/.sake/skills``.
    None are created here — absent simply means no skills there.
    """
    if override := os.environ.get("SAKE_GLOBAL_SKILLS"):
        return [Path(override)]
    home = Path.home()
    return [
        home / ".claude" / "skills",
        home / ".agents" / "skills",
        home / ".agent" / "skills",
        config_dir() / "skills",
    ]


def _auth_path() -> Path:
    return config_dir() / "auth.json"


def _prefs_path() -> Path:
    return config_dir() / "settings.json"


def load_auth() -> Auth:
    """Load saved credentials, or an empty store if none exist."""
    path = _auth_path()
    if not path.exists():
        return Auth()
    return Auth.model_validate_json(path.read_text(encoding="utf-8"))


def _write_atomic(path: Path, payload: str) -> None:
    """Replace ``path`` in one step; the new file is readable by its owner only.

    ``mkstemp`` creates the file as 0600, so a crash mid-write leaves the old
    file intact and never a half-written or world-readable one.
    """
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_auth(auth: Auth) -> None:
    """Persist credentials atomically with owner-only permissions."""
    _write_atomic(_auth_path(), auth.model_dump_json(indent=2))


def load_prefs() -> Prefs:
    """Load the GLOBAL default prefs (provider/model selection)."""
    path = _prefs_path()
    if not path.exists():
        return Prefs()
    return Prefs.model_validate_json(path.read_text(encoding="utf-8"))


def save_prefs(prefs: Prefs) -> None:
    """Persist the GLOBAL default prefs."""
    _write_atomic(_prefs_path(), prefs.model_dump_json(indent=2))


def load_project_prefs(workspace: Path | str) -> Prefs:
    """Load a project's override prefs, or empty if none saved yet."""
    path = project_dir(workspace) / "settings.json"
    if not path.exists():
        return Prefs()
    return Prefs.model_validate_json(path.read_text(encoding="utf-8"))


def save_project_prefs(workspace: Path | str, prefs: Prefs) -> None:
    """Persist a project's override prefs."""
    path = project_dir(workspace) / "settings.json"
    _write_atomic(path, prefs.model_dump_json(indent=2))


def effective_prefs(workspace: Path | str) -> Prefs:
    """Merge project overrides over global defaults: project -> global -> default.

    Scalars (profile/model/idle threshold) take the project value when set, else
    the global one. ``disabled_skills`` is the UNION (disabled globally OR in this
    project = disabled here).
    """
    g = load_prefs()
    p = load_project_prefs(workspace)
    return Prefs(
        profile=p.profile or g.profile,
        model=p.model or g.model,
        # Per-slot merge: a project can override individual slots while still
        # inheriting the global assignments for the rest.
        role_models={**g.role_models, **p.role_models},
        disabled_skills=sorted(set(g.disabled_skills) | set(p.disabled_skills)),
        idle_compact_at_tokens=(
            p.idle_compact_at_tokens
            if p.idle_compact_at_tokens is not None
            else g.idle_compact_at_tokens
        ),
        max_steps=p.max_steps if p.max_steps is not None else g.max_steps,
        compactor=p.compactor or g.compactor,
        compact_mode=p.compact_mode or g.compact_mode,
        compact_at_context_fraction=(
            p.compact_at_context_fraction
            if p.compact_at_context_fraction is not None
            else g.compact_at_context_fraction
        ),
        prune_tool_output=(
            p.prune_tool_output
            if p.prune_tool_output is not None
            else g.prune_tool_output
        ),
        scheduler_jobs=p.scheduler_jobs or g.scheduler_jobs,
        telegram=p.telegram if p.telegram is not None else g.telegram,
        skill_paths=list(dict.fromkeys([*g.skill_paths, *p.skill_paths])),
        prompt_suggestions=(
            p.prompt_suggestions
            if p.prompt_suggestions is not None
            else g.prompt_suggestions
        ),
        memory_selector=(
            p.memory_selector if p.memory_selector is not None else g.memory_selector
        ),
        memory_extractor=(
            p.memory_extractor if p.memory_extractor is not None else g.memory_extractor
        ),
        codemode=p.codemode if p.codemode is not None else g.codemode,
        context_mode=p.context_mode if p.context_mode is not None else g.context_mode,
        web_tools=p.web_tools if p.web_tools is not None else g.web_tools,
        voice=merge_voice(g.voice, p.voice),
        status_line=merge_status_line(g.status_line, p.status_line),
    )


def skill_roots(workspace: Path, prefs: Prefs | None = None) -> list[Path]:
    """All skill roots for ``workspace``, low-to-high precedence (later wins).

    :func:`global_skills_dirs`, then ``prefs.skill_paths``, then the workspace's
    own ``.claude``, ``.agents`` and ``.sake`` skill dirs.
    """
    resolved = prefs if prefs is not None else effective_prefs(workspace)
    roots = [
        *global_skills_dirs(),
        *(workspace / Path(raw).expanduser() for raw in resolved.skill_paths),
    ]
    roots.extend(
        workspace / dot_dir / "skills" for dot_dir in (".claude", ".agents", ".sake")
    )
    return roots


def _env_max_steps() -> int | None:
    """Parse ``SAKE_MAX_STEPS``: ``0`` = unlimited, ``None`` = unset/invalid."""
    raw = os.environ.get("SAKE_MAX_STEPS")
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if cleaned in ("0", "none", "unlimited"):
        return 0
    try:
        value = int(cleaned)
    except ValueError:
        return None
    return value if value >= 1 else None


def effective_max_steps(
    workspace: Path | str,
    prefs: Prefs | None = None,
    *,
    default: int | None = DEFAULT_SESSION_MAX_STEPS,
) -> int | None:
    """Resolve the session step cap: env -> project -> global -> default."""
    env_value = _env_max_steps()
    if env_value is not None:
        return None if env_value == 0 else env_value
    resolved = prefs if prefs is not None else effective_prefs(workspace)
    return resolved.max_steps if resolved.max_steps is not None else default


class Trust(BaseModel):
    """One directory's trust decision (lives in that project's dir)."""

    trusted: bool = False
    workspace: str | None = None


def _project_trust_path(workspace: Path | str) -> Path:
    return project_dir(workspace) / "trust.json"


def trust_decision(workspace: Path | str) -> bool | None:
    """Return the saved trust decision, or None if unseen or mismatched."""
    path = _project_trust_path(workspace)
    try:
        trust = Trust.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    resolved = str(Path(workspace).resolve())
    if trust.workspace is None or trust.workspace != resolved:
        return None
    return trust.trusted


def record_trust(workspace: Path | str, *, trusted: bool) -> None:
    """Persist a trust decision for ``workspace`` (out of the workspace itself)."""
    path = _project_trust_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = Trust(
        trusted=trusted,
        workspace=str(Path(workspace).resolve()),
    ).model_dump_json(indent=2)
    _write_atomic(path, payload)
