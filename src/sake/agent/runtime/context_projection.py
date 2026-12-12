"""Differential runtime-state projection that keeps the system prompt byte-stable.

The static system prompt is never rebuilt around mutable environment state
(cwd, branch, active goal, modes): doing so would invalidate the provider's
KV-cache prefix on every change. State is instead committed to a
``RuntimeContextProjection``, which renders only what changed as a
``<system-reminder>`` block appended after the tape messages.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

_STATE_FIELDS = (
    "cwd",
    "git_branch",
    "active_profile",
    "active_goal",
    "plan_mode",
    "sandbox_mode",
)
_UNSET = "(unset)"
_INITIAL_HEADING = "Runtime environment:"
_CHANGED_HEADING = "Runtime environment changed:"


class RuntimeContextState(BaseModel):
    """Mutable environment state projected outside the static system prompt."""

    cwd: str | None = None
    git_branch: str | None = None
    active_profile: str | None = None
    active_goal: str | None = None
    plan_mode: bool = False
    sandbox_mode: str | None = None
    extra: dict[str, str] = Field(default_factory=dict)


class ContextDelta(BaseModel):
    """Fields that changed since the last commit and their rendered reminder."""

    changed_fields: dict[str, tuple[str | None, str | None]] = Field(
        default_factory=dict
    )
    rendered_reminder: str | None = None


def _as_text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "on" if value else None
    return str(value)


def _flatten(state: RuntimeContextState) -> dict[str, str | None]:
    flat = {name: _as_text(getattr(state, name)) for name in _STATE_FIELDS}
    for key in sorted(state.extra):
        flat[f"extra:{key}"] = state.extra[key]
    return flat


def _render(heading: str, lines: Sequence[str]) -> str:
    return "\n".join(["<system-reminder>", heading, *lines, "</system-reminder>"])


class RuntimeContextProjection:
    """Commit runtime state and render minimal differential reminders."""

    def __init__(self) -> None:
        self._baseline: dict[str, str | None] | None = None
        # Bumped by reset(); ContextBuilder drops reminder anchors from older revisions.
        self.revision = 0

    @property
    def is_anchored(self) -> bool:
        """Whether a baseline state has been committed since the last reset."""
        return self._baseline is not None

    def reset(self) -> None:
        """Drop the baseline so the next commit re-anchors the full state."""
        self._baseline = None
        self.revision += 1

    def diff_and_commit(self, state: RuntimeContextState) -> ContextDelta:
        """Record ``state`` and return only what differs from the baseline."""
        flat = _flatten(state)
        baseline = self._baseline
        self._baseline = flat
        if baseline is None:
            initial = {k: v for k, v in flat.items() if v is not None}
            if not initial:
                return ContextDelta()
            return ContextDelta(
                changed_fields={k: (None, v) for k, v in initial.items()},
                rendered_reminder=_render(
                    _INITIAL_HEADING, [f"- {k}: {v}" for k, v in initial.items()]
                ),
            )
        changed = {
            k: (baseline.get(k), v) for k, v in flat.items() if baseline.get(k) != v
        }
        if not changed:
            return ContextDelta()
        return ContextDelta(
            changed_fields=changed,
            rendered_reminder=_render(
                _CHANGED_HEADING,
                [
                    f"- {k}: {old or _UNSET} → {new or _UNSET}"
                    for k, (old, new) in changed.items()
                ],
            ),
        )

    @staticmethod
    def build_stable_system_prompt(
        static_blocks: Sequence[str], *, dynamic_append: Sequence[str] = ()
    ) -> str:
        """Join ``static_blocks`` in order, with ``dynamic_append`` after them."""
        static = "\n\n".join(block for block in static_blocks if block)
        dynamic = "\n\n".join(block for block in dynamic_append if block)
        if not dynamic:
            return static
        return f"{static}\n\n{dynamic}" if static else dynamic
