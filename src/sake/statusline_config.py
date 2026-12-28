"""Persisted custom status line settings (leaf module: pydantic only)."""

from __future__ import annotations

from pydantic import AliasChoices, BaseModel, Field


class StatusLinePrefs(BaseModel):
    """A command whose output becomes the status line.

    Field names follow Claude Code's ``statusLine`` block, so one can be pasted
    into ``settings.json`` as is. ``None`` means "unset here, fall back".
    """

    command: str | None = None
    padding: int | None = Field(default=None, ge=0, le=40)
    # Seconds between extra runs; unset = run only when the session changes.
    refresh_interval: int | float | None = Field(
        default=None,
        ge=1,
        validation_alias=AliasChoices("refresh_interval", "refreshInterval"),
    )

    @property
    def active(self) -> bool:
        """Whether there is a command to run."""
        return bool(self.command and self.command.strip())


def merge_status_line(
    base: StatusLinePrefs | None, over: StatusLinePrefs | None
) -> StatusLinePrefs | None:
    """Overlay ``over`` on ``base`` per field."""
    if base is None or over is None:
        return over or base
    return StatusLinePrefs.model_validate(
        base.model_dump() | over.model_dump(exclude_none=True)
    )
