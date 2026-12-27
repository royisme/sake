"""Pydantic input models for the core coding tools."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

DEFAULT_MAX_OUTPUT_BYTES = 20_000
DEFAULT_BASH_TIMEOUT_SECONDS = 30


class ReadInput(BaseModel):
    """Input for the `read` core tool."""

    path: str
    start_line: int | None = Field(
        default=None, ge=1, description="First line to return (1-based)."
    )
    end_line: int | None = Field(
        default=None, ge=1, description="Last line to return (inclusive)."
    )
    max_bytes: int = Field(
        default=DEFAULT_MAX_OUTPUT_BYTES,
        gt=0,
        description=(
            "Output cap in bytes (default 20,000). A cut result says which "
            "start_line to read next."
        ),
    )
    mode: Literal["text", "directory", "image"] = Field(
        default="text",
        description="text: file contents; directory: a listing summary; "
        "image: image metadata only.",
    )

    @model_validator(mode="after")
    def _validate_range(self) -> "ReadInput":
        if (
            self.start_line is not None
            and self.end_line is not None
            and self.end_line < self.start_line
        ):
            msg = "end_line must be greater than or equal to start_line"
            raise ValueError(msg)
        return self


class WriteInput(BaseModel):
    """Input for the `write` core tool."""

    path: str
    content: str
    create_parent_dirs: bool = True


class EditInput(BaseModel):
    """Input for the `edit` core tool."""

    path: str
    old: str | None = None
    new: str | None = None
    insert_before: str | None = None
    insert_after: str | None = None
    content: str | None = None
    patch: str | None = None
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_operation(self) -> "EditInput":
        operations = [
            self.old is not None,
            self.insert_before is not None,
            self.insert_after is not None,
            self.patch is not None,
        ]
        if sum(operations) != 1:
            msg = "exactly one edit operation is required"
            raise ValueError(msg)
        if self.old is not None and self.new is None:
            msg = "new is required for exact replacement"
            raise ValueError(msg)
        if (
            self.insert_before is not None or self.insert_after is not None
        ) and self.content is None:
            msg = "content is required for insert operations"
            raise ValueError(msg)
        if (
            self.start_line is not None
            and self.end_line is not None
            and self.end_line < self.start_line
        ):
            msg = "end_line must be greater than or equal to start_line"
            raise ValueError(msg)
        return self


class BashInput(BaseModel):
    """Input for the `bash` core tool."""

    cmd: str
    cwd: str | None = Field(
        default=None, description="Working directory for this call only."
    )
    timeout_seconds: float = Field(
        default=DEFAULT_BASH_TIMEOUT_SECONDS,
        gt=0,
        description="Timeout in seconds (default 30).",
    )
    max_output_bytes: int = Field(
        default=DEFAULT_MAX_OUTPUT_BYTES,
        gt=0,
        description="Output cap in bytes (default 20,000).",
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_command_alias(cls, data: object) -> object:
        """Accept the model-emitted ``command`` key as a fallback for ``cmd``.

        Models frequently send ``{"command": ...}``. The canonical field (and
        the model-visible schema) stays ``cmd``; this only maps the alias when
        ``cmd`` itself is absent, so an explicit ``cmd`` always wins.
        """
        if isinstance(data, dict) and "command" in data and "cmd" not in data:
            return {**data, "cmd": data["command"]}
        return data
