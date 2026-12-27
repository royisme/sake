"""Configuration parsing for ``sake exec``."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from sake.provider.types import ReasoningLevel

_REASONING_VALUES = frozenset(level.value for level in ReasoningLevel)
_CODEMODE_VALUES = frozenset({"off", "on", "only"})
_CONTEXT_MODE_VALUES = frozenset({"off", "on"})


class ExecSetupError(RuntimeError):
    """Configuration, provider setup, or mode preflight failed."""


@dataclass(frozen=True)
class ExecConfig:
    prompt: str
    model_spec: str
    model_name: str
    base_url: str | None
    reasoning: str | None
    workspace: Path
    tools: frozenset[str] | None
    codemode: str
    context_mode: str
    timeout: float | None
    max_steps: int | None
    report_out: Path | None
    tape_out: Path | None
    stream_first_timeout: float | None = None
    stream_idle_timeout: float | None = None


def build_exec_config(
    prompt: str | None,
    prompt_file: str | None,
    model: str | None,
    base_url: str | None,
    reasoning: str | None,
    workspace: Path,
    tools: str | None,
    codemode: str,
    context_mode: str,
    timeout: float | None,
    max_steps: int | None,
    report_out: Path | None,
    tape_out: Path | None,
    stream_first_timeout: float | None = None,
    stream_idle_timeout: float | None = None,
) -> ExecConfig:
    if prompt is not None and prompt_file is not None:
        raise ExecSetupError("supply either PROMPT or --prompt-file, not both")
    if prompt is None and prompt_file is None:
        raise ExecSetupError("a prompt is required: pass PROMPT or --prompt-file")
    prompt_text = prompt or ""
    try:
        if prompt_file == "-":
            prompt_text = sys.stdin.read()
        elif prompt_file is not None:
            prompt_text = Path(prompt_file).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ExecSetupError(f"cannot read prompt file: {exc}") from exc
    raw_model = model
    if raw_model is None:
        env_provider = os.environ.get("SAKE_PROVIDER", "").strip()
        env_model = os.environ.get("SAKE_MODEL", "").strip()
        if not env_provider or not env_model:
            raise ExecSetupError(
                "--model PROVIDER@MODEL is required (or SAKE_PROVIDER + SAKE_MODEL)"
            )
        raw_model = f"{env_provider}@{env_model}"
    provider, sep, model_name = raw_model.partition("@")
    provider, model_name = provider.strip(), model_name.strip()
    if not sep or not provider or not model_name:
        raise ExecSetupError("--model must be PROVIDER@MODEL")
    model_spec = f"{provider}@{model_name}"
    if reasoning is not None and reasoning not in _REASONING_VALUES:
        raise ExecSetupError(f"invalid --reasoning {reasoning!r}")
    if codemode not in _CODEMODE_VALUES:
        raise ExecSetupError(f"invalid --codemode {codemode!r}")
    if context_mode not in _CONTEXT_MODE_VALUES:
        raise ExecSetupError(f"invalid --context-mode {context_mode!r}")
    for option, seconds in (
        ("--timeout", timeout),
        ("--stream-first-timeout", stream_first_timeout),
        ("--stream-idle-timeout", stream_idle_timeout),
    ):
        if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
            raise ExecSetupError(f"{option} must be a positive finite number")
    if max_steps is not None and max_steps < 1:
        raise ExecSetupError("--max-steps must be >= 1")
    ws = Path(workspace).expanduser().resolve()
    if not ws.is_dir():
        raise ExecSetupError(f"workspace is not a directory: {ws}")
    tool_set: frozenset[str] | None = None
    if tools is not None:
        names = frozenset(part.strip() for part in tools.split(",") if part.strip())
        if not names:
            raise ExecSetupError("--tools must list at least one tool")
        tool_set = names
    resolved_base = base_url.strip() if isinstance(base_url, str) else None
    if not resolved_base:
        resolved_base = os.environ.get("SAKE_BASE_URL", "").strip() or None
    return ExecConfig(
        prompt_text,
        model_spec,
        model_name,
        resolved_base,
        reasoning,
        ws,
        tool_set,
        codemode,
        context_mode,
        timeout,
        max_steps,
        report_out,
        tape_out,
        stream_first_timeout,
        stream_idle_timeout,
    )
