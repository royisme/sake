"""Headless one-shot execution command: ``sake exec``."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, TypeAlias

import typer

from sake import __version__
from sake.agent.harness import auto_deny
from sake.agent.loop import LoopResult, LoopStatus
from sake.agent.runtime.spill import artifacts_root
from sake.app.build import build_app_runtime
from sake.exec_config import ExecConfig as _ExecConfig
from sake.exec_config import ExecSetupError as _SetupError
from sake.exec_config import build_exec_config as _build_config
from sake.exec_report import (
    build_exec_report_from_tape,
    last_assistant_text_from_tape,
    redact_error_text,
    write_report_atomic,
)
from sake.exec_report import copy_tape_file as _copy_tape
from sake.exec_report import link_live_tape as _link_live_tape
from sake.host.lifecycle import close_one_session_resources
from sake.profile import AgentProfile
from sake.provider.client import ProviderClientFactory
from sake.provider.types import ReasoningLevel

CLEANUP_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class _ExecOutcome:
    exit_code: int
    report: dict[str, Any]
    assistant_text: str
    diagnostics: list[str]


def _capture_modes(app: Any, mode_info: dict[str, Any]) -> None:
    codemode = getattr(app, "codemode", None)
    context_mode = getattr(app, "context_mode", None)
    live_codemode = getattr(codemode, "mode", "off")
    live_context = getattr(context_mode, "mode", "off")
    mode_info["codemode"] = live_codemode if isinstance(live_codemode, str) else "off"
    mode_info["codemode_sandboxed"] = bool(getattr(codemode, "sandboxed", False))
    mode_info["context_mode"] = live_context if isinstance(live_context, str) else "off"


def _verify_modes(cfg: _ExecConfig, app: Any) -> None:
    codemode = getattr(app, "codemode", None)
    context_mode = getattr(app, "context_mode", None)
    actual_codemode = getattr(codemode, "mode", "off")
    actual_context = getattr(context_mode, "mode", "off")
    if actual_codemode != cfg.codemode:
        raise _SetupError(
            f"codemode mismatch: requested {cfg.codemode}, live {actual_codemode}"
        )
    if actual_context != cfg.context_mode:
        raise _SetupError(
            f"context_mode mismatch: requested {cfg.context_mode}, "
            f"live {actual_context}"
        )
    if cfg.codemode != "off" and not getattr(codemode, "sandboxed", False):
        raise _SetupError(
            f"codemode {cfg.codemode} requested but worker is not sandboxed"
        )


def _record_exec_start(
    app: Any, cfg: _ExecConfig, mode_info: Mapping[str, Any], reasoning: str
) -> None:
    app.record.tape.append_event(
        "exec.start",
        {
            "model": cfg.model_spec,
            "reasoning": reasoning,
            "modes": dict(mode_info),
            "max_steps": app.loop_config.max_steps,
            "timeout": cfg.timeout,
            "stream_first_timeout": cfg.stream_first_timeout,
            "stream_idle_timeout": cfg.stream_idle_timeout,
        },
    )


async def _execute(
    cfg: _ExecConfig, mode_info: dict[str, Any], state: dict[str, Any]
) -> LoopResult:
    try:
        overrides: dict[str, Any] = {}
        if cfg.base_url is not None:
            overrides["base_url"] = cfg.base_url
        if cfg.stream_first_timeout is not None:
            overrides["stream_first_timeout"] = cfg.stream_first_timeout
        if cfg.stream_idle_timeout is not None:
            overrides["stream_idle_timeout"] = cfg.stream_idle_timeout
        reasoning_level: ReasoningLevel | None = None
        if cfg.reasoning is not None:
            reasoning_level = ReasoningLevel(cfg.reasoning)
            overrides["reasoning"] = reasoning_level
        client = ProviderClientFactory.from_spec(cfg.model_spec, **overrides)
        state["api_keys"] = [getattr(client.config, "api_key", None)]
        profile = AgentProfile(
            name="exec-custom",
            workspace=cfg.workspace,
            tools=cfg.tools,
            role_models={},
        )
        app = build_app_runtime(
            workspace=cfg.workspace,
            provider=client,
            model=cfg.model_name,
            trusted=True,
            interactive=False,
            ask_user=auto_deny,
            profile=profile,
            load_workspace_extensions=False,
            load_mcp=False,
        )
        state["app"] = app
        app.client_for_profile_fn = None
        app.role_models = {}
        artifact_dir = artifacts_root(cfg.workspace)
        roots = app.session.config.roots
        if roots is not None:
            app.session.set_roots(roots.with_grant(artifact_dir))
        available_tools = set(app.session.tools.names())
        effective_max_steps = (
            cfg.max_steps
            if cfg.max_steps is not None
            else (None if cfg.timeout is not None else 60)
        )
        app.loop_config = app.loop_config.model_copy(
            update={"max_steps": effective_max_steps}
        )
        if cfg.tape_out is not None:
            _link_live_tape(app.record.path, cfg.tape_out)
        app.run_state.skip_idle_compact = True
        if reasoning_level is not None:
            app.set_reasoning(reasoning_level)
        state["reasoning"] = app.effective_reasoning().value
        codemode_ctrl = getattr(app, "codemode", None)
        context_ctrl = getattr(app, "context_mode", None)
        if codemode_ctrl is None or context_ctrl is None:
            raise _SetupError("mode controllers are unavailable")
        try:
            await codemode_ctrl.set_mode(cfg.codemode)
            await context_ctrl.set_mode(cfg.context_mode)
        except Exception as exc:
            _capture_modes(app, mode_info)
            raise _SetupError(
                f"failed to activate modes: {type(exc).__name__}: {exc}"
            ) from exc
        available_tools |= set(app.session.tools.names())
        if cfg.tools is not None:
            unknown = sorted(cfg.tools - available_tools)
            if unknown:
                raise _SetupError(f"unknown --tools: {', '.join(unknown)}")
        _capture_modes(app, mode_info)
        _record_exec_start(app, cfg, mode_info, str(state["reasoning"]))
        _verify_modes(cfg, app)
    except _SetupError:
        raise
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        raise _SetupError(f"{type(exc).__name__}: {exc}") from exc
    return await app.submit_user(cfg.prompt)


def _reason_from_result(result: LoopResult) -> tuple[str, str | None]:
    status = result.status
    reason = status.value
    if status is LoopStatus.TOOL_ERROR and result.stop_reason == "loop_gate":
        reason = "loop_gate"
    error = result.error
    if status is LoopStatus.PROVIDER_ERROR and not error:
        error = result.error_type or "provider error"
    return reason, error


def _exit_code(exit_reason: str, received_signal: int | None) -> int:
    if exit_reason in ("setup_error", "provider_error", "internal_error"):
        return 1
    if exit_reason == "cancelled":
        if received_signal == signal.SIGINT:
            return 130
        if received_signal == signal.SIGTERM:
            return 143
    return 0


async def _run_exec(cfg: _ExecConfig, started: float) -> _ExecOutcome:
    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    received_signal: int | None = None
    result: LoopResult | None = None
    state: dict[str, Any] = {}
    mode_info: dict[str, Any] = {
        "codemode": "off",
        "codemode_sandboxed": False,
        "context_mode": "off",
    }
    exit_reason: str | None = None
    error: str | None = None
    diagnostics: list[str] = []
    write_failed = False
    tape_path: Path | None = None
    report: dict[str, Any] = {}
    assistant_text = ""

    cleanup_started = False

    def _handle_signal(sig: int) -> None:
        nonlocal received_signal
        if cleanup_started:
            if received_signal is None:
                received_signal = sig
            return
        received_signal = sig
        if current is not None and not current.done():
            current.cancel()

    installed: list[int] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, _handle_signal, sig)
            installed.append(sig)
    try:
        timeout_cm: asyncio.Timeout | None = None
        try:
            if cfg.timeout is not None:
                timeout_cm = asyncio.timeout(cfg.timeout)
                async with timeout_cm:
                    result = await _execute(cfg, mode_info, state)
            else:
                result = await _execute(cfg, mode_info, state)
        except TimeoutError as exc:
            if timeout_cm is None or not timeout_cm.expired():
                exit_reason, error = "internal_error", f"TimeoutError: {exc}"
            else:
                exit_reason = "timeout"
                error = f"run exceeded {cfg.timeout}s timeout"
        except asyncio.CancelledError:
            if current is not None:
                current.uncancel()
            exit_reason = "cancelled"
            if received_signal == signal.SIGINT:
                error = "cancelled by SIGINT"
            elif received_signal == signal.SIGTERM:
                error = "cancelled by SIGTERM"
            else:
                error = "cancelled"
        except _SetupError as exc:
            exit_reason, error = "setup_error", str(exc)
        except Exception as exc:
            exit_reason = "internal_error"
            error = f"{type(exc).__name__}: {exc}"
        else:
            exit_reason, error = _reason_from_result(result)
    finally:
        cleanup_started = True
        app = state.get("app")
        if app is not None:
            try:
                async with asyncio.timeout(CLEANUP_TIMEOUT_SECONDS):
                    await close_one_session_resources(app)
            except Exception as exc:
                diagnostics.append(f"cleanup failed: {type(exc).__name__}: {exc}")
            try:
                await app.record.tape.flush()
            except Exception as exc:
                diagnostics.append(f"tape flush failed: {type(exc).__name__}: {exc}")
            tape_path = app.record.path
        if exit_reason is None:
            exit_reason = "internal_error"
        error = redact_error_text(error, [*state.get("api_keys", []), *_env_secrets()])
        report = build_exec_report_from_tape(
            tape_path,
            model=cfg.model_spec,
            reasoning=state.get("reasoning"),
            exit_reason=exit_reason,
            error=error,
            wall_seconds=time.monotonic() - started,
            modes=mode_info,
            sake_version=__version__,
        )
        assistant_text = (
            result.assistant_text
            if result is not None
            else last_assistant_text_from_tape(tape_path)
        )
        if cfg.report_out is not None:
            try:
                write_report_atomic(cfg.report_out, report)
            except OSError as exc:
                diagnostics.append(f"report write failed: {exc}")
                write_failed = True
        if cfg.tape_out is not None and tape_path is not None:
            try:
                _copy_tape(tape_path, cfg.tape_out)
            except OSError as exc:
                diagnostics.append(f"tape export failed: {exc}")
                write_failed = True
        for sig in installed:
            with suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)
    exit_code = _exit_code(exit_reason, received_signal)
    if write_failed:
        exit_code = 1
    if error is not None:
        diagnostics.append(error)
    return _ExecOutcome(exit_code, report, assistant_text, diagnostics)


def _env_secrets() -> list[str]:
    return [v for k, v in os.environ.items() if k.endswith("_API_KEY") and v]


def _setup_error_outcome(
    error: str, started: float, report_out: Path | None
) -> _ExecOutcome:
    report = build_exec_report_from_tape(
        None,
        exit_reason="setup_error",
        error=redact_error_text(error, _env_secrets()),
        wall_seconds=time.monotonic() - started,
        sake_version=__version__,
    )
    diags = [error]
    if report_out is not None:
        try:
            write_report_atomic(report_out, report)
        except OSError as exc:
            diags.append(f"report write failed: {exc}")
    return _ExecOutcome(1, report, "", diags)


def _emit(outcome: _ExecOutcome, json_output: bool) -> None:
    if json_output:
        typer.echo(json.dumps(outcome.report, ensure_ascii=False, indent=2))
        return
    if outcome.assistant_text:
        typer.echo(outcome.assistant_text)
    for diagnostic in outcome.diagnostics:
        typer.echo(diagnostic, err=True)


S: TypeAlias = Annotated[str | None, typer.Option()]
Effort: TypeAlias = Annotated[
    str | None, typer.Option("--effort", "--reasoning", help="Thinking effort level.")
]
Ws: TypeAlias = Annotated[Path, typer.Option("--workspace")]
CodeMode: TypeAlias = Annotated[str, typer.Option("--codemode")]
CtxMode: TypeAlias = Annotated[str, typer.Option("--context-mode")]
Timeout: TypeAlias = Annotated[float | None, typer.Option("--timeout")]
StreamFirst: TypeAlias = Annotated[float | None, typer.Option("--stream-first-timeout")]
StreamIdle: TypeAlias = Annotated[float | None, typer.Option("--stream-idle-timeout")]
MaxSteps: TypeAlias = Annotated[int | None, typer.Option("--max-steps")]
ReportOut: TypeAlias = Annotated[Path | None, typer.Option("--report-out")]
TapeOut: TypeAlias = Annotated[Path | None, typer.Option("--tape-out")]


def exec_command(
    prompt: Annotated[str | None, typer.Argument()] = None,
    prompt_file: S = None,
    model: S = None,
    base_url: S = None,
    reasoning: Effort = None,
    workspace: Ws = Path("."),
    tools: S = None,
    codemode: CodeMode = "off",
    context_mode: CtxMode = "off",
    timeout: Timeout = None,
    max_steps: MaxSteps = None,
    report_out: ReportOut = None,
    tape_out: TapeOut = None,
    stream_first_timeout: StreamFirst = None,
    stream_idle_timeout: StreamIdle = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run one headless agent turn and emit a schema-v1 report.

    Isolation: saved settings/auth role models, workspace extensions, and MCP
    servers are never loaded; the model comes only from --model/env.
    """
    started = time.monotonic()
    try:
        cfg = _build_config(
            prompt,
            prompt_file,
            model,
            base_url,
            reasoning,
            workspace,
            tools,
            codemode,
            context_mode,
            timeout,
            max_steps,
            report_out,
            tape_out,
            stream_first_timeout,
            stream_idle_timeout,
        )
    except _SetupError as exc:
        outcome = _setup_error_outcome(str(exc), started, report_out)
    else:
        outcome = asyncio.run(_run_exec(cfg, started))
    _emit(outcome, json_output)
    raise typer.Exit(outcome.exit_code)


def register_exec_cli(app: typer.Typer) -> None:
    """Register the ``exec`` command on the main Typer app."""
    app.command("exec")(exec_command)
