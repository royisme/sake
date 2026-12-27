"""Attach Code Mode / Context Mode controllers to an ``AgentSession``."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from sake import config
from sake.agent.runtime.spill import PERSIST_GATE, SESSION_ID_PROVIDER
from sake.agent.tools.operations import Operations
from sake.capability.codemode.controller import CodeModeController
from sake.capability.codemode.sandbox import effective_codemode
from sake.capability.context_mode.controller import (
    ContextModeController,
    effective_context_mode,
)

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession

_log = logging.getLogger(__name__)

_MCP_HEADER = "MCP tools directory (flattened files):"
_MODES_START = "<!-- sake:modes:start -->"
_MODES_END = "<!-- sake:modes:end -->"


def _make_trust_getter(
    app: AgentSession,
    effective_trusted: bool | None,
    trust_fn: Callable[[], bool | None] | None,
) -> Callable[[], bool | None]:
    def _get() -> bool | None:
        if effective_trusted is False:
            return False
        if trust_fn is not None:
            val = trust_fn()
            if val is False:
                return False
            if isinstance(val, bool):
                return val
        if effective_trusted is not None:
            return effective_trusted
        val = getattr(app, "trusted", None)
        return val if isinstance(val, bool) else None

    return _get


def attach_modes(
    app: AgentSession,
    *,
    prefs: config.Prefs | None = None,
    operations: Operations | None = None,
    tool_allowlist: frozenset[str] | None = None,
    effective_trusted: bool | None = None,
    trust_fn: Callable[[], bool | None] | None = None,
    interactive: bool = False,
    approval_enforced: bool = False,
    persist_artifacts: bool = True,
) -> tuple[CodeModeController, ContextModeController]:
    """Attach both controllers, seeded from prefs/env desired modes."""
    effective = prefs if prefs is not None else config.effective_prefs(app.workspace)
    get_trusted = _make_trust_getter(app, effective_trusted, trust_fn)

    def _is_internal() -> bool:
        # Read live: a swarm worker is marked internal only after it is built.
        return bool(app.record.meta.internal)

    codemode = CodeModeController(
        desired_mode=effective_codemode(effective.codemode),
        get_owner=lambda: app,
        allowed_tools=tool_allowlist,
        get_is_internal=_is_internal,
        allow_unsandboxed=lambda: interactive and get_trusted() is True,
        approval_enforced=approval_enforced,
    )
    codemode.bind(lambda: app.session, Path(app.workspace), get_owner=lambda: app)

    def _live_operations() -> Operations | None:
        manager = getattr(app, "extension_manager", None)
        if manager is not None:
            return getattr(manager, "operations", None)
        return operations

    context_mode = ContextModeController(
        desired_mode=effective_context_mode(effective.context_mode),
        get_session_id=lambda: app.record.meta.id,
        operations=operations,
        get_operations=_live_operations,
        allowed_tools=tool_allowlist,
        get_is_internal=_is_internal,
        get_trusted=get_trusted,
    )
    context_mode.bind(
        lambda: app.session,
        Path(app.workspace),
        get_session_id=lambda: app.record.meta.id,
    )

    def _may_persist_spill() -> bool:
        return (
            persist_artifacts
            and get_trusted() is not False
            and app.effective_permission_mode not in ("plan", "ro")
        )

    def _session_id() -> str | None:
        return app.record.meta.id

    def _bind_spill_gate() -> None:
        app.session.executor.pipeline.spill.can_persist = _may_persist_spill
        app.session.executor.pipeline.spill.session_id_getter = _session_id

    rewire = app.rewire_session_fn

    def _rewire(owner: AgentSession) -> None:
        if rewire is not None:
            rewire(owner)
        _bind_spill_gate()

    app.rewire_session_fn = _rewire
    _bind_spill_gate()

    async def _ensure_ready() -> None:
        # Covers stores used outside a tool call, and sessions swapped in without a
        # rewire (a swarm worker's).
        PERSIST_GATE.set(_may_persist_spill)
        SESSION_ID_PROVIDER.set(_session_id)
        _bind_spill_gate()
        await ensure_modes_initialized(app)

    app.codemode = codemode  # type: ignore[attr-defined]
    app.context_mode = context_mode  # type: ignore[attr-defined]
    app.ensure_modes_ready = _ensure_ready  # type: ignore[attr-defined]
    with suppress(Exception):
        app.session.codemode = codemode  # type: ignore[attr-defined]
        app.session.context_mode = context_mode  # type: ignore[attr-defined]
    return codemode, context_mode


async def ensure_modes_initialized(app: AgentSession) -> None:
    """Activate desired modes before a turn; only a failed ``only`` stops it."""
    only_failure: Exception | None = None
    for attr in ("codemode", "context_mode"):
        controller = getattr(app, attr, None)
        ensure = getattr(controller, "ensure_initialized", None)
        if ensure is None:
            continue
        try:
            await ensure()
        except Exception as exc:
            if getattr(controller, "desired_mode", None) == "only":
                only_failure = exc
                continue
            _log.warning("%s lazy activation failed: %s", attr, exc)
    with suppress(Exception):
        refresh_mode_prompt(app)
    if only_failure is not None:
        raise RuntimeError(
            f"Code Mode 'only' could not be activated ({only_failure}). The turn was "
            "paused instead of falling back to the full tool surface. Fix the cause "
            "and resend, or run `/codemode off` to continue without Code Mode."
        ) from only_failure


async def close_modes(app: AgentSession) -> None:
    """Close both mode controllers; a cancellation waits until both were tried."""
    cancelled: asyncio.CancelledError | None = None
    for attr in ("codemode", "context_mode"):
        try:
            await getattr(app, attr).aclose()
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception:
            _log.warning("failed to close %s controller", attr, exc_info=True)
    if cancelled is not None:
        raise cancelled


def modes_prompt_sections(app: AgentSession) -> str:
    """Return joined mode prompt sections wrapped in owned markers (``''`` when off)."""
    sections: list[str] = []
    for attr in ("codemode", "context_mode"):
        controller = getattr(app, attr, None)
        section_fn = getattr(controller, "prompt_section", None)
        if section_fn is None:
            continue
        section = ""
        with suppress(Exception):
            section = str(section_fn())
        if section:
            sections.append(section.rstrip("\n"))
    if not sections:
        return ""
    body = "\n\n".join(sections)
    return f"{_MODES_START}\n{body}\n{_MODES_END}"


def _strip_owned_modes_block(prompt: str) -> str:
    start = prompt.find(_MODES_START)
    if start < 0:
        return prompt
    end = prompt.find(_MODES_END, start + len(_MODES_START))
    if end < 0:
        return prompt
    after = end + len(_MODES_END)
    prefix = prompt[:start]
    suffix = prompt[after:]
    if prefix.endswith("\n\n") and suffix.startswith("\n\n"):
        return prefix[:-2] + suffix
    if prefix.endswith("\n\n") and not suffix.strip():
        return prefix[:-2]
    if not prefix.strip() and suffix.startswith("\n\n"):
        return suffix[2:]
    return prefix + suffix


def _insert_before_mcp(prompt: str, sections: str) -> str:
    marker = f"\n\n{_MCP_HEADER}"
    index = prompt.find(marker)
    if index >= 0:
        return f"{prompt[:index]}\n\n{sections}{prompt[index:]}"
    if prompt.startswith(_MCP_HEADER):
        return f"{sections}\n\n{prompt}"
    body = prompt.rstrip("\n")
    return f"{body}\n\n{sections}\n" if body else sections


def refresh_mode_prompt(app: AgentSession) -> None:
    """Rewrite owned mode sections in the live system prompt, before MCP."""
    session = getattr(app, "session", None)
    if session is None or getattr(session, "config", None) is None:
        return
    prompt = _strip_owned_modes_block(str(session.config.system_prompt))
    sections = modes_prompt_sections(app)
    if sections:
        prompt = _insert_before_mcp(prompt, sections)
    session.config.system_prompt = prompt
