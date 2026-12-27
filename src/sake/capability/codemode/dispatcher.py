"""Live-session nested dispatcher for ``run_code`` tool calls."""

from __future__ import annotations

import asyncio
import contextvars
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sake.agent.runtime import RuntimeSession
from sake.agent.tools.types import ToolDefinition, ToolResult, ToolSideEffect
from sake.capability.codemode.catalog import EXCLUDED_NESTED_TOOLS, resolve_alias
from sake.capability.tools.ptc_receipt import (
    MAX_TARGET_CHARS,
    EffectDescription,
    _clip,
    effect_target,
)
from sake.redact import redact_text

_PARENT_CALL: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "codemode_parent_call", default=None
)
_SEQ: contextvars.ContextVar[Any] = contextvars.ContextVar("codemode_seq", default=None)
_PINNED_SESSION: contextvars.ContextVar[RuntimeSession | None] = contextvars.ContextVar(
    "codemode_pinned_session", default=None
)
# Resolver for the mcp__call currently being dispatched; policy keys
# run-scoped grants on the (server, raw tool) resolved from the post-rewrite
# arguments, never on the caller's pre-rewrite alias string.
_MCP_TARGET: contextvars.ContextVar[
    Callable[[dict[str, Any]], tuple[str, str] | None] | None
] = contextvars.ContextVar("codemode_mcp_target", default=None)


@dataclass
class RunGrants:
    """MCP ``(server, tool)`` pairs the user allowed for one ``run_code``."""

    allowed: set[tuple[str, str]] = field(default_factory=set)
    # Parallel calls to one tool must wait for the first answer, not prompt again.
    prompt_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Per-call post-rewrite targets approved via ``allow_run``; popped after
    # dispatch so a cold-connect alias can promote the resolved raw tool name.
    run_granted_calls: dict[str, tuple[str, str]] = field(default_factory=dict)


_GRANTS: contextvars.ContextVar[RunGrants | None] = contextvars.ContextVar(
    "codemode_run_grants", default=None
)


def bind_parent_call(
    parent_call_id: str, *, session: RuntimeSession | None = None
) -> tuple[Any, ...]:
    """Bind the current ``run_code`` parent id, pinned session, and grants."""
    seq_token = _SEQ.set(itertools.count())
    parent_token = _PARENT_CALL.set(parent_call_id)
    session_token = _PINNED_SESSION.set(session)
    return parent_token, seq_token, session_token, _GRANTS.set(RunGrants())


def reset_parent_call(tokens: tuple[Any, ...]) -> None:
    """Restore the parent-call contextvars from ``bind_parent_call``."""
    parent_token, seq_token, session_token, grants_token = tokens
    # Tasks that copied this context would otherwise keep the grants alive.
    if (grants := _GRANTS.get()) is not None:
        grants.allowed.clear()
        grants.run_granted_calls.clear()
    _GRANTS.reset(grants_token)
    _PARENT_CALL.reset(parent_token)
    _SEQ.reset(seq_token)
    _PINNED_SESSION.reset(session_token)


def current_parent_call() -> str | None:
    """Return the bound parent call id, if any."""
    return _PARENT_CALL.get()


def current_pinned_session() -> RuntimeSession | None:
    """Return the ``RuntimeSession`` pinned for the active ``run_code`` call."""
    return _PINNED_SESSION.get()


def current_mcp_target(arguments: Any) -> tuple[str, str] | None:
    """Resolve ``(server, raw tool)`` from the given (post-rewrite) arguments."""
    resolve = _MCP_TARGET.get()
    if resolve is None:
        return None
    if isinstance(arguments, dict):
        fields = {key: arguments.get(key) for key in ("server", "tool")}
    else:
        fields = {key: getattr(arguments, key, None) for key in ("server", "tool")}
    return resolve(fields)


def current_run_grants(tool_call_id: str) -> RunGrants | None:
    """Return the active run's grants when ``tool_call_id`` is nested in it."""
    parent = _PARENT_CALL.get()
    if parent is None or not tool_call_id.startswith(f"{parent}."):
        return None
    return _GRANTS.get()


def _is_subagent(name: str) -> bool:
    return name.lower() == "subagent"


class ExecutorDispatcher:
    """``PtcToolDispatcher`` resolving through the pinned/live ``RuntimeSession``."""

    def __init__(
        self,
        get_session: Callable[[], RuntimeSession],
        *,
        parent_call_id: str | None = None,
    ) -> None:
        self._get_session = get_session
        self._bound_parent = parent_call_id
        self._seq = itertools.count()

    def _session(self) -> RuntimeSession:
        pinned = _PINNED_SESSION.get()
        if pinned is not None:
            if self._get_session() is not pinned:
                raise RuntimeError(
                    "session changed during run_code execution; aborting stale call"
                )
            return pinned
        return self._get_session()

    def is_allowed(self, name: str) -> bool:
        """Return True when ``name`` resolves, or ``dispatch`` explains the refusal."""
        if _is_subagent(name):
            return True
        try:
            return resolve_alias(self._session().tools, name) is not None
        except ValueError:
            # Let dispatch return the explicit ambiguity error rather than disallowed.
            return True

    def _definition(self, name: str) -> ToolDefinition | None:
        tools = self._session().tools
        try:
            canonical = resolve_alias(tools, name)
            if canonical is None or canonical in EXCLUDED_NESTED_TOOLS:
                return None
            return tools.get(canonical)
        except (KeyError, ValueError):
            return None

    def is_read_only(self, name: str) -> bool:
        """Return True only for canonical READ tools (never NONE/unknown)."""
        definition = self._definition(name)
        return definition is not None and definition.side_effect is ToolSideEffect.READ

    def is_concurrent_safe(self, name: str) -> bool:
        """Return True for READ and NETWORK tools; all others are write barriers."""
        definition = self._definition(name)
        return definition is not None and definition.side_effect in (
            ToolSideEffect.READ,
            ToolSideEffect.NETWORK,
        )

    def _mcp_target(self, arguments: Any) -> tuple[str, str] | None:
        """Resolve an ``mcp__call`` input to its canonical ``(server, raw)``."""
        if not isinstance(arguments, dict):
            return None
        server, tool = arguments.get("server"), arguments.get("tool")
        if not isinstance(server, str) or not isinstance(tool, str):
            return None
        definition = self._definition("mcp__call")
        resolver = (
            getattr(definition.handler, "mcp_resolve_target", None)
            if definition is not None
            else None
        )
        resolved = resolver(server, tool) if callable(resolver) else tool
        if not isinstance(resolved, str):
            resolved = tool
        return server, resolved

    def describe_effect(self, name: str, arguments: Any) -> EffectDescription | None:
        """Identify one call for its receipt, or None when it does not resolve."""
        definition = self._definition(name)
        if definition is None:
            return None
        if definition.name == "mcp__call":
            try:
                target = self._mcp_target(arguments)
            except ValueError:
                target = None
            if target is not None:
                return EffectDescription(
                    definition.name,
                    definition.side_effect.value,
                    _clip(redact_text(f"{target[0]}.{target[1]}"), MAX_TARGET_CHARS),
                )
        return EffectDescription(
            definition.name,
            definition.side_effect.value,
            effect_target(definition, arguments),
        )

    async def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Dispatch one nested call on the pinned/live executor."""
        session = self._session()
        if _is_subagent(tool_name):
            return ToolResult(
                tool_call_id=tool_name,
                tool_name=tool_name,
                status="denied",
                content=(
                    "`subagent` is not available inside run_code: "
                    "call `subagent` at the top level instead."
                ),
                metadata={"error_code": "PTC_TOOL_NOT_ALLOWED"},
            )
        try:
            canonical = resolve_alias(session.tools, tool_name)
        except ValueError as exc:
            return ToolResult(
                tool_call_id=tool_name,
                tool_name=tool_name,
                status="error",
                content=str(exc),
                metadata={"error_code": "PTC_DISPATCH_ERROR"},
            )
        if canonical is None:
            return ToolResult(
                tool_call_id=tool_name,
                tool_name=tool_name,
                status="unknown_tool",
                content=f"unknown or excluded tool inside run_code: {tool_name}",
                metadata={"error_code": "PTC_TOOL_NOT_ALLOWED"},
            )
        parent_call_id = current_parent_call() or self._bound_parent or "run_code"
        counter = _SEQ.get() or self._seq
        seq = next(counter)
        target: tuple[str, str] | None = None
        if canonical == "mcp__call":
            try:
                target = self._mcp_target(arguments)
            except ValueError as exc:
                return ToolResult(
                    tool_call_id=tool_name,
                    tool_name=tool_name,
                    status="error",
                    content=str(exc),
                    metadata={"error_code": "PTC_DISPATCH_ERROR"},
                )
        token = _MCP_TARGET.set(self._mcp_target if target is not None else None)
        try:
            result = await session.executor.dispatch_nested(
                canonical,
                arguments,
                parent_call_id=parent_call_id,
                seq=int(seq),
            )
        except BaseException:
            if target is not None:
                call_id = f"{parent_call_id}.{int(seq)}"
                if (grants := current_run_grants(call_id)) is not None:
                    grants.run_granted_calls.pop(call_id, None)
            raise
        finally:
            _MCP_TARGET.reset(token)
        if target is not None:
            self._bind_mcp_result(target, arguments, result)
        return result

    def _bind_mcp_result(
        self,
        target: tuple[str, str],
        arguments: dict[str, Any],
        result: ToolResult,
    ) -> None:
        """Rebind the receipt to the tool that actually ran."""
        grants = current_run_grants(result.tool_call_id)
        granted = (
            grants.run_granted_calls.pop(result.tool_call_id, None)
            if grants is not None
            else None
        )
        actual_server = result.metadata.get("server")
        actual = result.metadata.get("tool")
        if (
            grants is not None
            and granted is not None
            and isinstance(actual_server, str)
            and isinstance(actual, str)
        ):
            granted_server, granted_tool = granted
            if actual_server == granted_server and actual != granted_tool:
                grants.allowed.add((granted_server, actual))
        server, _requested = target
        if actual_server != server or not isinstance(actual, str):
            return
        result.metadata["nested_effect_target"] = _clip(
            redact_text(f"{server}.{actual}"), MAX_TARGET_CHARS
        )
