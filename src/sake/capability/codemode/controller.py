"""CodeModeController: ``run_code`` registration, gating, prompt section."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from sake.agent.harness.run_flow import UNATTENDED_TURN
from sake.agent.runtime import RuntimeSession
from sake.agent.runtime.events import BeforeToolCall
from sake.agent.runtime.nested import is_nested_call, is_subagent_context
from sake.agent.tools.policy import PolicyDecision
from sake.agent.tools.types import (
    ToolContext,
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.codemode.catalog import McpDirectory, RegistryCatalog
from sake.capability.codemode.dispatcher import (
    ExecutorDispatcher,
    bind_parent_call,
    current_pinned_session,
    reset_parent_call,
)
from sake.capability.codemode.sandbox import resolve_worker_sandbox
from sake.capability.codemode.store import TapeStoreBridge
from sake.capability.tools.ptc import TOOL_NAME, PtcConfig, PtcRuntime, RunCodeInput

CodeMode = Literal["off", "on", "only"]

ONLY_MODE_PINNED: frozenset[str] = frozenset(
    {
        "run_code",
        "ctx_search",
        "ctx_index",
        "todo_write",
        "exit_plan_mode",
        "skill",
        "subagent",
    }
)


def _deny(event: BeforeToolCall, reason: str) -> BeforeToolCall:
    return replace(event, decision=PolicyDecision(allowed=False, reason=reason))


class _LiveTapeProxy:
    """Tape facade resolving appends against the pinned/live session tape."""

    def __init__(self, get_session: Callable[[], RuntimeSession]) -> None:
        self._get_session = get_session

    def append_event(self, event_type: str, data: dict[str, Any]) -> None:
        session = current_pinned_session() or self._get_session()
        session.tape.append_event(event_type, data)


class CodeModeController:
    """Owns ``run_code`` lifecycle for one ``AgentSession``."""

    def __init__(
        self,
        *,
        get_session: Callable[[], RuntimeSession] | None = None,
        workspace: Path | None = None,
        desired_mode: CodeMode = "off",
        get_owner: Callable[[], Any] | None = None,
        allowed_tools: frozenset[str] | None = None,
        get_is_internal: Callable[[], bool] = lambda: False,
        allow_unsandboxed: Callable[[], bool] = lambda: False,
        approval_enforced: bool = True,
    ) -> None:
        self.mode: CodeMode = "off"
        self.desired_mode: CodeMode = desired_mode
        self.sandboxed: bool = False
        self.sandbox_backend: str = "none"
        self._get_session = get_session
        self._get_owner = get_owner
        self._workspace = workspace
        self._allowed_tools = allowed_tools
        self._get_is_internal = get_is_internal
        self._allow_unsandboxed = allow_unsandboxed
        self._approval_enforced = approval_enforced
        self._ptc_runtime: PtcRuntime | None = None
        self._tool_def: Any = None
        self._bus_unsub: Callable[[], None] | None = None
        self._bus_session_id: int | None = None
        self._initialized = False
        self._switch_lock = asyncio.Lock()
        self._dispatcher: ExecutorDispatcher | None = None
        self._catalog: RegistryCatalog | None = None
        self._bridge: TapeStoreBridge | None = None
        self._mcp_getter: Callable[[], Any] | None = None

    def _is_permitted(self) -> bool:
        if self._get_is_internal():
            return False
        return self._allowed_tools is None or TOOL_NAME in self._allowed_tools

    def bind(
        self,
        session_getter: Callable[[], RuntimeSession],
        workspace: Path,
        *,
        get_owner: Callable[[], Any] | None = None,
    ) -> None:
        """Bind live session/workspace getters (safe across reload)."""
        self._get_session = session_getter
        self._workspace = Path(workspace)
        if get_owner is not None:
            self._get_owner = get_owner
        self._dispatcher = ExecutorDispatcher(session_getter)
        self._catalog = RegistryCatalog(
            lambda: (current_pinned_session() or self._session()).tools,
            self._mcp_directory,
        )
        self._bridge = TapeStoreBridge(
            lambda: (current_pinned_session() or self._session()).tape
        )
        self._bus_session_id = None

    def set_mcp_directory_getter(self, getter: Callable[[], Any] | None) -> None:
        """Inject a read-only MCP directory getter (never connects)."""
        self._mcp_getter = getter
        if self._catalog is not None:
            self._catalog = RegistryCatalog(
                lambda: (current_pinned_session() or self._session()).tools,
                self._mcp_directory,
            )

    def _manager(self) -> Any:
        owner = self._get_owner() if self._get_owner is not None else None
        return getattr(owner, "mcp_manager", None)

    def _mcp_directory(self) -> Any:
        if self._mcp_getter is not None:
            return self._mcp_getter()
        manager = self._manager()
        if manager is None:
            return McpDirectory()
        try:
            specs = tuple(manager.connected_specs())
        except Exception:
            specs = ()
        try:
            statuses = manager.server_statuses()
        except Exception:
            statuses = []
        servers = tuple(s.name for s in statuses if s.enabled)
        if not servers:
            servers = tuple(dict.fromkeys(spec.server_name for spec in specs))
        mode = str(getattr(manager, "expose_mode", "fs") or "fs")
        connected = tuple(s.name for s in statuses if s.connected)
        lazy_names = manager.lazy_tool_names() if mode == "direct" else {}
        return McpDirectory(specs, servers, mode, connected, lazy_names)

    def _is_fs_mode(self) -> bool:
        if getattr(self._manager(), "expose_mode", None) == "fs":
            return True
        if self._mcp_getter is None:
            return False
        try:
            raw = self._mcp_directory()
        except Exception:
            return False
        mode = raw.get("mode") if isinstance(raw, dict) else getattr(raw, "mode", None)
        return mode == "fs"

    def _session(self) -> RuntimeSession:
        if self._get_session is None:
            raise RuntimeError("CodeModeController is not bound to a session")
        return self._get_session()

    def _workspace_path(self) -> Path:
        if self._workspace is not None:
            return self._workspace
        return self._session().config.workspace

    async def ensure_initialized(self) -> None:
        """Activate ``desired_mode`` at first-turn time.

        A failed ``on`` is tried once; a failed ``only`` is retried, and raises,
        every turn so it never decays into the full tool surface. An overlapping
        turn waits here for the attempt in flight, then judges its outcome.
        """
        async with self._switch_lock:
            if self._get_is_internal() or self.desired_mode in ("off", self.mode):
                return
            if self._initialized and self.desired_mode != "only":
                return
            try:
                await self._switch(self.desired_mode)
            except Exception:
                # An unattended refusal must not use up the user's own attempt.
                self._initialized = not UNATTENDED_TURN.get()
                raise

    def only_mode_missing(self) -> bool:
        """Whether an explicit ``only`` is requested but not in force."""
        return (
            self.desired_mode == "only"
            and self.mode != "only"
            and not self._get_is_internal()
        )

    async def set_mode(self, mode: CodeMode) -> str:
        """Apply ``off``/``on``/``only`` and return a status line."""
        async with self._switch_lock:
            return await self._switch(mode)

    async def _switch(self, mode: CodeMode) -> str:
        self.desired_mode = mode
        if mode == "off":
            return await self._disable()
        return await self._enable(mode)

    async def _disable(self) -> str:
        self._unsubscribe()
        session: RuntimeSession | None = None
        try:
            session = self._session()
        except RuntimeError:
            session = None
        if session is not None:
            if (
                self._tool_def is not None
                and TOOL_NAME in session.tools.names()
                and session.tools.get(TOOL_NAME) is self._tool_def
            ):
                session.tools.remove(TOOL_NAME)
            session.tools.set_model_filter(None)
        if self._ptc_runtime is not None:
            await self._ptc_runtime.aclose()
            self._ptc_runtime = None
        self._tool_def = None
        self.sandboxed = False
        self.sandbox_backend = "none"
        self.mode = "off"
        self._initialized = True
        return "Code Mode off."

    async def _enable(self, mode: CodeMode) -> str:
        if not self._is_permitted():
            self._initialized = True
            raise RuntimeError(
                "Code Mode is not permitted for restricted or internal sessions."
            )
        session = self._session()
        if TOOL_NAME in session.tools.names():
            existing = session.tools.get(TOOL_NAME)
            if existing is not self._tool_def:
                raise RuntimeError(
                    "Cannot enable Code Mode: an external 'run_code' tool "
                    "is already registered."
                )
        workspace = self._workspace_path()
        wrapper, sandboxed, backend = await resolve_worker_sandbox(workspace)
        if not sandboxed and (UNATTENDED_TURN.get() or not self._allow_unsandboxed()):
            raise RuntimeError(
                "Code Mode refused to run unsandboxed: the opt-in is honored only "
                "in an interactive session in a trusted directory, on a turn the "
                "user started."
            )
        if self._dispatcher is None or self._catalog is None or self._bridge is None:
            if self._get_session is None:
                raise RuntimeError("CodeModeController is not bound to a session")
            self.bind(self._get_session, workspace, get_owner=self._get_owner)
        assert self._dispatcher is not None
        assert self._catalog is not None
        assert self._bridge is not None
        max_conc = max(1, min(8, int(session.config.max_tool_concurrency)))
        config = PtcConfig(max_concurrent_reads=max_conc)
        runtime = PtcRuntime(
            workspace,
            self._dispatcher,
            config,
            command_wrapper=wrapper,
            tape=_LiveTapeProxy(self._session_getter()),
            allow_predicate=self._dispatcher.is_allowed,
            is_read_only=self._dispatcher.is_read_only,
            catalog=self._catalog,
            store_bridge=self._bridge,
        )
        old_runtime = self._ptc_runtime
        self._ptc_runtime = runtime
        if old_runtime is not None:
            await old_runtime.aclose()
        worker_label = (
            "an isolated sandboxed worker"
            if sandboxed
            else "an UNSANDBOXED worker (requires explicit per-call approval)"
        )
        tool_def = ToolDefinition(
            name=TOOL_NAME,
            description=(
                f"Run Python in {worker_label}: "
                "`await tools.<name>(...)` calls tools (parallel via "
                "`asyncio.gather` for reads), `print()`/`text()`/"
                "`inspect(value, label)` emit output, `store(k, v)`/"
                "`load(k)` persist branch-scoped state, `await api(...)`/"
                "`search_tools(...)` discover APIs, and `return` yields "
                "a JSON value. Call nested tools with keyword arguments "
                "only, e.g. `r = await tools.read(path='README.md')`; "
                "nested calls return `{status, content, metadata}` dicts "
                "and ordinary failures do not raise, so check `r['status']`. "
                "`import asyncio` explicitly when using `asyncio.gather`; "
                "`store(k, None)` deletes a key; at most 50 nested calls "
                "per run."
            ),
            input_model=RunCodeInput,
            handler=self._make_handler(runtime),
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.RUN_SHELL,
            timeout_seconds=600.0,
        )
        self._tool_def = tool_def
        self.sandboxed = sandboxed
        self.sandbox_backend = backend
        await self._apply(tool_def, mode)
        self.mode = mode
        self._initialized = True
        return self.status_summary()

    def _session_getter(self) -> Callable[[], RuntimeSession]:
        if self._get_session is None:
            raise RuntimeError("CodeModeController is not bound to a session")
        return self._get_session

    def _make_handler(self, runtime: PtcRuntime) -> Any:
        async def handler(
            input_data: Any, context: ToolContext | None = None
        ) -> ToolOutput:
            parent_id = context.tool_call_id if context else "run_code"
            pinned = self._session()
            tokens = bind_parent_call(parent_id, session=pinned)
            try:
                return await runtime.run(input_data, context)
            finally:
                reset_parent_call(tokens)

        return handler

    async def _apply(self, tool_def: Any, target_mode: CodeMode) -> None:
        session = self._session()
        if TOOL_NAME in session.tools.names():
            session.tools.remove(TOOL_NAME)
        session.tools.register(tool_def)
        if target_mode == "only":
            session.tools.set_model_filter(self._callable_in_only_mode)
        else:
            session.tools.set_model_filter(None)
        self._subscribe(session)

    def _subscribe(self, session: RuntimeSession) -> None:
        session_id = id(session)
        if self._bus_unsub is not None and self._bus_session_id == session_id:
            return
        self._unsubscribe()
        self._bus_unsub = session.bus.subscribe(
            self._before_tool_call, event_type=BeforeToolCall
        )
        self._bus_session_id = session_id

    def _unsubscribe(self) -> None:
        if self._bus_unsub is not None:
            self._bus_unsub()
            self._bus_unsub = None
            self._bus_session_id = None

    def owns_run_code_tool(self, session: RuntimeSession) -> bool:
        """Return True iff ``session``'s registered ``run_code`` is owned by us."""
        if self._tool_def is None or TOOL_NAME not in session.tools.names():
            return False
        return session.tools.get(TOOL_NAME) is self._tool_def

    def rebind_after_reload(self) -> None:
        """Re-apply registration/filter/hook on a rebuilt session."""
        if not self._is_permitted() or self.mode == "off" or self._tool_def is None:
            return
        session = self._session()
        if TOOL_NAME in session.tools.names():
            if session.tools.get(TOOL_NAME) is not self._tool_def:
                # An unrelated extension registered ``run_code`` on reload:
                # disable ourselves rather than granting a sandbox waiver to it.
                self._unsubscribe()
                session.tools.set_model_filter(None)
                self._tool_def = None
                self.sandboxed = False
                self.sandbox_backend = "none"
                self.mode = "off"
                return
        else:
            session.tools.register(self._tool_def)
        if self.mode == "only":
            session.tools.set_model_filter(self._callable_in_only_mode)
        else:
            session.tools.set_model_filter(None)
        self._subscribe(session)

    async def _before_tool_call(self, event: BeforeToolCall) -> Any:
        if self.mode == "off":
            return None
        if event.decision is not None and not event.decision.allowed:
            return None
        if event.tool_name == TOOL_NAME:
            refusal = self._run_code_refusal()
            return _deny(event, refusal) if refusal else None
        if (
            self.mode == "only"
            and not is_nested_call(
                event.tool_call_id, executor=self._session().executor
            )
            and not is_subagent_context()
            and not self._callable_in_only_mode(
                self._session().tools.get(event.tool_name)
            )
        ):
            return _deny(
                event,
                f"Code Mode 'only' is active: call '{event.tool_name}' via "
                f"`run_code` (`await tools.{event.tool_name}(...)`).",
            )
        return None

    def _run_code_refusal(self) -> str | None:
        """Why ``run_code`` must not run now, judged per call, not at activation."""
        if self._get_is_internal():
            return "run_code is not permitted in an internal session"
        if self.sandboxed:
            return None
        if UNATTENDED_TURN.get():
            return "unsandboxed run_code refused: the user did not start this turn"
        if self._session().executor.policy is None or not self._approval_enforced:
            return "unsandboxed run_code refused without an approval policy"
        return None

    def _callable_in_only_mode(self, tool: ToolDefinition) -> bool:
        """Pinned tools, plus direct reads while the mode blocks ``run_code``."""
        if tool.name in ONLY_MODE_PINNED:
            return True
        owner = self._get_owner() if self._get_owner is not None else None
        return getattr(owner, "effective_permission_mode", None) in (
            "plan",
            "ro",
        ) and tool.side_effect in (ToolSideEffect.NONE, ToolSideEffect.READ)

    def prompt_section(self) -> str:
        """Return the cache-stable Code Mode prompt block (``''`` when off)."""
        if self.mode == "off":
            return ""
        namespaces: list[str] = []
        if self._catalog is not None:
            try:
                namespaces = self._catalog.namespaces()
            except Exception:
                namespaces = []
        if self._is_fs_mode():
            namespaces = [n for n in namespaces if not n.startswith("mcp__")]
        listing = ", ".join(namespaces) if namespaces else "(none registered)"
        return (
            "# Code Mode\n"
            f"Mode: {self.mode}. Tool namespaces: {listing}.\n"
            "Use `run_code` to orchestrate tools from Python: "
            "`await tools.<name>(...)` calls tools (gather reads in parallel), "
            "`await api(...)`, `await search_tools(query)`, "
            "`await describe_tool(name)`, and `await describe_namespace(name)` "
            "discover APIs. `print()`/`text()`/`inspect(value, label)` emit "
            "output; `store(key, value)`/`load(key)` persist branch-scoped "
            "state across runs. Return a JSON value. "
            "Example: `r = await tools.read(path='README.md')` returns "
            "`{status, content, metadata}`; ordinary nested failures do not "
            "raise, so check `r['status']`. `import asyncio` explicitly for "
            "gather; `store(k, None)` deletes a key; max 50 calls per run.\n"
        )

    def status_summary(self) -> str:
        """Return a one-line status for ``/codemode``."""
        if self.mode == "off":
            return f"Code Mode: off (desired: {self.desired_mode})."
        sandbox = "sandboxed" if self.sandboxed else "unsandboxed"
        return f"Code Mode: {self.mode} ({sandbox}, backend: {self.sandbox_backend})."

    async def aclose(self) -> None:
        """Close the worker runtime and unsubscribe hooks."""
        self._unsubscribe()
        if self._ptc_runtime is not None:
            await self._ptc_runtime.aclose()
            self._ptc_runtime = None


__all__ = ["ONLY_MODE_PINNED", "CodeMode", "CodeModeController"]
