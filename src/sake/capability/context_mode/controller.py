"""ContextModeController + env resolution for context mode."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from sake.agent.runtime import RuntimeSession
from sake.agent.runtime.events import AfterToolCall
from sake.agent.tools.operations import Operations
from sake.capability.context_mode.interceptor import ContextInterceptor
from sake.capability.context_mode.store import ContextStore, probe_fts5
from sake.capability.context_mode.tools import make_context_tools

ContextMode = Literal["off", "on"]

CONTEXT_MODE_ENV = "SAKE_CONTEXT_MODE"
CTX_TOOL_NAMES: tuple[str, ...] = (
    "ctx_index",
    "ctx_search",
    "ctx_stats",
    "ctx_purge",
)


def effective_context_mode(prefs_mode: ContextMode | None) -> ContextMode:
    """Resolve context mode from env, then prefs, defaulting to ``off``."""
    raw = os.environ.get(CONTEXT_MODE_ENV, "").strip().lower()
    if raw in ("off", "on"):
        return raw  # type: ignore[return-value]
    return prefs_mode or "off"


class ContextModeController:
    """Owns the context-mode store, tools, and interceptor for one session."""

    def __init__(
        self,
        *,
        get_session: Callable[[], RuntimeSession] | None = None,
        workspace: Path | None = None,
        desired_mode: ContextMode = "off",
        get_session_id: Callable[[], str] | None = None,
        operations: Operations | None = None,
        get_operations: Callable[[], Operations | None] | None = None,
        allowed_tools: frozenset[str] | None = None,
        get_is_internal: Callable[[], bool] = lambda: False,
        get_trusted: Callable[[], bool | None] | None = None,
    ) -> None:
        self.mode: ContextMode = "off"
        self.desired_mode: ContextMode = desired_mode
        self._get_session = get_session
        self._workspace = workspace
        self._get_session_id = get_session_id or (lambda: "default")
        self._operations = operations
        self._get_operations = get_operations
        self._allowed_tools = allowed_tools
        self._get_is_internal = get_is_internal
        self._get_trusted = get_trusted
        self._store: ContextStore | None = None
        self._interceptor: ContextInterceptor | None = None
        self._tool_defs: list[Any] = []
        self._bus_unsub: Callable[[], None] | None = None
        self._bus_session_id: int | None = None
        self._initialized = False
        self._initializing = False

    def _current_tape(self) -> Any | None:
        try:
            return self._session().tape
        except RuntimeError:
            return None

    def _resolve_operations(self) -> Operations | None:
        if self._get_operations is not None:
            return self._get_operations()
        return self._operations

    def _owns_ctx_search(self, session: RuntimeSession) -> bool:
        if "ctx_search" not in self._permitted_tools():
            return False
        owned = {tool_def.name: tool_def for tool_def in self._tool_defs}
        definition = owned.get("ctx_search")
        return (
            definition is not None
            and "ctx_search" in session.tools.names()
            and session.tools.get("ctx_search") is definition
        )

    def _permitted_tools(self) -> set[str]:
        if self._get_is_internal():
            return set()
        if self._allowed_tools is None:
            return set(CTX_TOOL_NAMES)
        return {name for name in CTX_TOOL_NAMES if name in self._allowed_tools}

    def set_operations(self, operations: Operations | None) -> None:
        """Update the live ``Operations`` backend (called on reload)."""
        self._operations = operations

    @property
    def store(self) -> ContextStore | None:
        """Return the live store, if context mode is on."""
        return self._store

    def bind(
        self,
        session_getter: Callable[[], RuntimeSession],
        workspace: Path,
        *,
        get_session_id: Callable[[], str] | None = None,
        operations: Operations | None = None,
    ) -> None:
        """Bind live getters (safe across reload/replace_record)."""
        self._get_session = session_getter
        self._workspace = Path(workspace)
        if get_session_id is not None:
            self._get_session_id = get_session_id
        if operations is not None:
            self._operations = operations
        self._bus_session_id = None

    def _session(self) -> RuntimeSession:
        if self._get_session is None:
            raise RuntimeError("ContextModeController is not bound to a session")
        return self._get_session()

    def _workspace_path(self) -> Path:
        if self._workspace is not None:
            return self._workspace
        return self._session().config.workspace

    async def ensure_initialized(self) -> None:
        """Activate ``desired_mode`` once, at first-turn time."""
        if self._initialized or self._initializing or self.desired_mode == "off":
            return
        self._initializing = True
        try:
            await self.set_mode(self.desired_mode)
        except Exception:
            self._initialized = True
            raise
        finally:
            self._initializing = False

    async def set_mode(self, mode: ContextMode) -> str:
        """Apply ``on``/``off`` and return a status line."""
        self.desired_mode = mode
        if mode == "off":
            return await self._disable()
        return await self._enable()

    async def _enable(self) -> str:
        permitted = self._permitted_tools()
        if not permitted:
            self.mode = "off"
            self._initialized = True
            return "Context Mode is not permitted for restricted or internal sessions."
        ok, reason = probe_fts5()
        if not ok:
            self.mode = "off"
            self._initialized = True
            return (
                "Context Mode unavailable: SQLite FTS5 probe failed "
                f"({reason}). Context mode stays off."
            )
        session = self._session()
        owned = {tool_def.name: tool_def for tool_def in self._tool_defs}
        for name in permitted:
            if name in session.tools.names() and session.tools.get(
                name
            ) is not owned.get(name):
                self.mode = "off"
                self._initialized = True
                return (
                    f"Cannot enable Context Mode: external tool '{name}' "
                    "is already registered."
                )
        store = self._store
        created_store = False
        if store is None:
            candidate = ContextStore(self._workspace_path())
            try:
                await candidate.init()
            except Exception:
                await candidate.aclose()
                self.mode = "off"
                self._initialized = True
                raise
            store = candidate
            created_store = True
        workspace = self._workspace_path()
        interceptor = ContextInterceptor(
            store,
            workspace=workspace,
            get_session_id=self._get_session_id,
            enabled=False,
            get_trusted=self._get_trusted,
            get_executor=lambda: self._session().executor,
        )
        all_defs = make_context_tools(
            store,
            workspace=workspace,
            get_session_id=self._get_session_id,
            get_operations=self._resolve_operations,
            get_trusted=self._get_trusted,
            get_tape=self._current_tape,
        )
        tool_defs = [td for td in all_defs if td.name in permitted]
        try:
            for tool_def in tool_defs:
                if tool_def.name in session.tools.names():
                    session.tools.remove(tool_def.name)
                session.tools.register(tool_def)
        except Exception:
            if created_store:
                await store.aclose()
            raise
        self._store = store
        self._interceptor = interceptor
        self._tool_defs = tool_defs
        interceptor.enabled = self._owns_ctx_search(session)
        self._subscribe(session)
        self.mode = "on"
        self._initialized = True
        return self.status_summary()

    async def _disable(self) -> str:
        self._unsubscribe()
        if self._interceptor is not None:
            self._interceptor.enabled = False
        try:
            session = self._session()
        except RuntimeError:
            session = None
        if session is not None:
            owned = {tool_def.name: tool_def for tool_def in self._tool_defs}
            for name, tool_def in owned.items():
                if (
                    name in session.tools.names()
                    and session.tools.get(name) is tool_def
                ):
                    session.tools.remove(name)
        self._tool_defs = []
        self._interceptor = None
        if self._store is not None:
            await self._store.aclose()
            self._store = None
        self.mode = "off"
        self._initialized = True
        return "Context Mode off."

    def _subscribe(self, session: RuntimeSession) -> None:
        if self._interceptor is None:
            return
        session_id = id(session)
        if self._bus_unsub is not None and self._bus_session_id == session_id:
            return
        self._unsubscribe()
        self._bus_unsub = session.bus.subscribe(
            self._interceptor.handle, event_type=AfterToolCall
        )
        self._bus_session_id = session_id

    def _unsubscribe(self) -> None:
        if self._bus_unsub is not None:
            self._bus_unsub()
            self._bus_unsub = None
            self._bus_session_id = None

    def rebind_after_reload(self) -> None:
        """Re-register tools and resubscribe on a rebuilt session."""
        if self.mode != "on" or not self._permitted_tools():
            if self._interceptor is not None:
                self._interceptor.enabled = False
            return
        session = self._session()
        collision = False
        for tool_def in self._tool_defs:
            if tool_def.name not in session.tools.names():
                session.tools.register(tool_def)
            elif session.tools.get(tool_def.name) is not tool_def:
                collision = True
        if self._interceptor is not None:
            self._interceptor.enabled = not collision and self._owns_ctx_search(session)
        self._subscribe(session)

    def prompt_section(self) -> str:
        """Return the cache-stable Context Mode prompt block."""
        if self.mode != "on":
            return ""
        return (
            "# Context Mode\n"
            "Oversized tool outputs are indexed into a searchable "
            "SQLite FTS5 store instead of flooding context. "
            'Use `ctx_search(queries=["<keywords>"])` to inspect '
            "indexed sections, `ctx_index` to index files or inline "
            "text, `ctx_stats` for savings, and `ctx_purge` to delete "
            "sources. Lines like "
            "`[context-mode indexed sN: ...]` in tool output are "
            "pointers: search that source for the full content.\n"
        )

    def status_summary(self) -> str:
        """Return a one-line status for ``/context-mode``."""
        if self.mode == "off":
            return f"Context Mode: off (desired: {self.desired_mode})."
        return "Context Mode: on (SQLite FTS5 dual-index store open)."

    async def stats_summary(self) -> str:
        """Return formatted stats for ``/context-mode stats``."""
        if self._store is None or self.mode == "off":
            return self.status_summary()
        stats = await self._store.stats(self._get_session_id())
        return (
            f"Context Mode: on. Session sources: {stats.session_sources} "
            f"({stats.session_chunks} chunks); project sources: "
            f"{stats.project_sources} ({stats.project_chunks} chunks); "
            f"auto raw: {stats.auto_raw_bytes:,} B, returned: "
            f"{stats.returned_bytes:,} B, saved: {stats.saved_bytes:,} B "
            f"({stats.saved_fraction * 100:.1f}%)."
        )

    async def purge_session(self) -> str:
        """Purge the current session's indexed sources."""
        if self._store is None or self.mode == "off":
            return self.status_summary()
        removed = await self._store.purge(self._get_session_id(), scope="session")
        return f"Purged {removed} context source(s) for this session."

    async def aclose(self) -> None:
        """Unsubscribe the interceptor and close the store."""
        self._unsubscribe()
        if self._interceptor is not None:
            self._interceptor.enabled = False
        if self._store is not None:
            await self._store.aclose()
            self._store = None
