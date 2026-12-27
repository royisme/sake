"""Shared extension data models and registration API."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sake.agent.runtime.events import EventHandler, RuntimeEvent
from sake.agent.tools import ToolDefinition
from sake.agent.tools.operations import Operations
from sake.app.voice.types import SpeechServiceFactory
from sake.provider.client import ProviderClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CommandTemplate:
    """A user-authored slash command: a prompt template expanded into a turn."""

    name: str
    description: str
    body: str

    def expand(self, args: list[str]) -> str:
        """Substitute ``$ARGUMENTS`` and ``$1``..``$9``; text only, no eval."""
        text = self.body.replace("$ARGUMENTS", " ".join(args))
        for index in range(9, 0, -1):
            value = args[index - 1] if index - 1 < len(args) else ""
            text = text.replace(f"${index}", value)
        return text


@dataclass(frozen=True)
class Skill:
    """A discovered skill: name + description menu entry, body loaded on demand."""

    name: str
    description: str
    path: Path
    hidden: bool = False
    # Agent Skills ``disable-model-invocation``: kept off the model's catalog,
    # still loadable by name (``/skill:<name>`` or the ``skill`` tool).
    disable_model_invocation: bool = False


@dataclass(frozen=True)
class ExtensionDiagnostic:
    """Load-time diagnostic for one code module extension."""

    name: str
    path: Path
    error_type: str
    message: str


@dataclass
class ExtensionContext:
    """Lazy context exposed to trusted code-module extensions."""

    name: str
    workspace: Path
    _storage_dir: Path
    _runtime_getter: Callable[[], Any | None]
    _session_id_getter: Callable[[], str | None]
    _active: bool = True
    _tasks: dict[str, asyncio.Task[Any]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def active(self) -> bool:
        return self._active

    @property
    def storage_dir(self) -> Path:
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        return self._storage_dir

    @property
    def runtime(self) -> Any | None:
        self.assert_active()
        return self._runtime_getter()

    @property
    def session_id(self) -> str | None:
        self.assert_active()
        return self._session_id_getter()

    def assert_active(self) -> None:
        """Raise when an old context is used after reload."""
        if not self._active:
            msg = f"extension context is inactive: {self.name}"
            raise RuntimeError(msg)

    async def side_query(self, prompt: str, **kw: Any) -> str | None:
        if (rt := self.runtime) is None:
            return None
        return await rt.side_query(prompt, **kw)

    def spawn(self, key: str, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        try:
            self.assert_active()
            existing = self._tasks.pop(key, None)
            if existing is not None and not existing.done():
                existing.cancel()
            task = asyncio.create_task(coro)
        except Exception:
            coro.close()
            raise
        self._tasks[key] = task
        task.add_done_callback(lambda done: self._finish_task(key, done))
        return task

    def _finish_task(self, key: str, task: asyncio.Task[Any]) -> None:
        if self._tasks.get(key) is task:
            self._tasks.pop(key, None)
        if not task.cancelled() and (exc := task.exception()) is not None:
            logger.error(
                "extension %s task %r failed: %s", self.name, key, exc, exc_info=exc
            )

    def cancel(self, key: str) -> None:
        self.assert_active()
        task = self._tasks.pop(key, None)
        if task is not None and not task.done():
            task.cancel()

    async def emit(self, event: Any) -> None:
        self.assert_active()
        if isinstance(event, RuntimeEvent):
            raise TypeError("extensions cannot emit RuntimeEvent")
        session = getattr(self._runtime_getter(), "session", None)
        if (bus := getattr(session, "bus", None)) is not None:
            await bus.emit(event)

    def has_listener(self, event_type: type) -> bool:
        self.assert_active()
        session = getattr(self._runtime_getter(), "session", None)
        bus = getattr(session, "bus", None)
        return bool(bus.has_listener(event_type)) if bus is not None else False

    def deactivate(self) -> None:
        self._active = False
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        self._tasks.clear()


@dataclass
class ExtensionAPI:
    """Trusted code-module registration API."""

    context: ExtensionContext
    tools: list[ToolDefinition] = field(default_factory=list)
    commands: dict[str, CommandTemplate] = field(default_factory=dict)
    event_handlers: list[tuple[type | None, EventHandler]] = field(default_factory=list)
    providers: list[tuple[str, type[ProviderClient] | str]] = field(
        default_factory=list
    )
    operations: Operations | None = None
    speech_services: dict[str, SpeechServiceFactory] = field(default_factory=dict)

    def register_tool(self, tool: ToolDefinition) -> None:
        self.context.assert_active()
        self.tools.append(tool)

    def register_command(self, name: str, body: str, *, description: str = "") -> None:
        self.context.assert_active()
        self.commands[name] = CommandTemplate(name, description, body)

    def on(self, event_type: type | None, handler: EventHandler) -> None:
        self.context.assert_active()
        self.event_handlers.append((event_type, handler))

    def register_provider(
        self, name: str, provider: type[ProviderClient] | str
    ) -> None:
        self.context.assert_active()
        self.providers.append((name, provider))

    def register_speech_service(self, kind: str, factory: SpeechServiceFactory) -> None:
        """Make ``kind`` selectable as a voice-input service."""
        self.context.assert_active()
        self.speech_services[kind] = factory

    def use_operations(self, operations: Operations) -> None:
        self.context.assert_active()
        self.operations = operations


@dataclass
class ExtensionLoadResult:
    """Collected registrations and diagnostics from one load pass."""

    tools: list[ToolDefinition] = field(default_factory=list)
    commands: dict[str, CommandTemplate] = field(default_factory=dict)
    event_handlers: list[tuple[type | None, EventHandler]] = field(default_factory=list)
    contexts: list[ExtensionContext] = field(default_factory=list)
    diagnostics: list[ExtensionDiagnostic] = field(default_factory=list)
    operations: Operations | None = None
    speech_services: dict[str, SpeechServiceFactory] = field(default_factory=dict)
