"""Trusted code-module extension loading."""

import importlib.util
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

from sake import config
from sake.agent.runtime.events import EventHandler
from sake.agent.tools import ToolDefinition
from sake.agent.tools.operations import Operations
from sake.app.extensions.models import (
    CommandTemplate,
    ExtensionAPI,
    ExtensionContext,
    ExtensionDiagnostic,
    ExtensionLoadResult,
)
from sake.app.voice.types import SpeechServiceFactory
from sake.provider.client import ProviderClientFactory

SetupFn = Callable[[ExtensionAPI], Any]


class ExtensionManager:
    """Discover, load, and reload trusted workspace code-module extensions."""

    def __init__(
        self,
        extensions_dir: Path,
        *,
        workspace: Path,
        runtime_getter: Callable[[], Any | None],
        session_id_getter: Callable[[], str | None],
        trusted: bool = False,
        builtins: Sequence[tuple[str, SetupFn]] = (),
        load_workspace_extensions: bool = True,
    ) -> None:
        self.extensions_dir = extensions_dir
        self.workspace = workspace
        self.runtime_getter = runtime_getter
        self.session_id_getter = session_id_getter
        self._trusted = bool(trusted)
        self._load_workspace_extensions = bool(load_workspace_extensions)
        self._builtins = tuple(builtins)
        self.result = ExtensionLoadResult()
        self._builtin_tool_names: set[str] = set()

    @property
    def tools(self) -> list[ToolDefinition]:
        return list(self.result.tools)

    @property
    def commands(self) -> dict[str, CommandTemplate]:
        return dict(self.result.commands)

    @property
    def event_handlers(self) -> list[tuple[type | None, EventHandler]]:
        return list(self.result.event_handlers)

    @property
    def diagnostics(self) -> list[ExtensionDiagnostic]:
        return list(self.result.diagnostics)

    @property
    def operations(self) -> Operations | None:
        return self.result.operations

    @property
    def speech_services(self) -> dict[str, SpeechServiceFactory]:
        return dict(self.result.speech_services)

    @property
    def contexts(self) -> list[ExtensionContext]:
        return list(self.result.contexts)

    def reload(self) -> ExtensionLoadResult:
        """Deactivate old contexts and load builtin and workspace extensions."""
        for context in self.result.contexts:
            context.deactivate()
        self.result = ExtensionLoadResult()
        self._builtin_tool_names = set()
        for name, setup_fn in self._builtins:
            self._load_entry(
                name=name,
                path=Path(f"<builtin:{name}>"),
                storage_dir=config.project_dir(self.workspace) / "extensions" / name,
                source=setup_fn,
            )
        if not self._load_workspace_extensions:
            return self.result
        if not self.extensions_dir.is_dir():
            return self.result
        if not self._trusted:
            if any(path.is_file() for path in self.extensions_dir.glob("*.py")):
                self.result.diagnostics.append(
                    ExtensionDiagnostic(
                        name="<workspace>",
                        path=self.extensions_dir,
                        error_type="UntrustedWorkspace",
                        message="extensions skipped: workspace not trusted",
                    )
                )
            return self.result
        for path in sorted(self.extensions_dir.glob("*.py")):
            self._load_one(path)
        return self.result

    def _load_one(self, path: Path) -> None:
        self._load_entry(
            name=path.stem,
            path=path,
            storage_dir=self.workspace / ".sake" / "extensions" / ".state" / path.stem,
            source=path,
        )

    def _load_entry(
        self,
        *,
        name: str,
        path: Path,
        storage_dir: Path,
        source: SetupFn | Path,
    ) -> None:
        context = ExtensionContext(
            name=name,
            workspace=self.workspace,
            _storage_dir=storage_dir,
            _runtime_getter=self.runtime_getter,
            _session_id_getter=self.session_id_getter,
        )
        api = ExtensionAPI(context)
        try:
            setup = (
                getattr(_load_module(source), "setup", None)
                if isinstance(source, Path)
                else source
            )
            if not callable(setup):
                msg = "extension module must define setup(api)"
                raise RuntimeError(msg)
            setup(api)
            if taken := api.speech_services.keys() & self.result.speech_services:
                msg = f"speech service already registered: {', '.join(sorted(taken))}"
                raise RuntimeError(msg)
            for provider_name, provider in api.providers:
                if isinstance(provider, str):
                    ProviderClientFactory.register_lazy(provider_name, provider)
                else:
                    ProviderClientFactory.register(provider_name, provider)
        except Exception as exc:
            context.deactivate()
            self.result.diagnostics.append(
                ExtensionDiagnostic(
                    name=name,
                    path=path,
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )
            return
        self.result.contexts.append(context)
        if isinstance(source, Path):
            # A workspace tool replaces the built-in one of the same name.
            names = {tool.name for tool in api.tools} & self._builtin_tool_names
            self.result.tools = [
                tool for tool in self.result.tools if tool.name not in names
            ]
            self._builtin_tool_names -= names
        else:
            self._builtin_tool_names |= {tool.name for tool in api.tools}
        self.result.tools.extend(api.tools)
        self.result.commands.update(api.commands)
        self.result.event_handlers.extend(api.event_handlers)
        self.result.speech_services.update(api.speech_services)
        if api.operations is not None:
            self.result.operations = api.operations


def _load_module(path: Path) -> ModuleType:
    module_name = f"sake_workspace_extension_{path.stem}_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        msg = f"cannot load extension module: {path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
