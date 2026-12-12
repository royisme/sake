import asyncio
import os
import shutil
import signal

import pytest

import sake.agent.tools.extensions.code_search as code_search_module
import sake.agent.tools.extensions.web as web_module
from sake.agent.runtime.executor import ToolExecutor
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.types import RuntimeConfig, ToolExecutionStatus
from sake.agent.tools import ToolExecutionError, ToolTimeoutError
from sake.agent.tools.extensions import (
    code_search_available,
    code_search_definition,
    read_url_definition,
    register_available_extensions,
)
from sake.agent.tools.extensions.code_search import CodeSearchInput, code_search_tool
from sake.agent.tools.extensions.web import ReadUrlInput, read_url_tool
from sake.capability.tools import create_core_registry
from sake.provider.types import ChatCompletionMessageToolCall, Function


def test_extensions_register_without_changing_core_tool_api() -> None:
    core = create_core_registry()
    core_names = core.names()
    core_specs = core.model_specs()

    extended = create_core_registry()
    extended.register(code_search_definition())
    extended.register(read_url_definition())

    assert core_names == ["read", "write", "edit", "bash"]
    assert [spec["function"]["name"] for spec in core_specs] == core_names
    assert extended.names() == [
        "read",
        "write",
        "edit",
        "bash",
        "code_search",
        "read_url",
    ]


@pytest.mark.asyncio
async def test_read_url_extension_reads_bounded_http_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        web_module,
        "_fetch_url",
        lambda data: ("abcdef", {"url": data.url, "status": 200}),
    )

    result = await read_url_tool(
        ReadUrlInput(url="https://example.test/page", max_bytes=3)
    )

    assert result.content == "abc"
    assert result.metadata["truncated"] is True
    assert result.metadata["url"] == "https://example.test/page"


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "ftp://example.test/file", "data:text/plain,hello"],
)
@pytest.mark.asyncio
async def test_read_url_rejects_non_http_schemes(
    url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_data: ReadUrlInput) -> tuple[str, dict[str, object]]:
        raise AssertionError("unsupported scheme must not be fetched")

    monkeypatch.setattr(web_module, "_fetch_url", fail)

    with pytest.raises(ToolExecutionError, match="scheme"):
        await read_url_tool(ReadUrlInput(url=url))


def test_register_available_extensions_always_includes_read_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """read_url is always registered because urllib is stdlib."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)  # no rg
    registry = create_core_registry()
    names = register_available_extensions(registry)
    assert "read_url" in names
    assert "code_search" not in names
    assert "read_url" in registry.names()
    assert "code_search" not in registry.names()


def test_register_available_extensions_includes_code_search_when_rg_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """code_search is registered only when rg is found on PATH."""
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/rg")
    registry = create_core_registry()
    names = register_available_extensions(registry)
    assert "read_url" in names
    assert "code_search" in names
    assert registry.names() == [
        "read",
        "write",
        "edit",
        "bash",
        "read_url",
        "code_search",
    ]


def test_code_search_available_reflects_shutil_which(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert code_search_available() is False

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/rg")
    assert code_search_available() is True


@pytest.mark.asyncio
async def test_code_search_rejects_path_outside_workspace(tmp_path) -> None:
    registry = create_core_registry()
    registry.register(code_search_definition())
    executor = ToolExecutor(
        RuntimeConfig(workspace=tmp_path),
        registry,
        InMemoryTape(),
    )
    tool_call = ChatCompletionMessageToolCall(
        id="call-1",
        type="function",
        function=Function(
            name="code_search",
            arguments='{"pattern": "root", "path": "/etc"}',
        ),
    )

    batch = await executor.execute([tool_call])

    result = batch.results[0]
    assert result.status == ToolExecutionStatus.DENIED
    assert "path_escapes_workspace" in result.content
    assert "/etc" in result.content


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep is not installed")
@pytest.mark.asyncio
async def test_code_search_treats_leading_dash_pattern_as_pattern(tmp_path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("alpha\n--pre=touch marker\n", encoding="utf-8")

    result = await code_search_tool(
        CodeSearchInput(pattern="--pre=touch", path=str(target)),
    )

    assert "--pre=touch" in result.content
    assert result.metadata["exit_code"] == 0


class _HangingProcess:
    """Stand-in ripgrep child whose ``communicate`` never finishes."""

    pid = 987_654

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.waited = False

    async def communicate(self) -> tuple[bytes, bytes]:
        await asyncio.Event().wait()
        return b"", b""

    def kill(self) -> None:  # pragma: no cover - the killpg path is patched
        self.returncode = -9

    async def wait(self) -> int:
        self.waited = True
        self.returncode = -9
        return -9


def _stub_hanging_rg(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_HangingProcess, list[tuple[int, int]]]:
    process = _HangingProcess()

    async def fake_exec(*args: object, **kwargs: object) -> _HangingProcess:
        assert kwargs["start_new_session"] is True
        return process

    monkeypatch.setattr(code_search_module.asyncio, "create_subprocess_exec", fake_exec)
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    return process, killed


@pytest.mark.asyncio
async def test_code_search_timeout_kills_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process, killed = _stub_hanging_rg(monkeypatch)

    with pytest.raises(ToolTimeoutError, match="timed out"):
        await asyncio.wait_for(
            code_search_tool(CodeSearchInput(pattern="x", timeout_seconds=0.01)),
            timeout=2,
        )

    assert killed == [(process.pid, signal.SIGKILL)]
    assert process.waited is True


@pytest.mark.asyncio
async def test_code_search_cancellation_kills_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process, killed = _stub_hanging_rg(monkeypatch)
    task = asyncio.create_task(
        code_search_tool(CodeSearchInput(pattern="x", timeout_seconds=30))
    )
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)

    assert killed == [(process.pid, signal.SIGKILL)]
    assert process.waited is True
