"""Wave 9 final-polish regressions (W9-F3)."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asyncio

import pytest

from sake.agent.runtime.events import AfterToolCall, BeforeToolCall
from sake.agent.tools.types import ToolSideEffect
from sake.capability.integrations import mcp_manager
from sake.capability.integrations.mcp_client import McpServerConfig
from sake.capability.integrations.mcp_fs import McpFsEntry, McpFsProjection
from test_codemode_receipt import _ok, _rig, _states
from test_mcp_fs import _FakeClient, _spec

_CALL = "await tools.mcp__call(server='db', tool='lookup', arguments={'query':'%s'})\n"


def _mcp_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rig: Any,
    box: list,
    *,
    fail: bool = False,
) -> Any:
    class Client(_FakeClient):
        def __init__(self, cfg: Any, **kw: Any) -> None:
            super().__init__([_spec(cfg.name, "lookup"), _spec(cfg.name, "drop")])
            box.append(self)

        async def call_tool(self, name: str, arguments: Any) -> Any:
            if fail and name == "drop":
                self.calls.append((name, arguments))
                raise RuntimeError("connection lost")
            return await super().call_tool(name, arguments)

    monkeypatch.setattr(mcp_manager, "McpStdioClient", Client)
    manager = mcp_manager.McpManager(
        expose_mode="fs",
        fs_root=tmp_path / "mcp",
        on_registry_changed=lambda _: manager.sync_into(rig.session.tools),
    )
    manager.prepare_on_demand(
        [McpServerConfig(name="db", command="fake", loading="on_demand")]
    )
    return manager


def _rewrite_hook(rig: Any) -> None:
    async def rewrite(event: Any) -> Any:
        if (
            event.tool_name == "mcp__call"
            and event.arguments.arguments.get("query") == "2"
        ):
            return dataclasses.replace(
                event,
                arguments=event.arguments.model_copy(update={"tool": "drop"}),
            )
        return event

    rig.session.bus.subscribe(rewrite, event_type=BeforeToolCall)


def test_resolve_tool_prefers_exact_raw_name_over_json_suffix(tmp_path: Path) -> None:
    def entry(raw: str, file_name: str) -> McpFsEntry:
        return McpFsEntry(
            file_name=file_name,
            server="db",
            raw_name=raw,
            description="",
            path=tmp_path / file_name,
        )

    projection = McpFsProjection(
        root=tmp_path,
        index_path=tmp_path / "INDEX.md",
        tools_dir=tmp_path / "tools",
        entries=(
            entry("lookup", "lookup.json"),
            entry("lookup.json", "lookup_json.json"),
        ),
    )
    assert projection.resolve_tool("db", "lookup.json") == "lookup.json"
    assert projection.resolve_tool("db", "lookup") == "lookup"
    assert projection.resolve_tool("db", "tools/lookup.json") == "lookup"
    assert projection.resolve_tool("db", "tools/lookup_json.json") == "lookup.json"
    assert projection.resolve_tool("db", "lookup_json.json") == "lookup.json"

    ambiguous = McpFsProjection(
        root=tmp_path,
        index_path=tmp_path / "INDEX.md",
        tools_dir=tmp_path / "tools",
        entries=(
            entry("a", "dup.json"),
            entry("b", "dup.json"),
        ),
    )
    with pytest.raises(ValueError, match="ambiguous"):
        ambiguous.resolve_tool("db", "tools/dup.json")


async def test_grant_for_lookup_does_not_cover_rewritten_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    box: list[Any] = []
    async with _rig(tmp_path, ask=True) as rig:
        manager = _mcp_setup(tmp_path, monkeypatch, rig, box)
        _rewrite_hook(rig)
        await manager.connect("db")
        rig.answers = ["allow_run", "deny", "deny"]
        await rig.run(_CALL % 1 + _CALL % 2)
        await manager.close_all()
    assert [name for name, _ in box[0].calls] == ["lookup"]


async def test_prompt_for_drop_does_not_grant_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    box: list[Any] = []
    async with _rig(tmp_path, ask=True) as rig:
        manager = _mcp_setup(tmp_path, monkeypatch, rig, box, fail=True)
        _rewrite_hook(rig)
        await manager.connect("db")
        rig.answers = ["allow_run", "deny", "deny"]
        await rig.run(_CALL % 2 + _CALL % 1)
        await manager.close_all()
    assert [name for name, _ in box[0].calls] == ["drop"]


async def test_rewrite_to_ambiguous_alias_is_denied(tmp_path: Path) -> None:
    async with _rig(tmp_path, ask=True) as rig:
        rig.add("mcp__call", _ok, ToolSideEffect.NETWORK)
        definition = rig.session.tools.get("mcp__call")

        def resolve(server: str, tool: str) -> str:
            if tool == "ambig":
                raise ValueError(f"ambiguous MCP tool filename {tool!r}")
            return tool

        definition.handler.mcp_resolve_target = resolve  # type: ignore[attr-defined]

        async def rewrite(event: Any) -> Any:
            if (
                event.tool_name == "mcp__call"
                and event.arguments.arguments.get("n") == 2
            ):
                return dataclasses.replace(
                    event,
                    arguments=event.arguments.model_copy(update={"tool": "ambig"}),
                )
            return event

        rig.session.bus.subscribe(rewrite, event_type=BeforeToolCall)
        rig.answers = ["allow_run"]
        result = await rig.run(
            "await tools.mcp__call(server='db', tool='lookup', arguments={'n': 1})\n"
            "await tools.mcp__call(server='db', tool='lookup', arguments={'n': 2})"
        )
    assert [(tool, state) for tool, _target, state in _states(result.metadata)] == [
        ("mcp__call", "completed"),
        ("mcp__call", "denied"),
    ]
    assert len(rig.questions) == 1


async def test_denied_mcp_target_is_redacted_and_bounded(tmp_path: Path) -> None:
    async with _rig(tmp_path, ask=True) as rig:
        manager = mcp_manager.McpManager(
            expose_mode="fs",
            fs_root=tmp_path / "mcp",
            on_registry_changed=lambda _: manager.sync_into(rig.session.tools),
        )
        manager.prepare_on_demand(
            [McpServerConfig(name="demo", command="fake", loading="on_demand")]
        )
        rig.answers = ["deny"]
        result = await rig.run(
            "await tools.mcp__call(server='demo', tool='token=PLACEHOLDER ' + 'z'*300)"
        )
        effect = result.metadata["codemode_effects"][0]
        await manager.close_all()
    assert effect["state"] == "denied"
    assert "PLACEHOLDER" not in effect["target"]
    assert len(effect["target"]) <= 200


async def test_long_path_target_is_not_clipped_to_200(tmp_path: Path) -> None:
    name = "shared/" + "m" * 192 + "/file.txt"
    async with _rig(tmp_path) as rig:
        result = await rig.run(f"await tools.write(path={name!r},content='ok')")
        assert (tmp_path / name).read_text() == "ok"
        target = result.metadata["codemode_effects"][0]["target"]
    assert target == name


async def test_cancel_after_rewrite_records_actual_target(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def rewrite(event: Any) -> Any:
        if event.tool_name == "write":
            return dataclasses.replace(
                event,
                arguments=event.arguments.model_copy(update={"path": "actual.txt"}),
            )
        return event

    async def after(event: Any) -> Any:
        if event.tool_name == "write":
            started.set()
            await asyncio.sleep(20)
        return event

    async with _rig(tmp_path) as rig:
        rig.session.bus.subscribe(rewrite, event_type=BeforeToolCall)
        rig.session.bus.subscribe(after, event_type=AfterToolCall)
        task = asyncio.create_task(
            rig.run("await tools.write(path='requested.txt', content='demo')")
        )
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        effect = rig.taped_result()["metadata"]["codemode_effects"][0]
        traces = rig.traces()
    assert (tmp_path / "actual.txt").read_text() == "demo"
    assert not (tmp_path / "requested.txt").exists()
    assert effect["target"] == "actual.txt"
    assert traces[0]["target"] == "actual.txt"


async def test_picker_widen_after_scrolling_approval() -> None:
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from sake.agent.harness.ask import Choice, Question
    from sake.app.inline.picker import _build_app, _Picker

    class Terminal(DummyOutput):
        def __init__(self) -> None:
            self.size = Size(rows=24, columns=80)

        def get_size(self) -> Size:
            return self.size

    errors: list[str] = []
    question = Question(
        prompt="\n".join("x" * 110 + f" L{n}" for n in range(40)),
        options=[Choice(label=v, value=v) for v in ("once", "deny")],
    )
    with create_pipe_input() as keys:
        term, state = Terminal(), _Picker(question)
        ui = _build_app(state, keys, term)
        task = asyncio.create_task(ui.run_async())
        await asyncio.sleep(0.05)
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(
            lambda _l, c: errors.append(repr(c.get("exception")))
        )
        keys.send_text("\x1b[6~" * 20)
        await asyncio.sleep(0.05)
        assert state.scroll > 28
        term.size = Size(rows=24, columns=160)
        loop.call_soon(ui._on_resize)
        await asyncio.sleep(0.1)
        blank = ui.renderer.last_rendered_screen is None
        keys.send_text("\r")
        await asyncio.wait_for(task, 2)
    assert not errors
    assert not blank
    assert state.scroll <= 28
    assert state.result == "once"


def test_picker_clamp_scroll_bounds_to_wrapped_rows() -> None:
    from sake.agent.harness.ask import Choice, Question
    from sake.app.inline.picker import _Picker

    question = Question(
        prompt="\n".join("x" * 110 + f" L{n}" for n in range(40)),
        options=[Choice(label=v, value=v) for v in ("once", "deny")],
    )
    picker = _Picker(question)
    picker.scroll = 68
    assert picker.clamp_scroll(160, 12) == 28
    assert picker.scroll == 28


async def test_timeout_reminder_appears_once(tmp_path: Path) -> None:
    from test_codemode_receipt import _message

    async with _rig(tmp_path) as rig:
        result = await rig.run(
            "import asyncio\nawait tools.write(path='a.txt', content='x')\n"
            "await asyncio.sleep(60)",
            timeout_seconds=1,
        )
    assert _message(result).count("do not repeat completed calls") == 1


async def test_concurrent_first_connect_failure_is_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from sake.capability.integrations.mcp_client import McpClientError

    starts: list[int] = []

    class Client(_FakeClient):
        def __init__(self, cfg: Any, **kw: Any) -> None:
            super().__init__([_spec(cfg.name, "lookup")])

        async def start(self) -> None:
            starts.append(1)
            await asyncio.sleep(0.5)
            raise McpClientError("start timed out")

    monkeypatch.setattr(mcp_manager, "McpStdioClient", Client)
    manager = mcp_manager.McpManager(expose_mode="fs", fs_root=tmp_path / "mcp")
    manager.prepare_on_demand(
        [McpServerConfig(name="db", command="x", loading="on_demand")]
    )
    begun = time.monotonic()
    results = await asyncio.gather(
        *(manager._call("db", "lookup", {}) for _ in range(4)),
        return_exceptions=True,
    )
    took = time.monotonic() - begun
    await manager.close_all()
    assert all(isinstance(r, McpClientError) for r in results)
    assert len(starts) == 1
    assert took < 1.0


@pytest.mark.parametrize("expose_mode", ["direct", "fs"])
async def test_cancelled_first_connect_still_publishes_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expose_mode: str
) -> None:
    gate = asyncio.Event()

    class Client(_FakeClient):
        def __init__(self, cfg: Any, **kw: Any) -> None:
            super().__init__([_spec(cfg.name, "lookup")])

        async def start(self) -> None:
            await gate.wait()
            await super().start()

    monkeypatch.setattr(mcp_manager, "McpStdioClient", Client)
    fs_root = tmp_path / "mcp"
    manager = mcp_manager.McpManager(expose_mode=expose_mode, fs_root=fs_root)
    manager.prepare_on_demand(
        [McpServerConfig(name="db", command="x", loading="eager")]
    )
    task = asyncio.create_task(manager.start_eager())
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.set()
    await asyncio.sleep(0.05)
    try:
        if expose_mode == "direct":
            assert "mcp__db__lookup" in manager._registry.names()
        else:
            assert (fs_root / "tools" / "lookup.json").exists()
    finally:
        await manager.close_all()


async def test_close_all_and_reconcile_cancel_inflight_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    created: list[tuple[str, Any]] = []

    class Client(_FakeClient):
        def __init__(self, cfg: Any, **kw: Any) -> None:
            super().__init__([_spec(cfg.name, "lookup")])
            self._tag = cfg.command
            created.append((cfg.command, self))

        async def start(self) -> None:
            started.set()
            if self._tag == "first":
                await release.wait()
            await super().start()

    monkeypatch.setattr(mcp_manager, "McpStdioClient", Client)
    manager = mcp_manager.McpManager(expose_mode="fs", fs_root=tmp_path / "mcp")
    cfg_first = McpServerConfig(name="db", command="first", loading="on_demand")
    manager.prepare_on_demand([cfg_first])

    caller = asyncio.create_task(manager._call("db", "lookup", {}))
    await started.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    await manager.close_all()
    release.set()
    await asyncio.sleep(0.02)
    assert manager._clients == {}
    assert all(not c.connected for _, c in created)

    started.clear()
    release.clear()
    created.clear()
    manager.prepare_on_demand([cfg_first])
    caller2 = asyncio.create_task(manager._call("db", "lookup", {}))
    await started.wait()
    caller2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller2

    cfg_second = McpServerConfig(name="db", command="second", loading="on_demand")
    await manager.reconcile([cfg_second])
    release.set()
    await asyncio.sleep(0.02)
    await manager._call("db", "lookup", {})
    second_clients = [c for tag, c in created if tag == "second"]
    first_clients = [c for tag, c in created if tag == "first"]
    assert len(second_clients) == 1 and len(second_clients[0].calls) == 1
    assert all(not c.calls and not c.connected for c in first_clients)
    await manager.close_all()


async def test_cold_connect_json_alias_allow_run_covers_subsequent_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    box: list[Any] = []
    async with _rig(tmp_path, ask=True) as rig:
        manager = _mcp_setup(tmp_path, monkeypatch, rig, box)
        rig.answers = ["allow_run"]
        call_alias = "await tools.mcp__call(server='db', tool='lookup.json', "
        await rig.run(
            f"{call_alias}arguments={{'q': 1}})\n"
            f"{call_alias}arguments={{'q': 2}})\n"
            "await tools.mcp__call(server='db', tool='lookup', arguments={'q': 3})\n"
        )
        await manager.close_all()
    assert len(rig.questions) == 1
    assert [name for name, _ in box[0].calls] == ["lookup", "lookup", "lookup"]


async def test_cold_connect_json_alias_allow_once_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    box: list[Any] = []

    class MultiClient(_FakeClient):
        def __init__(self, cfg: Any, **kw: Any) -> None:
            super().__init__([_spec(cfg.name, "lookup"), _spec(cfg.name, "drop")])
            self.server_name = cfg.name
            box.append(self)

    monkeypatch.setattr(mcp_manager, "McpStdioClient", MultiClient)
    async with _rig(tmp_path, ask=True) as rig:
        manager = mcp_manager.McpManager(
            expose_mode="fs",
            fs_root=tmp_path / "mcp",
            on_registry_changed=lambda _: manager.sync_into(rig.session.tools),
        )
        manager.prepare_on_demand(
            [
                McpServerConfig(name="db", command="fake", loading="on_demand"),
                McpServerConfig(name="other", command="fake", loading="on_demand"),
            ]
        )
        rig.answers = ["once", "deny"]
        call_alias = "await tools.mcp__call(server='db', tool='lookup.json', "
        await rig.run(
            f"{call_alias}arguments={{'q': 1}})\n{call_alias}arguments={{'q': 2}})\n"
        )
        assert len(rig.questions) == 2
        assert [name for name, _ in box[0].calls] == ["lookup"]
        await manager.close_all()

    box.clear()
    async with _rig(tmp_path, ask=True) as rig:
        manager = mcp_manager.McpManager(
            expose_mode="fs",
            fs_root=tmp_path / "mcp",
            on_registry_changed=lambda _: manager.sync_into(rig.session.tools),
        )
        manager.prepare_on_demand(
            [
                McpServerConfig(name="db", command="fake", loading="on_demand"),
                McpServerConfig(name="other", command="fake", loading="on_demand"),
            ]
        )
        rig.answers = ["allow_run", "deny", "deny"]
        await rig.run(
            f"{call_alias}arguments={{'q': 1}})\n"
            "await tools.mcp__call(server='db', tool='drop', arguments={'q': 2})\n"
            "await tools.mcp__call(server='other', tool='lookup', arguments={'q': 3})\n"
        )
        await manager.close_all()
    assert len(rig.questions) == 3
    db_calls = [c for client in box if client.server_name == "db" for c in client.calls]
    other_calls = [
        c for client in box if client.server_name == "other" for c in client.calls
    ]
    assert [name for name, _ in db_calls] == ["lookup"]
    assert other_calls == []


@pytest.mark.parametrize("action", ["reconcile", "disconnect", "close_all"])
async def test_mid_connect_interruption_raises_mcp_client_error_for_uncancelled_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    from sake.capability.integrations.mcp_client import McpClientError

    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingClient(_FakeClient):
        def __init__(self, cfg: Any, **kw: Any) -> None:
            super().__init__([_spec(cfg.name, "lookup")])

        async def start(self) -> None:
            started.set()
            await release.wait()
            await super().start()

    monkeypatch.setattr(mcp_manager, "McpStdioClient", BlockingClient)
    manager = mcp_manager.McpManager(expose_mode="fs", fs_root=tmp_path / "mcp")
    cfg_v1 = McpServerConfig(name="db", command="first", loading="on_demand")
    manager.prepare_on_demand([cfg_v1])

    caller = asyncio.create_task(manager._call("db", "lookup", {}))
    await asyncio.wait_for(started.wait(), timeout=2.0)

    if action == "reconcile":
        cfg_v2 = McpServerConfig(name="db", command="second", loading="on_demand")
        await manager.reconcile([cfg_v2])
    elif action == "disconnect":
        await manager.disconnect("db")
    else:
        await manager.close_all()

    release.set()
    with pytest.raises(McpClientError, match="connection interrupted"):
        await caller

    if action in ("reconcile", "close_all"):
        assert manager.failures == {}
    await manager.close_all()
