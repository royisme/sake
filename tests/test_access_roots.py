"""Workspace AccessRoots: action isolation, grants, prompt cwd, and /add-dir."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sake.agent.runtime.roots import AccessRoots, GrantKind, PathAction
from sake.agent.runtime.types import ToolExecutionStatus
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.capability.context_mode.tools import make_context_tools
from sake.capability.jobs import LocalJobManager
from sake.capability.prompts import build_system_prompt
from sake.capability.tools import create_core_registry
from sake.capability.tools.jobs import create_job_tools
from sake.provider.types import ChatCompletionMessageToolCall, Function


def _call(call_id: str, name: str, arguments: dict) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(arguments)),
    )


def _session(workspace: Path):
    from sake.agent.runtime import RuntimeSession

    return RuntimeSession.create(workspace, tools=create_core_registry(workspace))


def test_access_roots_primary_allows_all_actions(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    roots = AccessRoots(primary=ws)

    for action in PathAction:
        assert roots.check("note.txt", action=action) == (ws / "note.txt").resolve()


def test_access_roots_grant_file_exact_and_read_only(tmp_path: Path) -> None:
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    file = outside / "report.md"
    file.write_text("data\n", encoding="utf-8")
    sibling = outside / "other.md"
    sibling.write_text("other\n", encoding="utf-8")

    roots = AccessRoots(primary=ws).with_grant(file)
    assert roots.read_grants[0].kind is GrantKind.FILE
    assert roots.check(str(file), action=PathAction.READ) == file.resolve()
    assert roots.check(str(sibling), action=PathAction.READ) is None
    for action in (PathAction.WRITE, PathAction.CWD, PathAction.INDEX):
        assert roots.check(str(file), action=action) is None


def test_access_roots_grant_dir_subtree_and_read_only(tmp_path: Path) -> None:
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    nested = outside / "deep" / "item.txt"
    nested.parent.mkdir(parents=True)
    nested.write_text("nested\n", encoding="utf-8")
    sibling = outside / "sibling.txt"
    sibling.write_text("no\n", encoding="utf-8")

    roots = AccessRoots(primary=ws).with_grant(outside)
    assert roots.read_grants[0].kind is GrantKind.DIR
    assert roots.check(str(nested), action=PathAction.READ) == nested.resolve()
    assert roots.check(str(sibling), action=PathAction.READ) == sibling.resolve()
    assert roots.check(str(nested), action=PathAction.WRITE) is None
    assert roots.check(str(nested), action=PathAction.CWD) is None
    assert roots.check(str(nested), action=PathAction.INDEX) is None


def test_access_roots_relative_paths_resolve_only_against_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, elsewhere = tmp_path / "ws", tmp_path / "elsewhere"
    ws.mkdir()
    elsewhere.mkdir()
    (elsewhere / "note.txt").write_text("outside\n", encoding="utf-8")
    monkeypatch.chdir(elsewhere)

    roots = AccessRoots(primary=ws)
    checked = roots.check("note.txt", action=PathAction.READ)
    assert checked == (ws / "note.txt").resolve()
    assert checked != (elsewhere / "note.txt").resolve()


def test_access_roots_with_grant_dedupes_and_describes(tmp_path: Path) -> None:
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    file = outside / "a.txt"
    file.write_text("a\n", encoding="utf-8")

    roots = AccessRoots(primary=ws).with_grant(file).with_grant(file)
    assert len(roots.read_grants) == 1
    assert roots.describe() == {
        "workspace": [str(ws.resolve())],
        "read_only": [str(file.resolve())],
    }


@pytest.mark.asyncio
async def test_tool_path_actions_declared(tmp_path: Path) -> None:
    tools = {t.name: t for t in create_core_registry(tmp_path).definitions()}
    assert tools["write"].path_action is PathAction.WRITE
    assert tools["edit"].path_action is PathAction.WRITE
    assert tools["read"].path_action is PathAction.READ
    assert tools["bash"].path_action is PathAction.CWD

    manager = LocalJobManager(tmp_path)
    jobs = {t.name: t for t in create_job_tools(manager)}
    assert jobs["job_start"].path_action is PathAction.CWD

    from sake.capability.context_mode.store import ContextStore

    store = ContextStore(tmp_path / "ctx")
    context = {
        t.name: t
        for t in make_context_tools(
            store, workspace=tmp_path, get_session_id=lambda: "s1"
        )
    }
    assert context["ctx_index"].path_action is PathAction.INDEX


@pytest.mark.asyncio
async def test_executor_allows_external_read_and_denies_write_and_special_files(
    tmp_path: Path,
) -> None:
    import os

    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    file = outside / "report.txt"
    file.write_text("external\n", encoding="utf-8")
    session = _session(ws)

    allowed = await session.execute_tool_calls(
        [_call("r1", "read", {"path": str(file)})]
    )
    assert allowed.results[0].status == ToolExecutionStatus.OK
    assert "external" in allowed.results[0].content

    ext_dir_denied = await session.execute_tool_calls(
        [_call("r-dir", "read", {"path": str(outside), "mode": "directory"})]
    )
    assert ext_dir_denied.results[0].status == ToolExecutionStatus.DENIED
    assert (
        json.loads(ext_dir_denied.results[0].content)["error"]
        == "path_escapes_workspace"
    )

    fifo = outside / "pipe"
    os.mkfifo(fifo)
    fifo_res = await session.execute_tool_calls(
        [_call("r-fifo", "read", {"path": str(fifo)})]
    )
    assert fifo_res.results[0].status == ToolExecutionStatus.ERROR
    assert "FIFO" in fifo_res.results[0].content

    dev_zero = Path("/dev/zero")
    if dev_zero.exists():
        zero_res = await session.execute_tool_calls(
            [_call("r-zero", "read", {"path": str(dev_zero)})]
        )
        assert zero_res.results[0].status == ToolExecutionStatus.ERROR
        assert "character device" in zero_res.results[0].content
        zero_link = outside / "zero-link"
        zero_link.symlink_to(dev_zero)
        link_res = await session.execute_tool_calls(
            [_call("r-zero-link", "read", {"path": str(zero_link)})]
        )
        assert link_res.results[0].status == ToolExecutionStatus.ERROR
        assert "character device" in link_res.results[0].content

    bad_tilde = await session.execute_tool_calls(
        [
            _call(
                "w-tilde",
                "write",
                {"path": "~nonexistent_user_for_sake_test_999/a.txt", "content": "x"},
            )
        ]
    )
    assert bad_tilde.results[0].status == ToolExecutionStatus.DENIED
    assert json.loads(bad_tilde.results[0].content)["error"] == "path_escapes_workspace"

    write_denied = await session.execute_tool_calls(
        [_call("w1", "write", {"path": str(file), "content": "overwrite"})]
    )
    assert write_denied.results[0].status == ToolExecutionStatus.DENIED
    write_payload = json.loads(write_denied.results[0].content)
    assert write_payload["error"] == "path_escapes_workspace"
    assert "add-dir" not in write_payload["hint"]
    assert "writable workspace root" in write_payload["hint"]
    assert file.read_text(encoding="utf-8") == "external\n"


@pytest.mark.asyncio
async def test_external_read_grant_not_passed_to_nested_or_index(
    tmp_path: Path,
) -> None:
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    file = outside / "report.txt"
    file.write_text("external\n", encoding="utf-8")
    session = _session(ws)
    session.config.roots = session.config.roots.with_grant(outside)

    nested = await session.executor.dispatch_nested(
        "read", {"path": str(file)}, parent_call_id="p1", seq=1
    )
    assert nested.status == ToolExecutionStatus.DENIED
    assert "path_escapes_workspace" in nested.content

    from sake.capability.context_mode.store import ContextStore

    store = ContextStore(tmp_path / "ctx")
    ctx_tools = make_context_tools(store, workspace=ws, get_session_id=lambda: "s1")
    session.tools.register(next(t for t in ctx_tools if t.name == "ctx_index"))
    indexed = await session.execute_tool_calls(
        [_call("i1", "ctx_index", {"path": str(file)})]
    )
    assert indexed.results[0].status == ToolExecutionStatus.DENIED
    assert "path_escapes_workspace" in indexed.results[0].content


@pytest.mark.asyncio
async def test_validation_errors_are_sanitized_and_compact(tmp_path: Path) -> None:
    session = _session(tmp_path)
    empty = await session.execute_tool_calls([_call("v1", "read", {})])
    payload = json.loads(empty.results[0].content)
    assert empty.results[0].status == ToolExecutionStatus.INVALID_ARGUMENTS
    assert payload["error"] == "validation_error"
    assert "path" in payload["missing"]
    assert payload["expected"]["required"] == ["path"]
    assert "path" in payload["expected"]["properties"]

    secret = "SECRET_VALUE_9f8e7d"
    bad = await session.execute_tool_calls([_call("v2", "read", {"path": [secret]})])
    content = bad.results[0].content
    assert bad.results[0].status == ToolExecutionStatus.INVALID_ARGUMENTS
    assert secret not in content
    data = json.loads(content)
    assert data["error"] == "validation_error"
    assert data["issues"]
    assert all(set(issue) == {"loc", "type", "msg"} for issue in data["issues"])
    assert len(json.dumps(data["expected"]).encode("utf-8")) <= 1024


def test_build_system_prompt_execution_cwd_overrides_display_only(
    tmp_path: Path,
) -> None:
    config_root = tmp_path / "project"
    exec_root = tmp_path / "worktree"
    config_root.mkdir()
    exec_root.mkdir()
    (config_root / "AGENTS.md").write_text("project rules\n", encoding="utf-8")

    out = build_system_prompt(config_root, execution_cwd=exec_root)
    assert "project rules" in out
    assert f"Working directory: {exec_root}" in out
    assert f"Working directory: {config_root}" not in out


@pytest.mark.asyncio
async def test_add_dir_command_adds_lists_clears_without_tape_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    file = outside / "report.txt"
    file.write_text("external\n", encoding="utf-8")

    runtime = build_app_runtime(ws, trusted=True, interactive=True)
    router = SlashCommandRouter(runtime, frontend="inline")
    before = len(runtime.session.tape.entries)

    added = await router.run(f"/add-dir {file}")
    assert added.message
    assert "context" in added.message.lower()
    assert (
        runtime.session.config.roots.check(str(file), action=PathAction.READ)
        == file.resolve()
    )
    assert len(runtime.session.tape.entries) == before

    listed = await router.run("/add-dir")
    assert str(file.resolve()) in listed.message
    cleared = await router.run("/add-dir --clear")
    assert cleared.message
    assert runtime.session.config.roots.read_grants == ()
    assert len(runtime.session.tape.entries) == before

    await router.run(f"/add-dir {file}")
    denied = await runtime.session.execute_tool_calls(
        [_call("w1", "write", {"path": str(file), "content": "x"})]
    )
    assert denied.results[0].status == ToolExecutionStatus.DENIED


@pytest.mark.asyncio
async def test_add_dir_rejected_untrusted_and_non_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    file = outside / "report.txt"
    file.write_text("external\n", encoding="utf-8")

    untrusted = build_app_runtime(ws, trusted=False, interactive=True)
    refused = await SlashCommandRouter(untrusted, frontend="inline").run(
        f"/add-dir {file}"
    )
    assert "untrusted" in refused.message.lower()
    assert untrusted.session.config.roots.read_grants == ()

    trusted = build_app_runtime(ws, trusted=True, interactive=True)
    headless = await SlashCommandRouter(trusted, frontend="headless").run(
        f"/add-dir {file}"
    )
    assert "interactive" in headless.message.lower()
    assert trusted.session.config.roots.read_grants == ()


@pytest.mark.asyncio
async def test_add_dir_clear_after_config_replacement_clears_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    file = outside / "report.txt"
    file.write_text("external\n", encoding="utf-8")
    runtime = build_app_runtime(ws, trusted=True, interactive=True)
    router = SlashCommandRouter(runtime, frontend="inline")

    await router.run(f"/add-dir {file}")
    runtime.session.config = runtime.session.config.model_copy(
        update={"system_prompt": "replaced"}
    )
    cleared = await router.run("/add-dir --clear")
    assert cleared.message
    assert runtime.session.config.roots.read_grants == ()
    assert runtime.session.config.roots.check(str(file), action=PathAction.READ) is None


@pytest.mark.asyncio
async def test_add_dir_reports_existing_canonical_path_and_rejects_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    file = outside / "report.txt"
    file.write_text("external\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(file)
    runtime = build_app_runtime(ws, trusted=True, interactive=True)
    router = SlashCommandRouter(runtime, frontend="inline")

    first = await router.run(f"/add-dir {file}")
    assert str(file.resolve()) in first.message
    duplicate = await router.run(f"/add-dir {link}")
    assert str(file.resolve()) in duplicate.message
    assert "already" in duplicate.message.lower()
    assert len(runtime.session.config.roots.read_grants) == 1

    missing = tmp_path / "missing-dir"
    rejected = await router.run(f"/add-dir {missing}")
    assert "does not exist" in rejected.message.lower()
    assert len(runtime.session.config.roots.read_grants) == 1


@pytest.mark.asyncio
async def test_cli_add_dirs_apply_to_interactive_apps_without_global_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake import config
    from sake.app.inline import InlineApp
    from sake.app.tui import SakeApp

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    ext_file = outside / "report.txt"
    ext_file.write_text("external\n", encoding="utf-8")
    config.record_trust(ws, trusted=True)

    inline = InlineApp(
        workspace=ws,
        add_dirs=(ext_file,),
        renderer=SimpleNamespace(print_welcome=lambda *a, **k: None),
    )
    await inline.start()
    try:
        assert inline.runtime is not None
        assert inline.runtime.session.config.roots.read_grants[0].path == (
            ext_file.resolve()
        )
    finally:
        await inline.shutdown()

    tui = SakeApp(workspace=ws, add_dirs=(ext_file,))
    async with tui.run_test() as pilot:
        await pilot.pause()
        await pilot.pause()
        assert pilot.app.runtime is not None
        assert pilot.app.runtime.session.config.roots.read_grants[0].path == (
            ext_file.resolve()
        )

    headless = build_app_runtime(ws, interactive=False)
    assert headless.session.config.roots.read_grants == ()


@pytest.mark.asyncio
async def test_exec_and_untrusted_external_write_denial_omits_add_dir_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.harness import auto_deny
    from sake.session import FileTapeStore

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    ext = outside / "secret.txt"
    ext.write_text("outside\n", encoding="utf-8")

    exec_runtime = build_app_runtime(
        ws,
        store=FileTapeStore(tmp_path / "sessions_exec"),
        trusted=True,
        interactive=False,
        ask_user=auto_deny,
    )
    exec_denied = await exec_runtime.session.execute_tool_calls(
        [_call("w-exec", "write", {"path": str(ext), "content": "x"})]
    )
    exec_payload = json.loads(exec_denied.results[0].content)
    assert exec_denied.results[0].status == ToolExecutionStatus.DENIED
    assert "--add-dir" not in exec_payload["hint"]
    assert "/add-dir" not in exec_payload["hint"]

    untrusted = build_app_runtime(
        ws,
        store=FileTapeStore(tmp_path / "sessions_untrusted"),
        trusted=False,
        interactive=True,
    )
    untrusted_read_denied = await untrusted.session.execute_tool_calls(
        [_call("r-untrusted", "read", {"path": str(ext)})]
    )
    assert untrusted_read_denied.results[0].status == ToolExecutionStatus.DENIED
    untrusted_denied = await untrusted.session.execute_tool_calls(
        [_call("w-untrusted", "write", {"path": str(ext), "content": "x"})]
    )
    untrusted_hint = json.loads(untrusted_denied.results[0].content)["hint"]
    assert "--add-dir" not in untrusted_hint and "/add-dir" not in untrusted_hint
