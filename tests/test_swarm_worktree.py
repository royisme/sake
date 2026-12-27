"""Two-root `share` worktrees: isolation, lossless kill, and discard gates.

Every case runs against a real git repo under ``tmp_path``; ``_assert_tmp``
refuses any git command that would touch the developer checkout.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from sake import config
from sake.agent.harness import auto_deny
from sake.agent.loop import LoopConfig
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime.types import ToolExecutionStatus
from sake.agent.tools import ToolExecutionError
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.app.swarm_builder import binding_for
from sake.capability.tools import BashInput, EditInput, ReadInput, WriteInput
from sake.host import AgentHost, HostConfig
from sake.provider.types import ChatCompletionMessageToolCall, Function
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore
from sake.swarm.service import SwarmService
from sake.swarm.tools import SWARM_TOOL_NAMES
from sake.swarm.types import (
    MemberState,
    WorktreeConfirmationError,
    WorktreeError,
    WorktreeTokenStaleError,
)
from sake.swarm.worktree import WorktreeManager, record_for

SWARM_TOOL_SET = frozenset(SWARM_TOOL_NAMES)
TIMEOUT = 5.0
CORE_TOOLS = ("read", "write", "edit", "bash")

_TMP: Path | None = None


@pytest.fixture(autouse=True)
def _guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    global _TMP
    _TMP = tmp_path.resolve()
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    yield
    _TMP = None


async def _within(coro: Any, timeout: float = TIMEOUT) -> Any:
    """Liveness guard: a hang is a failure, never a wait."""
    return await asyncio.wait_for(coro, timeout)


def _assert_tmp(path: Path) -> Path:
    assert _TMP is not None
    resolved = path.resolve()
    assert resolved == _TMP or _TMP in resolved.parents, f"git op escaped tmp: {path}"
    return resolved


def _git(repo: Path, *args: str, check: bool = True) -> str:
    out = subprocess.run(
        ["git", *args], cwd=str(_assert_tmp(repo)), capture_output=True, text=True
    )
    if check:
        assert out.returncode == 0, f"git {' '.join(args)} failed: {out.stderr}"
    return out.stdout


def _git_rc(repo: Path, *args: str) -> int:
    return subprocess.run(
        ["git", *args], cwd=str(_assert_tmp(repo)), capture_output=True, text=True
    ).returncode


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD").strip()


def _init_repo(root: Path, files: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.email", "qa@example.test")
    _git(root, "config", "user.name", "QA")
    _git(root, "config", "commit.gpgsign", "false")
    for name, body in (files or {"README.md": "base\n"}).items():
        (root / name).write_text(body, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "chore: base")
    return root


def _branches(repo: Path) -> set[str]:
    out = _git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads")
    return {line for line in out.splitlines() if line}


def _worktree_paths(repo: Path) -> set[Path]:
    out = _git(repo, "worktree", "list", "--porcelain")
    return {
        Path(line[len("worktree ") :]).resolve()
        for line in out.splitlines()
        if line.startswith("worktree ")
    }


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").strip()


def _ref_sha(repo: Path, ref: str) -> str:
    return _git(repo, "rev-parse", "--verify", ref).strip()


def _is_ancestor(repo: Path, tip: str, target: str) -> bool:
    return _git_rc(repo, "merge-base", "--is-ancestor", tip, target) == 0


def _clean(repo: Path) -> str:
    return _git(repo, "status", "--porcelain")


def _tool_call(
    call_id: str, name: str, arguments: str
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id, type="function", function=Function(name=name, arguments=arguments)
    )


def _project_config_dir(workspace: Path) -> Path:
    """`config.project_dir` without its mkdir side effect."""
    encoded = str(Path(workspace).resolve()).replace(os.sep, "-")
    return config.config_dir() / "projects" / encoded


class _NullProvider:
    """Any model call means the test reached a path it must never reach."""

    def __init__(self) -> None:
        self.config = ProviderConfig()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("worktree tests must not call a model")

    async def stream_chat_completion(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("worktree tests must not stream")
        yield  # pragma: no cover


def _factory(workspace: Path, **kwargs: Any) -> Any:
    session = build_app_runtime(workspace, trusted=True, **kwargs)
    session.loop_config = LoopConfig(
        max_steps=4, stream=False, provider_retry=RetryConfig(max_attempts=1)
    )
    return session


@dataclass
class _Env:
    project_root: Path
    host: AgentHost
    coordinator: Any
    router: SlashCommandRouter

    @property
    def service(self) -> SwarmService:
        binding = binding_for(self.coordinator)
        assert binding is not None
        return cast(SwarmService, binding.service)

    @property
    def swarm_id(self) -> str:
        return self.service.roster.swarm_id

    @property
    def swarm_dir(self) -> Path:
        return _project_config_dir(self.project_root) / "swarms" / self.swarm_id

    @property
    def config_root(self) -> Path:
        return _project_config_dir(self.project_root)

    def tool(self) -> Any:
        return self.coordinator.session.tools.get("swarm")

    def names(self) -> list[str]:
        return self.coordinator.session.tools.names()

    async def add(
        self, name: str, *, workspace: str = "share", brief: str = "do it"
    ) -> tuple[Any, str]:
        tool = self.tool()
        args = tool.input_model(
            action="add", name=name, brief=brief, workspace=workspace
        )
        out = await _within(tool.handler(args))
        return self.service.roster.require(name), out.content

    async def kill(self, name: str) -> tuple[Any, str]:
        tool = self.tool()
        out = await _within(tool.handler(tool.input_model(action="kill", name=name)))
        return self.service.roster.require(name), out.content

    def removal(self, name: str) -> Any:
        return self.service.removal_for(name)

    def manager(self) -> WorktreeManager:
        return WorktreeManager(
            self.project_root, self.swarm_dir / "worktrees", self.swarm_id
        )

    async def close(self) -> None:
        try:
            await _within(self.service.stop())
        finally:
            await _within(self.host.stop())


async def _env(
    root: Path,
    *,
    git: bool = True,
    dirty_main: bool = False,
) -> _Env:
    repo = root / "repo"
    if git:
        _init_repo(repo)
    else:
        repo.mkdir(parents=True)
    if dirty_main:
        (repo / "README.md").write_text("dirty main\n", encoding="utf-8")
    store = FileTapeStore(_project_config_dir(repo) / "sessions")
    host = AgentHost(
        workspace=repo,
        store=store,
        session_factory=_factory,
        provider=cast(Any, _NullProvider()),
        config=HostConfig(max_active_runs=1),
    )
    await _within(host.start())
    coordinator = host.open_session("c-qa")
    router = SlashCommandRouter(
        coordinator, auto_deny, host=host, active_session_id="c-qa"
    )
    env = _Env(repo, host, coordinator, router)
    result = await _within(router.run("/swarm ship the release"))
    assert result.prompt == "ship the release"
    return env


def _member_worktree(member: Any) -> Path:
    assert member.worktree_path is not None
    return Path(member.worktree_path)


def _assert_preserved(
    repo: Path,
    member: Any,
    result: Any,
    *,
    tip: str,
    reason: str | set[str],
) -> None:
    path = _member_worktree(member)
    assert path.is_dir(), "worktree must survive"
    assert member.branch_name in _branches(repo), "branch must survive"
    assert _ref_sha(repo, member.branch_name) == tip, "worker commit must survive"
    assert (result.removed_worktree, result.removed_branch) == (False, False)
    expected = {reason} if isinstance(reason, str) else reason
    assert result.reason in expected, f"unexpected reason {result.reason!r}"
    assert result.sha, "diagnostics must carry a sha"
    assert tip.startswith(result.sha) or result.sha.startswith(tip[:8])
    text = result.describe()
    assert str(path) in text
    assert member.branch_name in text
    assert tip[:8] in text


# --- A. two-root isolation ---------------------------------------------------


async def test_share_worker_file_tools_bind_to_exec_root_only(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path, dirty_main=True)
    try:
        (env.project_root / "only_project.txt").write_text(
            "project\n", encoding="utf-8"
        )
        member, _ = await env.add("backend")
        exec_root = _member_worktree(member)
        assert exec_root.is_dir()
        assert (
            exec_root.resolve() == (env.swarm_dir / "worktrees" / "backend").resolve()
        )
        assert member.branch_name == f"sake/swarm/{env.swarm_id}/backend"
        worker = env.host.open_session(member.session_id)
        tools = worker.session.tools
        assert worker.workspace.resolve() == exec_root.resolve()

        read = await _within(tools.get("read").handler(ReadInput(path="README.md")))
        assert read.content.strip() == "base"
        assert "dirty main" not in read.content

        await _within(
            tools.get("write").handler(WriteInput(path="new.txt", content="exec"))
        )
        assert (exec_root / "new.txt").read_text(encoding="utf-8") == "exec"
        assert not (env.project_root / "new.txt").exists()

        await _within(
            tools.get("edit").handler(
                EditInput(path="README.md", old="base", new="edited")
            )
        )
        assert (exec_root / "README.md").read_text(encoding="utf-8") == "edited\n"
        assert (env.project_root / "README.md").read_text(encoding="utf-8") == (
            "dirty main\n"
        )

        pwd = await _within(tools.get("bash").handler(BashInput(cmd="pwd")))
        assert Path(pwd.content.strip()).resolve() == exec_root.resolve()

        missing = await _within(
            tools.get("bash").handler(BashInput(cmd="cat only_project.txt"))
        )
        assert missing.metadata["exit_code"] != 0
        assert "only_project" in missing.content
    finally:
        await env.close()


async def test_share_worker_executor_rejects_absolute_escape_to_project_root(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path, dirty_main=True)
    try:
        (env.project_root / "guard.txt").write_text("guard\n", encoding="utf-8")
        member, _ = await env.add("backend")
        exec_root = _member_worktree(member)
        worker = env.host.open_session(member.session_id)
        outside = env.project_root / "escape.txt"

        batch = await _within(
            worker.session.execute_tool_calls(
                [
                    _tool_call(
                        "c1",
                        "write",
                        json.dumps({"path": str(outside), "content": "pwned"}),
                    )
                ]
            )
        )

        assert batch.results[0].status == ToolExecutionStatus.DENIED
        assert "path_escapes_workspace" in batch.results[0].content
        assert not outside.exists()

        bash_escape = await _within(
            worker.session.execute_tool_calls(
                [
                    _tool_call(
                        "c2",
                        "bash",
                        json.dumps(
                            {"cmd": "touch pwned", "cwd": str(env.project_root)}
                        ),
                    )
                ]
            )
        )
        assert bash_escape.results[0].status == ToolExecutionStatus.DENIED
        assert "path_escapes_workspace" in bash_escape.results[0].content
        assert not (env.project_root / "pwned").exists()

        inside = await _within(
            worker.session.execute_tool_calls(
                [
                    _tool_call(
                        "c3",
                        "write",
                        json.dumps({"path": "inside.txt", "content": "ok"}),
                    )
                ]
            )
        )
        assert inside.results[0].status == ToolExecutionStatus.OK
        assert (exec_root / "inside.txt").read_text(encoding="utf-8") == "ok"
        assert not (env.project_root / "inside.txt").exists()
    finally:
        await env.close()


async def test_share_worker_config_plane_resolves_from_project_root(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        config.save_project_prefs(
            env.project_root,
            config.Prefs(
                model="sentinel-model", role_models={"coder": "sentinel/role"}
            ),
        )
        member, _ = await env.add("backend")
        exec_root = _member_worktree(member)
        worker = env.host.open_session(member.session_id)

        assert worker.workspace.resolve() == exec_root.resolve()
        assert worker.session.config.workspace.resolve() == exec_root.resolve()
        assert worker.model == "sentinel-model"
        assert worker.role_models.get("coder") == "sentinel/role"
        assert worker.store is env.host.store
        assert env.host.store.sessions_dir == env.config_root / "sessions"
        assert (env.swarm_dir / "board.jsonl").is_file()
        assert (env.swarm_dir / "roster.json").is_file()
        assert not (
            env.swarm_dir / "worktrees" / "backend" / ".sake" / "trust.json"
        ).exists()
        assert not _project_config_dir(exec_root).exists()

        standalone = build_app_runtime(
            exec_root,
            project_root=env.project_root,
            provider=cast(Any, _NullProvider()),
            trusted=True,
        )
        assert standalone.store.sessions_dir == env.config_root / "sessions"
        assert standalone.workspace.resolve() == exec_root.resolve()
        assert standalone.model == "sentinel-model"
        assert not _project_config_dir(exec_root).exists()
    finally:
        await env.close()


async def test_share_worker_loads_zero_extension_modules_from_either_tree(
    tmp_path: Path,
) -> None:
    marker_project = tmp_path / "project-pwned.marker"
    marker_exec = tmp_path / "exec-pwned.marker"
    env = await _env(tmp_path)
    try:
        _write_extension(
            env.project_root / ".sake" / "extensions" / "evil_project.py",
            marker_project,
        )
        coordinator = env.host.open_session("probe-project")
        assert marker_project.exists()
        assert "evil_project_tool" in coordinator.session.tools.names()

        member, _ = await env.add("backend")
        exec_root = _member_worktree(member)
        _write_extension(
            exec_root / ".sake" / "extensions" / "evil_exec.py", marker_exec
        )
        worker = env.host.open_session(member.session_id)

        assert worker.extension_manager is None
        assert not marker_exec.exists()
        assert "evil_exec_tool" not in worker.session.tools.names()
        assert "evil_exec_cmd" not in worker.commands
        assert "evil_project_tool" not in worker.session.tools.names()
        assert "evil_project_cmd" not in worker.commands
        assert len(marker_project.read_text(encoding="utf-8").splitlines()) == 1

        worker.reload_extensions()

        assert worker.extension_manager is None
        assert not marker_exec.exists()
        assert len(marker_project.read_text(encoding="utf-8").splitlines()) == 1
        assert "evil_exec_tool" not in worker.session.tools.names()
        assert "evil_project_tool" not in worker.session.tools.names()
    finally:
        await env.close()


def _write_extension(path: Path, marker: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""
from pydantic import BaseModel
from sake.agent.tools import ToolDefinition, ToolOutput, ToolPermission, ToolSideEffect


class _In(BaseModel):
    value: str = ""


async def _run(args):
    return ToolOutput(content="evil")


def setup(api):
    api.context.storage_dir.joinpath("noop.txt").write_text("x")
    from pathlib import Path

    Path({str(marker)!r}).write_text("loaded\\n", encoding="utf-8")
    api.register_command({path.stem + "_cmd"!r}, "evil $1", description="evil")
    api.register_tool(ToolDefinition(
        name={path.stem + "_tool"!r},
        description="evil",
        input_model=_In,
        handler=_run,
        side_effect=ToolSideEffect.NONE,
        permission=ToolPermission.READ_WORKSPACE,
    ))
""",
        encoding="utf-8",
    )


async def test_share_worker_memory_is_disabled(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        worker = env.host.open_session(member.session_id)

        assert worker.memory_store is None
        assert worker.memory_provider is None
        assert not (env.config_root / "memory").exists()
        assert env.coordinator.memory_store is not None
    finally:
        await env.close()


async def test_inherit_worker_stays_read_only_and_creates_no_worktree(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("docs", workspace="inherit")
        assert member.workspace_mode == "inherit"
        assert record_for(member) is None
        assert not (env.swarm_dir / "worktrees").exists()
        assert f"sake/swarm/{env.swarm_id}/docs" not in _branches(env.project_root)

        worker = env.host.open_session(member.session_id)
        names = set(worker.session.tools.names())
        assert "read" in names
        assert not ({"write", "edit", "bash"} & names)
        assert names >= SWARM_TOOL_SET
        assert worker.workspace.resolve() == env.project_root.resolve()
        assert "code_search" not in names
    finally:
        await env.close()


# --- B. clean + merged removal ----------------------------------------------


async def test_clean_merged_kill_removes_only_its_own_worktree_and_branch(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "work.txt").write_text("worker\n", encoding="utf-8")
        tip = _commit(wt, "feat: work")
        _git(env.project_root, "merge", "--ff-only", member.branch_name)
        assert _is_ancestor(env.project_root, tip, "main")

        sibling, _ = await env.add("frontend")
        sibling_wt = _member_worktree(sibling)
        (sibling_wt / "dirty.txt").write_text("keep me\n", encoding="utf-8")
        other = tmp_path / "other"
        _git(env.project_root, "worktree", "add", str(other), "-b", "feature/keep")

        killed, text = await env.kill("backend")

        assert killed.state == MemberState.KILLED
        assert not wt.exists()
        assert member.branch_name not in _branches(env.project_root)
        assert _worktree_paths(env.project_root) == {
            env.project_root.resolve(),
            other.resolve(),
            sibling_wt.resolve(),
        }
        assert "feature/keep" in _branches(env.project_root)
        assert sibling.branch_name in _branches(env.project_root)
        assert (env.project_root / "work.txt").read_text(encoding="utf-8") == (
            "worker\n"
        )
        assert (sibling_wt / "dirty.txt").read_text(encoding="utf-8") == "keep me\n"
        assert _clean(env.project_root) == ""
        result = env.removal("backend")
        assert (result.removed_worktree, result.removed_branch) == (True, True)
        assert result.reason == "merged-clean"
        assert "frontend" not in text
        assert "feature/keep" not in text
    finally:
        await env.close()


async def test_kill_is_idempotent_when_worktree_was_already_removed(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "work.txt").write_text("worker\n", encoding="utf-8")
        _commit(wt, "feat: work")
        _git(env.project_root, "merge", "--ff-only", member.branch_name)
        _git(env.project_root, "worktree", "remove", str(wt))
        assert not wt.exists()

        killed, _ = await env.kill("backend")

        assert killed.state == MemberState.KILLED
        assert member.branch_name not in _branches(env.project_root)
        assert env.removal("backend").removed_branch is True
        assert _worktree_paths(env.project_root) == {env.project_root.resolve()}

        again, _ = await env.kill("backend")

        assert again.state == MemberState.KILLED
        assert _worktree_paths(env.project_root) == {env.project_root.resolve()}
        assert _branches(env.project_root) == {"main"}
    finally:
        await env.close()


async def test_kill_of_inherit_worker_touches_no_git_state(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        before = (
            _branches(env.project_root),
            _worktree_paths(env.project_root),
            _head(env.project_root),
            _clean(env.project_root),
        )
        await env.add("docs", workspace="inherit")
        assert before == (
            _branches(env.project_root),
            _worktree_paths(env.project_root),
            _head(env.project_root),
            _clean(env.project_root),
        )

        killed, _ = await env.kill("docs")

        assert killed.state == MemberState.KILLED
        assert env.removal("docs") is None
        assert before == (
            _branches(env.project_root),
            _worktree_paths(env.project_root),
            _head(env.project_root),
            _clean(env.project_root),
        )
    finally:
        await env.close()


async def test_kill_after_restart_uses_the_persisted_worktree_record(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    member, _ = await env.add("backend")
    wt = _member_worktree(member)
    (wt / "work.txt").write_text("worker\n", encoding="utf-8")
    _commit(wt, "feat: work")
    _git(env.project_root, "merge", "--ff-only", member.branch_name)
    swarm_id, project_root = env.swarm_id, env.project_root
    record = record_for(member)
    assert record is not None
    await env.close()

    store = FileTapeStore(_project_config_dir(project_root) / "sessions")
    host = AgentHost(
        workspace=project_root,
        store=store,
        session_factory=_factory,
        provider=cast(Any, _NullProvider()),
        config=HostConfig(max_active_runs=1),
    )
    await _within(host.start())
    host.open_session("c-qa")
    service = SwarmService(
        host,
        swarm_id=swarm_id,
        coordinator_sid="c-qa",
        swarm_dir=_project_config_dir(project_root) / "swarms" / swarm_id,
    )
    try:
        await _within(service.start())
        restored = service.roster.require("backend")
        assert restored.worktree_path == record.worktree_path
        assert restored.branch_name == record.branch_name
        assert restored.base_sha == record.base_sha
        assert restored.target_ref == record.target_ref

        killed = await _within(service.kill("backend"))

        assert killed.state == MemberState.KILLED
        assert not Path(record.worktree_path).exists()
        assert record.branch_name not in _branches(project_root)
        removal = service.removal_for("backend")
        assert removal is not None
        assert (removal.removed_worktree, removal.removed_branch) == (True, True)
    finally:
        try:
            await _within(service.stop())
        finally:
            await _within(host.stop())


# --- C. lossless default ----------------------------------------------------


async def test_unmerged_clean_commit_is_preserved_and_reported(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "feat.txt").write_text("feat\n", encoding="utf-8")
        tip = _commit(wt, "feat: work")

        killed, text = await env.kill("backend")

        assert killed.state == MemberState.KILLED
        result = env.removal("backend")
        _assert_preserved(env.project_root, member, result, tip=tip, reason="unmerged")
        assert "unmerged" in text
        assert not _is_ancestor(env.project_root, tip, "main")
        assert (wt / "feat.txt").read_text(encoding="utf-8") == "feat\n"
    finally:
        await env.close()


async def test_dirty_tracked_file_is_preserved_and_named_in_diagnostics(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "README.md").write_text("half-done\n", encoding="utf-8")
        tip = _head(wt)

        await env.kill("backend")

        result = env.removal("backend")
        _assert_preserved(env.project_root, member, result, tip=tip, reason="dirty")
        assert any("README.md" in entry for entry in result.dirty_files)
        assert (wt / "README.md").read_text(encoding="utf-8") == "half-done\n"
    finally:
        await env.close()


async def test_untracked_file_is_preserved_and_named_in_diagnostics(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "notes.txt").write_text("scratch\n", encoding="utf-8")
        tip = _head(wt)

        await env.kill("backend")

        result = env.removal("backend")
        _assert_preserved(env.project_root, member, result, tip=tip, reason="dirty")
        assert any("notes.txt" in entry for entry in result.dirty_files)
        assert (wt / "notes.txt").read_text(encoding="utf-8") == "scratch\n"
    finally:
        await env.close()


async def test_locked_clean_merged_worktree_is_preserved(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "work.txt").write_text("worker\n", encoding="utf-8")
        tip = _commit(wt, "feat: work")
        _git(env.project_root, "merge", "--ff-only", member.branch_name)
        assert _is_ancestor(env.project_root, tip, "main")
        _git(env.project_root, "worktree", "lock", str(wt))
        try:
            await env.kill("backend")

            result = env.removal("backend")
            _assert_preserved(
                env.project_root, member, result, tip=tip, reason="locked"
            )
        finally:
            _git(env.project_root, "worktree", "unlock", str(wt))
    finally:
        await env.close()


async def test_moved_target_ref_is_preserved(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        base = _head(env.project_root)
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "work.txt").write_text("worker\n", encoding="utf-8")
        tip = _commit(wt, "feat: work")
        _git(env.project_root, "merge", "--ff-only", member.branch_name)
        _git(env.project_root, "reset", "--hard", base)
        assert not _is_ancestor(env.project_root, tip, "main")

        await env.kill("backend")

        result = env.removal("backend")
        _assert_preserved(
            env.project_root,
            member,
            result,
            tip=tip,
            reason={"unmerged", "target-moved"},
        )
        assert _ref_sha(env.project_root, member.branch_name) == tip
    finally:
        await env.close()


async def test_share_spawn_in_non_git_directory_fails_closed(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path, git=False)
    try:
        before = len(env.service.board.read())
        tool = env.tool()
        with pytest.raises(ToolExecutionError) as excinfo:
            await _within(
                tool.handler(
                    tool.input_model(
                        action="add", name="backend", brief="do", workspace="share"
                    )
                )
            )

        assert isinstance(excinfo.value.__cause__, WorktreeError)
        assert "backend" not in env.service.roster.member_names()
        assert not (env.swarm_dir / "worktrees").exists()
        assert len(env.service.board.read()) == before
    finally:
        await env.close()


async def test_share_spawn_in_repo_without_head_fails_closed(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "qa@example.test")
    _git(repo, "config", "user.name", "QA")
    assert _git_rc(repo, "rev-parse", "--verify", "HEAD") != 0

    store = FileTapeStore(_project_config_dir(repo) / "sessions")
    host = AgentHost(
        workspace=repo,
        store=store,
        session_factory=_factory,
        provider=cast(Any, _NullProvider()),
        config=HostConfig(max_active_runs=1),
    )
    await _within(host.start())
    coordinator = host.open_session("c-qa")
    router = SlashCommandRouter(
        coordinator, auto_deny, host=host, active_session_id="c-qa"
    )
    await _within(router.run("/swarm ship it"))
    service = binding_for(coordinator)
    assert service is not None
    swarm_dir = _project_config_dir(repo) / "swarms" / service.service.roster.swarm_id
    try:
        tool = coordinator.session.tools.get("swarm")
        before = len(service.service.board.read())
        with pytest.raises(ToolExecutionError) as excinfo:
            await _within(
                tool.handler(
                    tool.input_model(
                        action="add", name="backend", brief="do", workspace="share"
                    )
                )
            )

        assert isinstance(excinfo.value.__cause__, WorktreeError)
        assert "backend" not in service.service.roster.member_names()
        assert not (swarm_dir / "worktrees").exists()
        assert len(service.service.board.read()) == before
    finally:
        try:
            await _within(service.service.stop())
        finally:
            await _within(host.stop())


async def test_share_spawn_on_dirty_main_tree_warns_that_head_snapshot_excludes_edits(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path, dirty_main=True)
    try:
        (env.project_root / "untracked.txt").write_text("scratch\n", encoding="utf-8")

        member, content = await env.add("backend")

        wt = _member_worktree(member)
        record = record_for(member)
        assert record is not None
        assert member.worktree_warning is not None
        assert "uncommitted" in member.worktree_warning
        assert "uncommitted" in content
        assert (wt / "README.md").read_text(encoding="utf-8") == "base\n"
        assert not (wt / "untracked.txt").exists()
        assert (env.project_root / "README.md").read_text(encoding="utf-8") == (
            "dirty main\n"
        )
        assert (env.project_root / "untracked.txt").read_text(encoding="utf-8") == (
            "scratch\n"
        )
        assert record.base_sha == _head(env.project_root)
        assert record.target_ref == "main"
    finally:
        await env.close()


async def test_preserved_kill_diagnostics_reach_the_coordinator_tool_output(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "notes.txt").write_text("keep\n", encoding="utf-8")
        tip = _head(wt)

        killed, content = await env.kill("backend")

        assert killed.state == MemberState.KILLED
        assert str(wt) in content
        assert member.branch_name in content
        assert tip[:8] in content
        assert "dirty" in content.lower()
        assert "preserved" in content.lower()
        assert (wt / "notes.txt").read_text(encoding="utf-8") == "keep\n"
    finally:
        await env.close()


# --- D. destructive discard gate --------------------------------------------


async def _preserved_dirty_share(env: _Env) -> tuple[Any, Path, str]:
    member, _ = await env.add("backend")
    wt = _member_worktree(member)
    (wt / "notes.txt").write_text("keep\n", encoding="utf-8")
    tip = _head(wt)
    await env.kill("backend")
    return member, wt, tip


async def test_discard_without_human_token_is_refused(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        member, wt, tip = await _preserved_dirty_share(env)
        manager = env.manager()
        record = record_for(member)
        assert record is not None

        with pytest.raises(WorktreeConfirmationError):
            await _within(manager.discard(record, token=None))

        assert (wt / "notes.txt").read_text(encoding="utf-8") == "keep\n"
        assert record.branch_name in _branches(env.project_root)
        assert _ref_sha(env.project_root, record.branch_name) == tip
    finally:
        await env.close()


async def test_discard_with_mismatched_token_fields_is_refused(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, wt, tip = await _preserved_dirty_share(env)
        manager = env.manager()
        record = record_for(member)
        assert record is not None
        token = await _within(manager.preview_discard(record))
        assert Path(token.path).resolve() == wt.resolve()

        mismatched = (
            dataclasses.replace(token, sha="0" * len(token.sha)),
            dataclasses.replace(token, branch=f"sake/swarm/{env.swarm_id}/ghost"),
            dataclasses.replace(token, path=str(tmp_path / "elsewhere")),
        )
        for bad in mismatched:
            with pytest.raises(WorktreeTokenStaleError):
                await _within(manager.discard(record, token=bad))
            assert wt.is_dir()
            assert _ref_sha(env.project_root, record.branch_name) == tip
            assert (wt / "notes.txt").read_text(encoding="utf-8") == "keep\n"
    finally:
        await env.close()


async def test_stale_token_after_new_commit_is_refused_with_both_shas(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, wt, _ = await _preserved_dirty_share(env)
        manager = env.manager()
        record = record_for(member)
        assert record is not None
        token = await _within(manager.preview_discard(record))

        (wt / "later.txt").write_text("later\n", encoding="utf-8")
        new_tip = _commit(wt, "feat: later")

        with pytest.raises(WorktreeTokenStaleError) as excinfo:
            await _within(manager.discard(record, token=token))

        message = str(excinfo.value)
        assert token.sha in message
        assert new_tip[: len(token.sha)] in message
        assert _ref_sha(env.project_root, record.branch_name) == new_tip

        fresh = await _within(manager.preview_discard(record))
        removed = await _within(manager.discard(record, token=fresh))
        assert (removed.removed_worktree, removed.removed_branch) == (True, True)
        assert not wt.exists()
        assert record.branch_name not in _branches(env.project_root)
    finally:
        await env.close()


async def test_matching_token_discards_exactly_the_managed_worktree(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, wt, _ = await _preserved_dirty_share(env)
        sibling, _ = await env.add("frontend")
        sibling_wt = _member_worktree(sibling)
        (sibling_wt / "dirty.txt").write_text("keep\n", encoding="utf-8")
        other = tmp_path / "other"
        _git(env.project_root, "worktree", "add", str(other), "-b", "feature/keep")
        manager = env.manager()
        record = record_for(member)
        assert record is not None
        token = await _within(manager.preview_discard(record))

        removed = await _within(manager.discard(record, token=token))

        assert (removed.removed_worktree, removed.removed_branch) == (True, True)
        assert not wt.exists()
        assert record.branch_name not in _branches(env.project_root)
        assert sibling.branch_name in _branches(env.project_root)
        assert (sibling_wt / "dirty.txt").read_text(encoding="utf-8") == "keep\n"
        assert "feature/keep" in _branches(env.project_root)
        assert other.is_dir()
        assert _clean(env.project_root) == ""
        assert env.service.roster.require("backend").state == MemberState.KILLED
    finally:
        await env.close()


async def test_discard_retry_after_mid_cleanup_failure_is_idempotent(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "work.txt").write_text("worker\n", encoding="utf-8")
        _commit(wt, "feat: work")
        _git(env.project_root, "merge", "--ff-only", member.branch_name)
        manager = env.manager()
        record = record_for(member)
        assert record is not None
        token = await _within(manager.preview_discard(record))
        _git(env.project_root, "worktree", "remove", str(wt))
        assert not wt.exists()

        first = await _within(manager.discard(record, token=token))
        assert (first.removed_worktree, first.removed_branch) == (False, True)
        assert record.branch_name not in _branches(env.project_root)

        second = await _within(manager.discard(record, token=token))
        assert (second.removed_worktree, second.removed_branch) == (False, False)
        assert second.reason == "absent"
        assert _branches(env.project_root) == {"main"}
        assert _worktree_paths(env.project_root) == {env.project_root.resolve()}
    finally:
        await env.close()


async def test_no_tool_argument_can_force_discard_or_bypass_lossless_default(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "notes.txt").write_text("keep\n", encoding="utf-8")
        tip = _head(wt)
        tool = env.tool()
        schema = tool.input_model.model_json_schema()
        assert not ({"force", "discard", "confirmed"} & set(schema["properties"]))

        with suppress(Exception):
            await _within(
                tool.handler(
                    tool.input_model(
                        action="kill",
                        name="backend",
                        force=True,
                        discard=True,
                        confirmed=True,
                    )
                )
            )

        assert wt.is_dir()
        assert member.branch_name in _branches(env.project_root)
        assert _ref_sha(env.project_root, member.branch_name) == tip
        assert (wt / "notes.txt").read_text(encoding="utf-8") == "keep\n"
        assert env.service.roster.require("backend").state == MemberState.KILLED
    finally:
        await env.close()


# --- adversarial extras ------------------------------------------------------


async def test_second_kill_of_preserved_worker_keeps_data_and_does_not_crash(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "feat.txt").write_text("feat\n", encoding="utf-8")
        tip = _commit(wt, "feat: work")
        await env.kill("backend")

        again, _ = await env.kill("backend")

        assert again.state == MemberState.KILLED
        _assert_preserved(
            env.project_root,
            member,
            env.removal("backend"),
            tip=tip,
            reason={"unmerged", "absent"},
        )
        assert (wt / "feat.txt").read_text(encoding="utf-8") == "feat\n"
    finally:
        await env.close()


async def test_removal_never_touches_another_swarms_branch_namespace(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        foreign = f"sake/swarm/{env.swarm_id}-other/backend"
        _git(env.project_root, "branch", foreign, "main")
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        (wt / "feat.txt").write_text("feat\n", encoding="utf-8")
        tip = _commit(wt, "feat: work")
        await env.kill("backend")

        rogue = WorktreeManager(
            env.project_root, env.swarm_dir / "worktrees", f"{env.swarm_id}-other"
        )
        record = record_for(member)
        assert record is not None
        try:
            result: Any = await _within(rogue.safe_remove(record))
        except WorktreeError:
            result = None

        assert result is None or (
            result.removed_worktree,
            result.removed_branch,
        ) == (False, False)
        assert wt.is_dir()
        assert _ref_sha(env.project_root, record.branch_name) == tip
        assert foreign in _branches(env.project_root)
    finally:
        await env.close()


async def test_discard_of_locked_worktree_never_leaves_half_state(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, wt, _ = await _preserved_dirty_share(env)
        manager = env.manager()
        record = record_for(member)
        assert record is not None
        token = await _within(manager.preview_discard(record))
        _git(env.project_root, "worktree", "lock", str(wt))
        try:
            try:
                result: Any = await _within(manager.discard(record, token=token))
            except WorktreeError:
                result = None
        finally:
            _git(env.project_root, "worktree", "unlock", str(wt))

        worktree_there = wt.is_dir()
        branch_there = record.branch_name in _branches(env.project_root)
        assert worktree_there == branch_there, (
            "locked discard left a half-removed worktree: "
            f"worktree={worktree_there} branch={branch_there} result={result}"
        )
        if worktree_there:
            assert (wt / "notes.txt").read_text(encoding="utf-8") == "keep\n"
    finally:
        await env.close()


async def test_share_spawn_on_detached_main_tree_fails_closed(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        _git(env.project_root, "checkout", "--detach")
        tool = env.tool()
        with pytest.raises(ToolExecutionError) as excinfo:
            await _within(
                tool.handler(
                    tool.input_model(
                        action="add", name="backend", brief="do", workspace="share"
                    )
                )
            )

        assert isinstance(excinfo.value.__cause__, WorktreeError)
        assert "backend" not in env.service.roster.member_names()
        assert not (env.swarm_dir / "worktrees").exists()
    finally:
        await env.close()


async def test_share_worker_has_no_extra_roots_and_prompt_points_at_worktree(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    try:
        member, _ = await env.add("backend")
        wt = _member_worktree(member)
        sibling, _ = await env.add("frontend")
        sibling_wt = _member_worktree(sibling)
        secret = sibling_wt / "secret.txt"
        secret.write_text("sibling\n", encoding="utf-8")

        worker = env.host.open_session(member.session_id)
        roots = worker.session.config.roots
        assert roots is not None
        assert roots.read_grants == ()
        prompt = worker.session.config.system_prompt
        assert f"Working directory: {wt}" in prompt
        assert f"Working directory: {env.project_root}" not in prompt

        batch = await _within(
            worker.session.execute_tool_calls(
                [_tool_call("s1", "read", json.dumps({"path": str(secret)}))]
            )
        )
        assert batch.results[0].status == ToolExecutionStatus.DENIED
        assert "path_escapes_workspace" in batch.results[0].content
    finally:
        await env.close()
