"""Swarm ``fork``, ``tasks`` sharding, and ``n`` clone spawning."""

from __future__ import annotations

import asyncio
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from sake.agent.loop import LoopConfig
from sake.agent.loop.types import RetryConfig
from sake.agent.tools import ToolExecutionError
from sake.app.build import build_app_runtime
from sake.host import AgentHost, HostConfig
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore
from sake.swarm.service import SwarmService
from sake.swarm.tools import SwarmToolContext, make_swarm_tools

COORDINATOR = "c-coordinator"
TIMEOUT = 10.0


def _within(coro: Any, timeout: float = TIMEOUT) -> Any:
    return asyncio.wait_for(coro, timeout)


class _NullProvider:
    """A wake that reaches the model is not what these tests assert on."""

    def __init__(self) -> None:
        self.config = ProviderConfig()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("swarm spawn tests must not call a model")

    async def stream_chat_completion(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("swarm spawn tests must not stream")
        yield  # pragma: no cover


def _factory(workspace: Path, **kwargs: Any) -> Any:
    session = build_app_runtime(workspace, trusted=True, **kwargs)
    session.loop_config = LoopConfig(
        max_steps=2, stream=False, provider_retry=RetryConfig(max_attempts=1)
    )
    return session


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


def _init_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.email", "qa@example.test")
    _git(root, "config", "user.name", "QA")
    _git(root, "config", "commit.gpgsign", "false")
    (root / "README.md").write_text("base\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "chore: base")
    return root


@dataclass
class _Env:
    repo: Path
    host: AgentHost
    service: SwarmService

    def tool(self) -> Any:
        definitions = make_swarm_tools(
            SwarmToolContext(
                service=self.service,
                member_name="coordinator",
                role="coordinator",
                models_report=lambda: "",
            )
        )
        return next(d for d in definitions if d.name == "swarm")

    async def run(self, **kwargs: Any) -> str:
        tool = self.tool()
        output = await _within(tool.handler(tool.input_model(**kwargs)))
        return output.content

    def board_texts(self) -> list[str]:
        return [message.text for message in self.service.board.read(limit=100)]

    def session(self, session_id: str) -> Any:
        return self.host.open_session(session_id)

    def tape(self, session_id: str) -> list[Any]:
        return self.session(session_id).session.tape.entries

    async def close(self) -> None:
        try:
            await _within(self.service.stop())
        finally:
            await _within(self.host.stop())


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))


async def _env(tmp_path: Path, *, git: bool = False, max_workers: int = 8) -> _Env:
    repo = _init_repo(tmp_path / "repo") if git else tmp_path / "repo"
    if not git:
        repo.mkdir(parents=True, exist_ok=True)
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=repo,
        store=store,
        session_factory=_factory,
        provider=_NullProvider(),
        config=HostConfig(max_active_runs=1),
    )
    await _within(host.start())
    service = SwarmService(
        host,
        swarm_id="swarm-1",
        coordinator_sid=COORDINATOR,
        max_workers_per_swarm=max_workers,
        swarm_dir=tmp_path / "swarms" / "swarm-1",
    )
    await _within(service.start())
    host.open_session(COORDINATOR)
    return _Env(repo, host, service)


def _seed(repo: Path, workspace: _Env) -> list[Any]:
    coordinator = workspace.session(COORDINATOR).session.tape
    coordinator.append_user("parent brief")
    coordinator.append_event("test.snapshot", {"note": "parent answer"})
    return list(coordinator.entries)


async def test_fork_inherits_coordinator_history(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        seeded = _seed(env.repo, env)
        assert len(seeded) == 2

        await env.run(
            action="add", name="w-1", brief="do the slice", fork="coordinator"
        )

        member = env.service.roster.require("w-1")
        forked = env.tape(member.session_id)
        assert [(entry.kind, entry.payload) for entry in forked[:2]] == [
            (entry.kind, entry.payload) for entry in seeded
        ]
        assert member.session_id != COORDINATOR
        assert (
            env.session(member.session_id).record.meta.owner_session_id == COORDINATOR
        )
        assert env.board_texts() == ["@w-1 do the slice"]
    finally:
        await env.close()


async def test_fork_leaves_the_source_tape_untouched(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        seeded = _seed(env.repo, env)
        source = env.session(COORDINATOR).session.tape

        await env.run(action="add", name="w-1", brief="slice", fork="coordinator")
        member = env.service.roster.require("w-1")
        env.session(member.session_id).session.tape.append_user("worker-only turn")

        assert len(source.entries) == len(seeded)
        assert len(env.tape(member.session_id)) > len(seeded)
        assert source.path != env.session(member.session_id).session.tape.path
    finally:
        await env.close()


async def test_fork_can_start_from_a_worker(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        await env.run(action="add", name="w-1", brief="first")
        worker = env.service.roster.require("w-1")
        env.session(worker.session_id).session.tape.append_user("worker note")

        await env.run(action="add", name="w-2", brief="second", fork="w-1")

        forked = env.tape(env.service.roster.require("w-2").session_id)
        # The worker's own wake-up may already have written entries around the note.
        assert "worker note" in [entry.payload.get("content") for entry in forked]
        assert env.session(
            env.service.roster.require("w-2").session_id
        ).record.meta.owner_session_id == (worker.session_id)
    finally:
        await env.close()


async def test_unknown_fork_source_is_rejected(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        with pytest.raises(ToolExecutionError, match="unknown member"):
            await env.run(action="add", name="w-1", brief="x", fork="nobody")
        assert env.service.roster.get("w-1") is None
    finally:
        await env.close()


async def test_n_spawns_identical_workers(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        content = await env.run(action="add", name="w", brief="same brief", n=3)

        members = [env.service.roster.require(f"w-{index}") for index in (1, 2, 3)]
        assert [member.name for member in members] == ["w-1", "w-2", "w-3"]
        assert "3 workers added" in content
        assert len({member.session_id for member in members}) == 3
        assert env.service.roster.get("w") is None
        assert env.board_texts() == [
            "@w-1 same brief",
            "@w-2 same brief",
            "@w-3 same brief",
        ]
    finally:
        await env.close()


async def test_tasks_shard_workers_with_their_own_slice(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        await env.run(
            action="add",
            name="w",
            brief="port the module",
            tasks=["split A", "split B"],
        )

        assert [env.service.roster.require(name).name for name in ("w-1", "w-2")] == [
            "w-1",
            "w-2",
        ]
        assert env.board_texts() == [
            "@w-1 port the module\n\nShard 1/2: split A",
            "@w-2 port the module\n\nShard 2/2: split B",
        ]
    finally:
        await env.close()


async def test_each_shard_is_finalized_before_its_brief_is_posted(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path)
    seen: list[tuple[str, list[str]]] = []
    env.service.member_ready = lambda name, _sid: seen.append((name, env.board_texts()))
    try:
        await env.run(action="add", name="w", brief="same", n=2)
        assert seen == [("w-1", []), ("w-2", ["@w-1 same"])]
    finally:
        await env.close()


async def test_tasks_validate_every_name_before_spawning(tmp_path: Path) -> None:
    env = await _env(tmp_path)
    try:
        await env.run(action="add", name="w-1", brief="already here")

        with pytest.raises(ToolExecutionError, match="duplicate member name"):
            await env.run(action="add", name="w", brief="x", tasks=["a", "b"])

        with pytest.raises(ToolExecutionError, match="invalid member name"):
            await env.run(action="add", name="n" * 24, brief="x", tasks=["a", "b"])

        assert env.service.roster.member_names() == ["coordinator", "w-1"]
    finally:
        await env.close()


async def test_batch_respects_the_worker_cap(tmp_path: Path) -> None:
    env = await _env(tmp_path, max_workers=2)
    try:
        with pytest.raises(ToolExecutionError, match="exceed the cap"):
            await env.run(action="add", name="w", brief="x", tasks=["a", "b", "c"])

        assert env.service.roster.member_names() == ["coordinator"]
    finally:
        await env.close()


def test_tasks_and_n_are_mutually_exclusive() -> None:
    tool = make_swarm_tools(
        SwarmToolContext(
            service=Any,
            member_name="coordinator",
            role="coordinator",
            models_report=lambda: "",
        )
    )[0]
    with pytest.raises(ValidationError, match="tasks or n"):
        tool.input_model(action="add", name="w", brief="x", n=2, tasks=["a", "b"])


def test_fork_is_only_valid_for_add() -> None:
    tool = make_swarm_tools(
        SwarmToolContext(
            service=Any,
            member_name="coordinator",
            role="coordinator",
            models_report=lambda: "",
        )
    )[0]
    with pytest.raises(ValidationError, match="fork is only valid"):
        tool.input_model(action="status", fork="coordinator")


async def test_share_workspace_isolates_and_cleans_up_each_shard(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path, git=True)
    try:
        await env.run(
            action="add",
            name="w",
            brief="port",
            tasks=["left", "right"],
            workspace="share",
        )

        members = [env.service.roster.require(f"w-{index}") for index in (1, 2)]
        paths = {Path(member.worktree_path or "") for member in members}
        assert all(path.is_dir() for path in paths)
        assert len(paths) == 2

        for member in members:
            await env.run(action="kill", name=member.name)
            removal = env.service.removal_for(member.name)
            assert removal is not None and removal.removed_worktree
            assert not Path(member.worktree_path or "").exists()
    finally:
        await env.close()


async def _git_stdout(repo: Path, *args: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=repo,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    assert proc.returncode == 0, err.decode()
    return out.decode()


async def test_share_workspace_rejects_unknown_fork_without_leaking_worktree(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path, git=True)
    try:
        with pytest.raises(ToolExecutionError, match="unknown member"):
            await env.run(
                action="add",
                name="w-bad",
                brief="orphan check",
                fork="nobody",
                workspace="share",
            )

        with pytest.raises(ToolExecutionError, match="unknown member"):
            await env.run(
                action="add",
                name="s",
                brief="sharded orphan check",
                tasks=["left", "right"],
                fork="nobody",
                workspace="share",
            )

        assert env.service.roster.member_names() == ["coordinator"]
        assert env.board_texts() == []
        worktrees = await _git_stdout(env.repo, "worktree", "list", "--porcelain")
        assert worktrees.count("worktree ") == 1
        branches = (
            await _git_stdout(env.repo, "branch", "--format=%(refname:short)")
        ).split()
        assert branches == ["main"]
        assert not (tmp_path / "swarms" / "swarm-1" / "worktrees").exists()
    finally:
        await env.close()


async def test_share_workspace_rejects_missing_fork_tape_without_leaking_worktree(
    tmp_path: Path,
) -> None:
    env = await _env(tmp_path, git=True)
    try:
        (tmp_path / "sessions" / f"{COORDINATOR}.jsonl").unlink()

        with pytest.raises(ToolExecutionError, match="missing tape"):
            await env.run(
                action="add",
                name="w-missing-tape",
                brief="orphan check",
                fork="coordinator",
                workspace="share",
            )

        assert env.service.roster.get("w-missing-tape") is None
        worktrees = await _git_stdout(env.repo, "worktree", "list", "--porcelain")
        assert worktrees.count("worktree ") == 1
        branches = (
            await _git_stdout(env.repo, "branch", "--format=%(refname:short)")
        ).split()
        assert branches == ["main"]
        assert not (tmp_path / "swarms" / "swarm-1" / "worktrees").exists()
    finally:
        await env.close()
