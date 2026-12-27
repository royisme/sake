"""Serialized per-member scheduler over the shared swarm board."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from sake.agent.runtime.stream import StreamSink
from sake.host.types import OnTurn
from sake.swarm.arbiter import CoordinatorArbiter
from sake.swarm.board import BoardMessage, SwarmBoard
from sake.swarm.models import ModelResolver
from sake.swarm.notifications import SwarmNotifier
from sake.swarm.persistence import SwarmSnapshot, SwarmStore, load_snapshot
from sake.swarm.roster import SwarmRoster
from sake.swarm.scheduler import WakeRunner
from sake.swarm.types import (
    NAME_PATTERN,
    MemberState,
    ParkIntent,
    SwarmError,
    SwarmLimitError,
    SwarmMember,
    SwarmMemberError,
)
from sake.swarm.worktree import WorktreeManager, bind_member, record_for

if TYPE_CHECKING:
    from sake.host.runtime import AgentHost
    from sake.swarm.worktree import RemovalResult


class SwarmService:
    """Serialized scheduler: board posts wake members through ``AgentHost``.

    With ``swarm_dir`` the service takes an exclusive write lease, persists
    board and roster, and reconciles undelivered backlog on startup recovery.
    """

    def __init__(
        self,
        host: AgentHost,
        *,
        swarm_id: str,
        coordinator_sid: str,
        coordinator_name: str = "coordinator",
        max_workers_per_swarm: int = 8,
        max_auto_wakes_per_turn: int = 8,
        swarm_dir: Path | None = None,
        model_resolver: ModelResolver | None = None,
        member_prepare: Callable[[Path | None], None] | None = None,
    ) -> None:
        self._host = host
        self._swarm_id = swarm_id
        self._coordinator_name = coordinator_name
        self._coordinator_sid = coordinator_sid
        self._max_workers = max_workers_per_swarm
        self._max_auto_wakes = max_auto_wakes_per_turn
        self._pin_owner = f"swarm:{swarm_id}"
        self._model_resolver = model_resolver
        self._swarm_dir = swarm_dir
        self._member_prepare = member_prepare
        self.member_ready: Callable[[str, str], None] | None = None
        self.state_change_sink: Callable[[SwarmMember], Any] | None = None
        self.notifier = SwarmNotifier(swarm_id, coordinator_sid)
        self._removals: dict[str, RemovalResult] = {}
        self._stopping = False
        self._locks: dict[str, asyncio.Lock] = {}
        self._run_gen: dict[str, int] = {}
        self._wake_depth: dict[str, int] = {}
        self._park_intents: dict[str, ParkIntent] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self.roster = SwarmRoster(swarm_id, coordinator_sid)
        self.board = SwarmBoard(self.roster)
        self._runner = WakeRunner(self)
        self._arbiter = CoordinatorArbiter(self)
        self._store = (
            SwarmStore(swarm_dir, tape_exists=self._tape_exists, on_restore=self._repin)
            if swarm_dir is not None
            else None
        )
        self.roster.add(coordinator_name, coordinator_sid, role="coordinator")
        self._host.pin_session(coordinator_sid, self._pin_owner)

    @staticmethod
    def inspect_readonly(swarm_dir: Path) -> SwarmSnapshot:
        """Load board and roster without taking the write lease."""
        return load_snapshot(swarm_dir)

    async def start(self, host: object | None = None) -> None:
        """``HostService`` hook: take the write lease and run recovery."""
        self._ensure_writable()

    async def stop(self) -> None:
        """Cancel outstanding wake tasks, release pins, and drop the lease."""
        self._stopping = True
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for member in self.roster.members():
            self._host.unpin_session(member.session_id, self._pin_owner)
        if self._store is not None:
            self._store.release()
        await self.notifier.close()

    async def join(self) -> None:
        """Wait for every dispatched wake task, including chained re-wakes."""
        while live := [t for t in self._tasks if not t.done()]:
            await asyncio.gather(*live, return_exceptions=True)

    async def add(
        self,
        name: str,
        brief: str,
        *,
        requested_model: str | None = None,
        workspace: Literal["inherit", "share"] = "inherit",
    ) -> SwarmMember:
        """Register a worker and post its brief; the post is the only trigger.

        ``workspace="share"`` creates the managed worktree before any roster
        or board mutation, so a failed creation leaves no half-built member.
        """
        self._ensure_writable()
        self._ensure_capacity(1)
        return await self._spawn(
            name, brief, requested_model=requested_model, workspace=workspace
        )

    async def add_forked(
        self,
        name: str,
        brief: str,
        *,
        source: str,
        requested_model: str | None = None,
        workspace: Literal["inherit", "share"] = "inherit",
    ) -> SwarmMember:
        """Add a worker whose history starts from ``source``'s tape snapshot.

        The snapshot is a persisted copy, so the source session keeps its own
        transcript and the new worker can diverge without touching it.
        """
        self._ensure_writable()
        self._ensure_capacity(1)
        return await self._spawn(
            name,
            brief,
            requested_model=requested_model,
            workspace=workspace,
            fork=source,
        )

    async def add_sharded(
        self,
        name: str,
        briefs: Sequence[str],
        *,
        fork: str | None = None,
        requested_model: str | None = None,
        workspace: Literal["inherit", "share"] = "inherit",
    ) -> list[SwarmMember]:
        """Add ``<name>-1``..``<name>-<n>``, one worker per shard brief.

        Every sharded name and the whole-batch capacity are validated before
        any session or worktree exists, so a rejected batch leaves the swarm
        untouched.
        """
        self._ensure_writable()
        self._ensure_capacity(len(briefs))
        names = [f"{name}-{index}" for index in range(1, len(briefs) + 1)]
        self._ensure_names_free(names)
        if fork is not None:
            self._resolve_fork_source(fork)
        members = []
        for shard_name, brief in zip(names, briefs, strict=True):
            members.append(
                await self._spawn(
                    shard_name,
                    brief,
                    requested_model=requested_model,
                    workspace=workspace,
                    fork=fork,
                )
            )
        return members

    async def _spawn(
        self,
        name: str,
        brief: str,
        *,
        requested_model: str | None,
        workspace: Literal["inherit", "share"],
        fork: str | None = None,
    ) -> SwarmMember:
        self._ensure_names_free((name,))
        source_sid = self._resolve_fork_source(fork) if fork is not None else None
        manager = self._worktrees() if workspace == "share" else None
        creation = await manager.create(name) if manager else None
        if self._member_prepare is not None:
            self._member_prepare(
                Path(creation.record.worktree_path) if creation else None
            )
        session = (
            self._host.open_session()
            if source_sid is None
            else self._host.open_session(self._forked_session(source_sid))
        )
        member = self.roster.add(
            name, session.record.meta.id, requested_model=requested_model
        )
        if creation is not None:
            bind_member(member, creation)
        self._host.pin_session(member.session_id, self._pin_owner)
        self._persist()
        # The brief wakes the worker, so its tools and policy must be bound first.
        if self.member_ready is not None:
            self.member_ready(member.name, member.session_id)
        self.notifier.emit(member, "member_added", f"worker {member.name} added")
        await self.post(self._coordinator_name, f"@{member.name} {brief}")
        return member

    def _session_id_for(self, source: str) -> str:
        """The session id a ``fork`` source names (``coordinator`` included)."""
        if source == self._coordinator_name:
            return self._coordinator_sid
        return self.roster.require(source).session_id

    def _resolve_fork_source(self, source: str) -> str:
        source_sid = self._session_id_for(source)
        if not self._tape_exists(source_sid):
            raise SwarmMemberError(f"missing tape for fork source: {source!r}")
        return source_sid

    def _forked_session(self, source_sid: str) -> str:
        """Persist a seeded copy of ``source_sid``'s tape; return its new id."""
        entries = self._host.open_session(source_sid).session.tape.entries
        record = self._host.store.create(
            cwd=self._host.workspace,
            entries=entries,
            internal=True,
            swarm_id=self._swarm_id,
            owner_session_id=source_sid,
        )
        return record.meta.id

    def _ensure_capacity(self, count: int) -> None:
        live = self.roster.live_worker_count()
        if live + count > self._max_workers:
            raise SwarmLimitError(
                f"swarm {self._swarm_id!r} has {live}/{self._max_workers} workers; "
                f"{count} more would exceed the cap"
            )

    def _ensure_names_free(self, names: Sequence[str]) -> None:
        for name in names:
            if not NAME_PATTERN.match(name):
                raise SwarmMemberError(f"invalid member name: {name!r}")
            if self.roster.get(name) is not None:
                raise SwarmMemberError(f"duplicate member name: {name!r}")

    async def post(self, sender: str, text: str) -> BoardMessage:
        """Append a board message and route its wake-ups."""
        self._ensure_writable()
        message = self.board.post(sender, text)
        if self._store is not None:
            self._store.append(message)
        await self._runner.route(message)
        return message

    async def park_member(
        self, name: str, since: int, mentions_only: bool
    ) -> tuple[list[BoardMessage], bool]:
        """``swarm_wait``: deliver the unread backlog, or declare a park."""
        self._ensure_writable()
        return await self._runner.park(name, since, mentions_only)

    async def read_board(
        self,
        member_name: str,
        *,
        since: int | None = None,
        seqs: Sequence[int] | None = None,
        limit: int = 20,
    ) -> list[BoardMessage]:
        """Bounded board read; only sequential reads advance the cursor."""
        member = self.roster.require(member_name)
        self._ensure_readable()
        messages = self.board.read(since=since, seqs=seqs, limit=limit)
        if seqs is None and messages:
            async with self._lock(member_name):
                member.last_read_seq = max(member.last_read_seq, messages[-1].seq)
                if self._store is not None and self._store.locked:
                    self._persist()
        return messages

    async def submit_user(
        self,
        text: str,
        *,
        on_turn: OnTurn | None = None,
        stream_sink: StreamSink | None = None,
    ) -> None:
        """Coordinator human interruption; it outranks pending board wakes."""
        self._ensure_writable()
        await self._arbiter.submit_human(text, on_turn=on_turn, stream_sink=stream_sink)

    async def switch_model(self, name: str, model_spec: str) -> SwarmMember:
        """Rebind a WAITING/STOPPED member to a new model, immediately."""
        member = self.roster.require(name)
        self._ensure_writable()
        if self._model_resolver is None:
            raise SwarmMemberError(f"no model resolver configured for {name!r}")
        resolved = self._model_resolver(model_spec)
        async with self._lock(name):
            if member.state not in (MemberState.WAITING, MemberState.STOPPED):
                raise SwarmMemberError(
                    f"member {name!r} is {member.state.value}; "
                    "model switch needs WAITING or STOPPED"
                )
            session = self._host.open_session(member.session_id)
            session.switch_provider(
                resolved.client,
                profile=resolved.auth_profile,
                model=resolved.model_id,
            )
            member.requested_model = model_spec
            member.resolved_auth_profile = resolved.auth_profile
            member.resolved_model_id = resolved.model_id
            self._persist()
            self.notifier.emit(
                member, "model_switched", f"{member.name} switched to {model_spec}"
            )
        return member

    async def kill(self, name: str) -> SwarmMember:
        """Tombstone a member: cancel its tasks, unpin, and never revive."""
        member = self.roster.require(name)
        self._ensure_writable()
        async with self._lock(name):
            if member.state is MemberState.KILLED:
                return member
            member.state = MemberState.KILLED
            member.state_changed_at = time.time()
            self._persist()
            self.notifier.emit(member, "member_killed", f"worker {member.name} killed")
            if name == self._coordinator_name:
                self._arbiter.cancel()
            for task in self._runner.member_tasks(name):
                task.cancel()
            live = self._runner.member_tasks(name)
            if live:
                await asyncio.gather(*live, return_exceptions=True)
            await self._host.cancel(member.session_id)
            self._host.unpin_session(member.session_id, self._pin_owner)
        record = record_for(member)
        if record is not None:
            self._removals[name] = await self._worktrees().safe_remove(record)
        return member

    def removal_for(self, name: str) -> RemovalResult | None:
        """The worktree removal diagnostics of the last ``kill``, if any."""
        return self._removals.get(name)

    def _worktrees(self) -> WorktreeManager:
        if self._swarm_dir is None:
            raise SwarmError("workspace='share' requires a persisted swarm dir")
        return WorktreeManager(
            self._host.workspace, self._swarm_dir / "worktrees", self._swarm_id
        )

    def _ensure_writable(self) -> None:
        if self._store is not None:
            self._store.ensure_writable(self.roster, self.board)

    def _ensure_readable(self) -> None:
        if self._store is not None:
            self._store.ensure_readable(self.roster, self.board)

    def _persist(self) -> None:
        if self._store is not None:
            self._store.save(self.roster)

    def _tape_exists(self, session_id: str) -> bool:
        return (self._host.store.sessions_dir / f"{session_id}.jsonl").exists()

    def _repin(self) -> None:
        for member in self.roster.members():
            if member.state is not MemberState.KILLED:
                self._host.pin_session(member.session_id, self._pin_owner)

    def _track(self, task: asyncio.Task[None]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _stop(self, member: SwarmMember, reason: str) -> None:
        member.state = MemberState.STOPPED
        member.state_changed_at = time.time()
        member.stop_reason = reason
        self.notifier.emit(
            member, "worker_finished", f"worker {member.name} stopped: {reason}"
        )

    def _bump_run_gen(self, name: str) -> int:
        run_gen = self._run_gen.get(name, 0) + 1
        self._run_gen[name] = run_gen
        return run_gen

    def _lock(self, name: str) -> asyncio.Lock:
        return self._locks.setdefault(name, asyncio.Lock())
