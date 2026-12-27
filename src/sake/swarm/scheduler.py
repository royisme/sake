"""Execution and reaping of member PROCESS turns (swarm.md §5.2).

Every wake is a single serialized dispatch: the member lock guards state
transitions, the host owns the turn, and the reaper commits exactly one
terminal roster state per generation.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from sake.agent.harness import AdmissionDecision
from sake.agent.loop.types import LoopStatus
from sake.agent.runtime.tape import TapeEntryKind
from sake.host.types import HostTurnContext, HostTurnResult, Source
from sake.swarm.board import BoardMessage
from sake.swarm.types import MemberState, ParkIntent, SwarmMember, SwarmMemberError

if TYPE_CHECKING:
    from sake.agent.harness.session import AgentSession
    from sake.swarm.service import SwarmService


class WakeRunner:
    """Spawns member wakes and reaps their outcomes into roster states."""

    def __init__(self, service: SwarmService) -> None:
        self._svc = service
        self._member_tasks: dict[str, set[asyncio.Task[None]]] = {}

    def spawn(self, member: SwarmMember, run_gen: int, seqs: list[int]) -> None:
        """Schedule one wake; coordinator wakes go through the arbiter."""
        if member.name == self._svc._coordinator_name:
            self._svc._arbiter.offer_wake(run_gen, seqs)
            return
        task = asyncio.create_task(
            self.run(member.name, run_gen, seqs),
            name=f"swarm-wake-{member.name}-{run_gen}",
        )
        self._track(member.name, task)

    def _advance(self, member: SwarmMember, state: MemberState) -> None:
        member.state = state
        member.state_changed_at = time.time()
        sink = self._svc.state_change_sink
        if sink is not None:
            sink(member)

    def member_tasks(self, name: str) -> list[asyncio.Task[None]]:
        """Live dispatch tasks owned by one member."""
        return [task for task in self._member_tasks.get(name, ()) if not task.done()]

    async def route(self, message: BoardMessage) -> None:
        """Deliver one board post to its eligible recipients."""
        svc = self._svc
        depth = svc._wake_depth.get(message.sender, 0) + 1
        for name in svc.board.recipients(message):
            member = svc.roster.require(name)
            async with svc._lock(name):
                if member.state is MemberState.KILLED:
                    continue
                if member.stop_reason == "missing_tape":
                    continue
                member.pending_seqs.append(message.seq)
                if member.state in (
                    MemberState.WORKING,
                    MemberState.PARKING,
                    MemberState.QUEUED,
                ):
                    continue
                if depth > svc._max_auto_wakes:
                    svc._stop(member, "storm_guard")
                    svc._persist()
                    continue
                seqs = member.pending_seqs
                member.pending_seqs = []
                member.delivered_seq = max(member.delivered_seq, *seqs)
                self._advance(member, MemberState.QUEUED)
                member.stop_reason = None
                run_gen = svc._bump_run_gen(name)
                svc._wake_depth[name] = depth
                self.spawn(member, run_gen, seqs)
                svc._persist()

    async def park(
        self, name: str, since: int, mentions_only: bool
    ) -> tuple[list[BoardMessage], bool]:
        """``swarm_wait``: deliver the unread backlog, or declare a park."""
        svc = self._svc
        member = svc.roster.require(name)
        async with svc._lock(name):
            if member.state is not MemberState.WORKING:
                raise SwarmMemberError(f"member {name!r} is not working; cannot park")
            cursor = max(since, member.delivered_seq)
            matches = svc.board.unread(name, cursor, mentions_only)
            if matches:
                latest = matches[-1].seq
                member.last_read_seq = max(member.last_read_seq, latest)
                member.delivered_seq = max(member.delivered_seq, latest)
                matched = {message.seq for message in matches}
                member.pending_seqs = [
                    seq for seq in member.pending_seqs if seq not in matched
                ]
                svc._persist()
                return matches, False
            member.wait_since = since
            member.mentions_only = mentions_only
            svc._park_intents[name] = ParkIntent(
                generation=svc._run_gen.get(name, 0),
                since=since,
                mentions_only=mentions_only,
            )
            self._advance(member, MemberState.PARKING)
            svc._persist()
            return [], True

    def _track(self, name: str, task: asyncio.Task[None]) -> None:
        tasks = self._member_tasks.setdefault(name, set())
        tasks.add(task)
        self._svc._tasks.add(task)

        def done(finished: asyncio.Task[None]) -> None:
            self._svc._tasks.discard(finished)
            tasks.discard(finished)

        task.add_done_callback(done)

    async def run(self, name: str, run_gen: int, seqs: list[int]) -> None:
        """Deliver one wake batch through ``AgentHost`` and reap the outcome."""
        member = self._svc.roster.require(name)
        if member.state is MemberState.KILLED:
            return
        session = self._svc._host.open_session(member.session_id)
        self._apply_resolved_model(session, member)
        start_len = len(session.record.tape.entries)
        text = self.render(seqs)
        async with self._svc._lock(name):
            if member.state is MemberState.QUEUED:
                self._advance(member, MemberState.WORKING)
        try:
            submission = await self._svc._host.submit(
                member.session_id,
                text,
                on_turn=self.turn_runner(member.session_id, text),
                source=Source.SWARM,
            )
            outcome = await submission.wait()
        except asyncio.CancelledError:
            self.reap(name, run_gen, "cancelled", None, start_len)
            raise
        except Exception:
            self.reap(name, run_gen, "error", None, start_len)
            return
        self.reap(name, run_gen, "result", outcome, start_len)

    def _apply_resolved_model(self, session: AgentSession, member: SwarmMember) -> None:
        """Rebuild and apply the persisted model binding on every wake."""
        resolver = self._svc._model_resolver
        if member.resolved_model_id is None or resolver is None:
            return
        spec = member.requested_model or member.resolved_model_id
        resolved = resolver(spec)
        session.switch_provider(
            resolved.client,
            profile=member.resolved_auth_profile or resolved.auth_profile,
            model=member.resolved_model_id or resolved.model_id,
        )

    def reap(
        self, name: str, run_gen: int, kind: str, outcome: object, start_len: int
    ) -> None:
        """Commit the single terminal roster state for one finished generation."""
        svc = self._svc
        member = svc.roster.get(name)
        if member is None or member.state is MemberState.KILLED:
            return
        if svc._run_gen.get(name) != run_gen:
            return
        svc._wake_depth.pop(name, None)
        intent = svc._park_intents.pop(name, None)
        if kind != "result":
            svc._stop(member, kind)
            svc._persist()
            return
        if outcome is None:
            # Busy ack: the text rode a running turn's follow-up queue.
            svc._stop(member, "busy")
            svc._persist()
            return
        loop_result = getattr(outcome, "loop_result", None)
        if loop_result is None:
            svc._stop(member, "timeout")
            svc._persist()
            return
        status = getattr(loop_result, "status", None)
        stop_reason = getattr(loop_result, "stop_reason", None)
        if (
            status == LoopStatus.COMPLETED
            and stop_reason == "tool_terminate"
            and intent is not None
            and intent.generation == run_gen
        ):
            if self.mixed_batch_failure(member, start_len):
                svc._stop(member, "tool_error")
                svc._persist()
                return
            self._advance(member, MemberState.WAITING)
            member.stop_reason = None
            member.wait_since = intent.since
            member.mentions_only = intent.mentions_only
            svc._persist()
            self.recheck_backlog(member)
            return
        reasons: dict[object, str] = {
            LoopStatus.COMPLETED: "natural_return",
            LoopStatus.MAX_STEPS: "max_steps",
            LoopStatus.CANCELLED: "cancelled",
        }
        svc._stop(member, reasons.get(status, "error"))
        svc._persist()

    def recheck_backlog(self, member: SwarmMember) -> None:
        """Wake a member that accumulated backlog while it was not runnable."""
        if not member.pending_seqs:
            return
        svc = self._svc
        oldest = svc.board.get(min(member.pending_seqs))
        sender = oldest.sender if oldest is not None else member.name
        depth = svc._wake_depth.get(sender, 0) + 1
        if depth > svc._max_auto_wakes:
            svc._stop(member, "storm_guard")
            svc._persist()
            return
        seqs = member.pending_seqs
        member.pending_seqs = []
        member.delivered_seq = max(member.delivered_seq, *seqs)
        self._advance(member, MemberState.QUEUED)
        run_gen = svc._bump_run_gen(member.name)
        svc._wake_depth[member.name] = depth
        self.spawn(member, run_gen, seqs)
        svc._persist()

    def mixed_batch_failure(self, member: SwarmMember, start_len: int) -> bool:
        """True when a tool_terminate turn also carried a failed tool result."""
        session = self._svc._host.open_session(member.session_id)
        return any(
            entry.kind_value == TapeEntryKind.TOOL_RESULT.value
            and entry.payload.get("status") != "ok"
            for entry in session.record.tape.entries[start_len:]
        )

    def render(self, seqs: list[int]) -> str:
        """Format a wake batch as ``[#seq] sender: text`` lines."""
        messages = (self._svc.board.get(seq) for seq in seqs)
        return "\n".join(
            f"[#{m.seq}] {m.sender}: {m.text}" for m in messages if m is not None
        )

    def turn_runner(
        self, session_id: str, text: str
    ) -> Callable[[HostTurnContext], Awaitable[HostTurnResult | None]]:
        """Build the front-end turn body for one delivered wake."""

        async def runner(ctx: HostTurnContext) -> HostTurnResult | None:
            if ctx.decision is not AdmissionDecision.PROCESS:
                return None
            session = self._svc._host.open_session(session_id)
            loop_result = await session.submit_user(text)
            return HostTurnResult(loop_result=loop_result)

        return runner
