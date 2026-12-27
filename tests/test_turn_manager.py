"""TurnManager: single-writer admission + routing onto the item-4 queues."""

import asyncio
from collections import deque
from threading import Lock
from types import SimpleNamespace
from typing import Any

import pytest

from sake.agent.harness import AdmissionDecision, TurnAdmission, TurnManager, queues
from sake.provider.types import ImageAttachment


class _FakeSession:
    """Minimal duck-typed AgentSession surface TurnManager actually touches."""

    def __init__(self, session_id: str = "s1") -> None:
        self.session = SimpleNamespace(stream_sinks=[])
        self.record = SimpleNamespace(meta=SimpleNamespace(id=session_id))
        self.steering_queue: deque[str] = deque()
        self.follow_up_queue: deque[str] = deque()

    def steer(self, text: str) -> None:
        self.steering_queue.append(text)

    def follow_up(self, text: str) -> None:
        self.follow_up_queue.append(text)


async def test_idle_turn_processes_and_attaches_stream_sink() -> None:
    sess = _FakeSession()
    manager: TurnManager = TurnManager(sess)
    sink = object()
    seen_during: list[list[object]] = []

    async def body(admission: TurnAdmission) -> str:
        assert admission.decision == AdmissionDecision.PROCESS
        seen_during.append(list(sess.session.stream_sinks))
        return "done"

    result = await manager.handle("hi", on_turn=body, stream_sink=sink)

    assert result == "done"
    assert seen_during == [[sink]]  # attached for the turn's duration
    assert sess.session.stream_sinks == []  # detached afterwards


async def test_busy_turn_routes_to_follow_up_queue() -> None:
    sess = _FakeSession()
    manager: TurnManager = TurnManager(sess)
    started, release = asyncio.Event(), asyncio.Event()
    decisions: list[AdmissionDecision] = []

    async def first(admission: TurnAdmission) -> str:
        decisions.append(admission.decision)
        started.set()
        await release.wait()
        return "first"

    async def second(admission: TurnAdmission) -> str:
        decisions.append(admission.decision)
        return "second"

    inflight = asyncio.create_task(manager.handle("a", on_turn=first))
    await started.wait()  # first turn holds the single-writer lock
    second_result = await manager.handle("b", on_turn=second)
    release.set()
    first_result = await inflight

    assert decisions == [AdmissionDecision.PROCESS, AdmissionDecision.FOLLOW_UP]
    assert list(sess.follow_up_queue) == ["b"]  # producer for the item-4 queue
    assert not sess.steering_queue
    assert (first_result, second_result) == ("first", "second")


async def test_busy_turn_steers_when_configured() -> None:
    sess = _FakeSession()
    manager: TurnManager = TurnManager(sess, steer_when_busy=True)
    started, release = asyncio.Event(), asyncio.Event()
    decisions: list[AdmissionDecision] = []

    async def first(_: TurnAdmission) -> None:
        started.set()
        await release.wait()

    async def second(admission: TurnAdmission) -> None:
        decisions.append(admission.decision)

    inflight = asyncio.create_task(manager.handle("a", on_turn=first))
    await started.wait()
    await manager.handle("b", on_turn=second)
    release.set()
    await inflight

    assert decisions == [AdmissionDecision.STEER]
    assert list(sess.steering_queue) == ["b"]
    assert not sess.follow_up_queue


async def test_queued_turn_body_never_runs_process() -> None:
    # A turn admitted mid-run is routed onto the queue; its on_turn body only
    # *acknowledges* (returns immediately, non-PROCESS). It must NOT execute any
    # PROCESS work — that would start a second loop on the same session. The
    # queued text is injected into the in-flight run's loop by the queue drain,
    # not by re-entering on_turn.
    sess = _FakeSession()
    manager: TurnManager = TurnManager(sess)
    started, release = asyncio.Event(), asyncio.Event()
    processed: list[str] = []  # bodies that reached PROCESS work

    async def first(admission: TurnAdmission) -> str:
        assert admission.decision == AdmissionDecision.PROCESS
        processed.append("first")
        started.set()
        await release.wait()
        return "first"

    async def second(admission: TurnAdmission) -> str:
        # Non-PROCESS: the body must bail out without doing PROCESS work.
        assert admission.decision == AdmissionDecision.FOLLOW_UP
        assert admission.queue_depth == 1
        processed.append("second-ack")  # only the acknowledgment ran
        return "queued"

    inflight = asyncio.create_task(manager.handle("a", on_turn=first))
    await started.wait()
    second_result = await manager.handle("b", on_turn=second)
    release.set()
    await inflight

    # Only the in-flight turn did PROCESS work; the second turn only acked.
    assert processed == ["first", "second-ack"]
    assert second_result == "queued"
    # The text was routed onto the queue for the in-flight run's loop to drain.
    assert list(sess.follow_up_queue) == ["b"]


async def _busy_decision(
    *, steer_when_busy: bool, busy_mode: Any
) -> tuple[list[AdmissionDecision], _FakeSession]:
    sess = _FakeSession()
    manager: TurnManager = TurnManager(sess, steer_when_busy=steer_when_busy)
    started, release = asyncio.Event(), asyncio.Event()
    decisions: list[AdmissionDecision] = []

    async def first(_: TurnAdmission) -> None:
        started.set()
        await release.wait()

    async def second(admission: TurnAdmission) -> None:
        decisions.append(admission.decision)

    inflight = asyncio.create_task(manager.handle("a", on_turn=first))
    await started.wait()
    kwargs: dict[str, Any] = {} if busy_mode is None else {"busy_mode": busy_mode}
    await manager.handle("b", on_turn=second, **kwargs)
    release.set()
    await inflight
    return decisions, sess


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steer_when_busy", "busy_mode", "expected"),
    [
        (True, "follow_up", AdmissionDecision.FOLLOW_UP),
        (False, "steer", AdmissionDecision.STEER),
        (True, None, AdmissionDecision.STEER),
        (False, None, AdmissionDecision.FOLLOW_UP),
    ],
)
async def test_busy_mode_overrides_steer_when_busy(
    steer_when_busy: bool, busy_mode: Any, expected: AdmissionDecision
) -> None:
    decisions, sess = await _busy_decision(
        steer_when_busy=steer_when_busy, busy_mode=busy_mode
    )
    assert decisions == [expected]
    if expected is AdmissionDecision.STEER:
        assert list(sess.steering_queue) == ["b"]
        assert not sess.follow_up_queue
    else:
        assert list(sess.follow_up_queue) == ["b"]
        assert not sess.steering_queue


def _queue_owner() -> SimpleNamespace:
    return SimpleNamespace(
        _queue_lock=Lock(),
        steering_queue=deque(),
        follow_up_queue=deque(),
        queue_mode="all",
        _queue_rev=0,
    )


def test_queues_snapshot_order_and_pop_last_rev_and_mode_guards() -> None:
    owner = _queue_owner()
    image = ImageAttachment(path="/tmp/a.png", media_type="image/png", name="a.png")
    queues.steer(owner, "steer one", images=[image])
    queues.follow_up(owner, "queued one")
    queues.steer(owner, "steer two")
    queues.follow_up(owner, "queued two")

    snap = queues.snapshot(owner)
    assert [(item.text, item.mode) for item in snap.items] == [
        ("steer one", "steer"),
        ("steer two", "steer"),
        ("queued one", "follow_up"),
        ("queued two", "follow_up"),
    ]
    assert snap.items[0].images == (image,)

    assert queues.pop_last(owner, expected_rev=snap.revision - 1) is None
    assert len(queues.snapshot(owner).items) == 4
    assert (
        queues.pop_last(owner, expected_rev=snap.revision, expected_mode="steer")
        is None
    )
    assert len(queues.snapshot(owner).items) == 4

    popped = queues.pop_last(
        owner, expected_rev=snap.revision, expected_mode="follow_up"
    )
    assert popped is not None and popped.text == "queued two"
    snap2 = queues.snapshot(owner)
    assert snap2.revision > snap.revision
    popped2 = queues.pop_last(
        owner, expected_rev=snap2.revision, expected_mode="follow_up"
    )
    assert popped2 is not None and popped2.text == "queued one"
    snap3 = queues.snapshot(owner)
    popped3 = queues.pop_last(owner, expected_rev=snap3.revision, expected_mode="steer")
    assert popped3 is not None and popped3.text == "steer two"
    assert popped3.mode == "steer"


@pytest.mark.asyncio
async def test_wait_when_busy_serializes_as_process_without_queueing() -> None:
    sess = _FakeSession()
    manager: TurnManager = TurnManager(sess, steer_when_busy=True)
    started, release = asyncio.Event(), asyncio.Event()
    order: list[tuple[str, AdmissionDecision]] = []

    async def first(admission: TurnAdmission) -> None:
        order.append(("first_start", admission.decision))
        started.set()
        await release.wait()
        order.append(("first_end", admission.decision))

    async def second(admission: TurnAdmission) -> None:
        order.append(("second", admission.decision))

    inflight = asyncio.create_task(manager.handle("a", on_turn=first))
    await started.wait()
    waiting = asyncio.create_task(
        manager.handle("b", on_turn=second, wait_when_busy=True)
    )
    await asyncio.sleep(0.02)
    assert not waiting.done()
    assert not sess.follow_up_queue
    assert not sess.steering_queue

    release.set()
    await asyncio.gather(inflight, waiting)
    assert order == [
        ("first_start", AdmissionDecision.PROCESS),
        ("first_end", AdmissionDecision.PROCESS),
        ("second", AdmissionDecision.PROCESS),
    ]
