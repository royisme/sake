"""Pure-logic tests for the streamed-text reveal buffer.

The buffer is fed producer chunks and ticked with an injected clock;
conservation (tick output + flush == feed input) is the core invariant.
"""

import asyncio
import random
import time
from typing import Any

import pytest
from textual.widgets.markdown import MarkdownStream

from sake.app.motion.env import motion_disabled
from sake.app.motion.reveal import RevealBuffer
from sake.app.tui.segment_stream import SegmentStream


def _drain(buffer: RevealBuffer, now: float, *, steps: int = 200) -> tuple[str, float]:
    out = ""
    for _ in range(steps):
        now += 0.05
        out += buffer.tick(now)
        if buffer.backlog_chars == 0:
            break
    return out, now


def test_reveal_conservation_over_tricky_chunk_splits() -> None:
    text = "Hello, 世界! émigré 👨‍👩‍👧‍👦 family; next\r\nline here."
    for seed in range(20):
        rng = random.Random(seed)
        buffer = RevealBuffer()
        now = buffer.tick(0.0) or 0.0
        got = ""
        pos = 0
        while pos < len(text):
            step = rng.randint(1, 7)
            buffer.feed(text[pos : pos + step])
            pos += step
            now += 0.05
            got += buffer.tick(now)
        got += buffer.flush()
        assert got == text, f"seed={seed}"


def test_reveal_cjk_emits_per_char_without_whitespace() -> None:
    buffer = RevealBuffer()
    buffer.tick(0.0)
    buffer.feed("你好世界")
    out, _ = _drain(buffer, 0.0)
    assert out == "你好世界"


def test_reveal_pending_tail_is_held_until_boundary() -> None:
    buffer = RevealBuffer()
    buffer.tick(0.0)
    buffer.feed("hel")
    assert buffer.tick(5.0) == ""
    buffer.feed("lo ")
    assert buffer.tick(5.05) == ""
    assert buffer.tick(5.1) == "hello "


def test_reveal_flush_releases_pending_tail() -> None:
    buffer = RevealBuffer()
    buffer.tick(0.0)
    buffer.feed("unfinished wor")
    assert buffer.flush() == "unfinished wor"
    assert buffer.backlog_chars == 0
    assert buffer.flush() == ""


def test_reveal_burst_raises_speed_and_paces_early_ticks() -> None:
    buffer = RevealBuffer()
    assert buffer.tick(0.0) == ""
    buffer.feed("word " * 400)
    now = 0.0
    first = ""
    now += 0.05
    first += buffer.tick(now)
    assert 0 < len(first) < 2000
    rest, now = _drain(buffer, now)
    assert buffer.speed_cps > 110.0
    assert first + rest + buffer.flush() == "word " * 400


def test_reveal_trickle_emits_within_one_tick() -> None:
    buffer = RevealBuffer()
    buffer.tick(0.0)
    buffer.feed("hi ")
    assert buffer.tick(0.05) == "hi "


def test_reveal_repeated_now_emits_nothing() -> None:
    buffer = RevealBuffer()
    buffer.tick(0.0)
    buffer.feed("hello ")
    assert buffer.tick(0.0) == ""
    assert buffer.tick(0.05) == ""
    assert buffer.tick(0.1) == "hello "
    assert buffer.tick(0.1) == ""


def test_reveal_numbers_split_at_inner_punctuation_but_conserve() -> None:
    buffer = RevealBuffer()
    buffer.tick(0.0)
    buffer.feed("1,000 things")
    out, _ = _drain(buffer, 0.0)
    assert out + buffer.flush() == "1,000 things"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"SAKE_NO_MOTION": "1"}, True),
        ({"SAKE_NO_MOTION": "TRUE"}, True),
        ({"SAKE_NO_MOTION": "0"}, False),
        ({"TERM": "dumb"}, True),
        ({"TERM": "xterm-256color"}, False),
    ],
)
def test_motion_disabled_env(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected: bool
) -> None:
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.delenv("TERM", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert motion_disabled() is expected


def test_reveal_long_unbroken_token_streams_live_without_quadratic_feed() -> None:
    buffer = RevealBuffer()
    buffer.start(0.0)
    text = "A" * 20_000
    started = time.perf_counter()
    for pos in range(0, len(text), 8):
        buffer.feed(text[pos : pos + 8])
    elapsed = time.perf_counter() - started
    # Regression guard for the quadratic re-segmentation bug (was ~9.7s);
    # the bound is generous so slow CI does not flake.
    assert elapsed < 2.0
    out, _ = _drain(buffer, 0.0, steps=400)
    # Visible before any word boundary arrives (pending tail stays capped).
    assert out
    assert out + buffer.flush() == text


def test_reveal_start_primes_clock_without_discarding_output() -> None:
    buffer = RevealBuffer()
    buffer.feed("hello world ")
    buffer.start(100.0)
    assert buffer.tick(100.0) == ""
    out, _ = _drain(buffer, 100.0)
    assert out == "hello world "


def test_reveal_push_front_restores_emitted_text_in_order() -> None:
    buffer = RevealBuffer()
    buffer.start(0.0)
    buffer.feed("alpha beta ")
    emitted = buffer.tick(10.0)
    assert emitted
    buffer.push_front(emitted)
    assert buffer.flush() == "alpha beta "


def _enable_motion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


class _FakeStream:
    """Records successful writes; can fail the first ``fail_first`` writes."""

    def __init__(self, *, fail_first: int = 0) -> None:
        self.written: list[str] = []
        self._fail_first = fail_first
        self.stopped = False

    async def write(self, text: str) -> None:
        if self._fail_first > 0:
            self._fail_first -= 1
            raise RuntimeError("simulated write failure")
        self.written.append(text)

    async def stop(self) -> None:
        self.stopped = True


class _Owner:
    def __init__(self) -> None:
        self._segment: Any = None


@pytest.mark.asyncio
async def test_segment_pump_ends_on_its_own_when_drained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)
    stream = _FakeStream()
    segment = SegmentStream(stream, None, paced=True)
    segment.feed("hi there friend ")
    await asyncio.wait_for(segment.pump_task, timeout=3)
    assert "".join(stream.written) == "hi there friend "


@pytest.mark.asyncio
async def test_segment_pump_pushes_back_failed_write_and_conserves_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)
    stream = _FakeStream(fail_first=1)
    segment = SegmentStream(stream, None, paced=True)
    segment.feed("alpha beta gamma delta ")
    await asyncio.wait_for(segment.pump_task, timeout=3)
    assert stream.written == []
    assert segment.buffer is not None
    assert segment.buffer.flush() == "alpha beta gamma delta "


@pytest.mark.asyncio
async def test_segment_rearmed_pump_never_discards_priming_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)
    stream = _FakeStream(fail_first=1)
    segment = SegmentStream(stream, None, paced=True)
    segment.feed("alpha beta ")
    await asyncio.wait_for(segment.pump_task, timeout=3)
    segment.feed("gamma delta ")
    await segment.flush()
    assert "".join(stream.written) == "alpha beta gamma delta "


class _FakeWidget:
    """Stand-in Markdown widget recording what the stream's _run appends."""

    def __init__(self) -> None:
        self.parts: list[str] = []

    async def append(self, content: Any) -> None:
        self.parts.append(str(content))


class _GatedStream(MarkdownStream):
    """Real MarkdownStream machinery with a gate inside write()."""

    def __init__(self, widget: _FakeWidget) -> None:
        super().__init__(widget)  # type: ignore[arg-type]
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()

    def gate(self) -> None:
        self.release.clear()

    async def write(self, fragment: str) -> None:
        if self._stopped:
            raise RuntimeError("Can't write to the stream after it has stopped.")
        if not fragment:
            return
        self._pending.append(fragment)
        self._new_markup.set()
        self.entered.set()
        await self.release.wait()


@pytest.mark.asyncio
async def test_segment_pump_cancelled_mid_write_does_not_duplicate_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)
    widget = _FakeWidget()
    stream = _GatedStream(widget)
    stream._task = asyncio.create_task(stream._run())
    text = "alpha beta gamma delta "
    segment = SegmentStream(stream, None, paced=True)
    stream.gate()
    segment.feed(text)
    pump = segment.pump_task
    await asyncio.wait_for(stream.entered.wait(), timeout=3)
    pump.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pump
    stream.release.set()
    await segment.flush()
    await asyncio.sleep(0.05)
    await stream.stop()
    assert "".join(widget.parts) == text


@pytest.mark.asyncio
async def test_segment_pump_cancelled_at_sleep_conserves_text_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)
    stream = _FakeStream()
    segment = SegmentStream(stream, None, paced=True)
    segment.feed("alpha beta gamma ")
    pump = segment.pump_task
    await asyncio.sleep(0.01)
    pump.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pump
    await segment.aclose()
    assert "".join(stream.written) == "alpha beta gamma "
    assert segment.sealed
    assert stream.stopped
    assert segment.pump_task is None


@pytest.mark.asyncio
async def test_segment_flush_cancelled_at_gather_still_writes_remainder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)
    stream = _FakeStream()
    segment = SegmentStream(stream, None, paced=True)
    assert segment.buffer is not None
    segment.buffer.feed("hello world tail")

    async def _stubborn_pump() -> None:
        cancelled_once = False
        while True:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                if cancelled_once:
                    raise
                cancelled_once = True

    pump = asyncio.create_task(_stubborn_pump())
    segment.pump_task = pump
    flush_task = asyncio.create_task(segment.flush())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    flush_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush_task
    assert "".join(stream.written) == "hello world tail"
    assert pump.done()


class _EnqueueThenBlockStream:
    def __init__(self) -> None:
        self.written: list[str] = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def write(self, text: str) -> None:
        self.written.append(text)
        self.entered.set()
        await self.release.wait()

    async def stop(self) -> None:
        pass


@pytest.mark.asyncio
async def test_segment_flush_cancelled_at_remainder_write_conserves_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)
    stream = _EnqueueThenBlockStream()
    segment = SegmentStream(stream, None, paced=True)
    assert segment.buffer is not None
    segment.buffer.feed("hello world tail")
    flush_task = asyncio.create_task(segment.flush())
    await asyncio.wait_for(stream.entered.wait(), timeout=3)
    flush_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush_task
    assert "".join(stream.written) == "hello world tail"
    assert segment.pump_task is None


@pytest.mark.asyncio
async def test_segment_close_cancelled_at_stream_stop_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)

    class _BlockingStopStream(_FakeStream):
        def __init__(self) -> None:
            super().__init__()
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def stop(self) -> None:
            self.entered.set()
            await self.release.wait()

    stream = _BlockingStopStream()
    owner = _Owner()
    segment = SegmentStream(stream, None, paced=True, owner=owner)
    owner._segment = segment
    assert segment.buffer is not None
    segment.buffer.feed("hello world tail")
    close_task = asyncio.create_task(segment.aclose())
    await asyncio.wait_for(stream.entered.wait(), timeout=3)
    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task
    assert "".join(stream.written) == "hello world tail"
    assert segment.sealed
    assert owner._segment is None
    assert segment.pump_task is None


class _BlockingFirstWriteStream:
    def __init__(self) -> None:
        self.written: list[str] = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self._first = True

    async def write(self, text: str) -> None:
        if self._first:
            self._first = False
            self.entered.set()
            await self.release.wait()
        self.written.append(text)

    async def stop(self) -> None:
        pass


@pytest.mark.asyncio
async def test_segment_seal_then_aclose_still_flushes_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``seal()`` cancels the pump synchronously; a later ``aclose()`` must

    still flush the remainder and stop the underlying stream (the
    reset_for_turn path only seals, then schedules this close).
    """
    _enable_motion(monkeypatch)
    stream = _FakeStream()
    segment = SegmentStream(stream, None, paced=True)
    segment.feed("alpha beta gamma ")
    segment.seal()
    assert segment.sealed
    assert segment.pump_task is not None and segment.pump_task.cancelling() > 0
    await segment.aclose()
    assert "".join(stream.written) == "alpha beta gamma "
    assert stream.stopped
    assert segment.pump_task is None


@pytest.mark.asyncio
async def test_segment_feed_during_remainder_write_is_drained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_motion(monkeypatch)
    stream = _BlockingFirstWriteStream()
    segment = SegmentStream(stream, None, paced=True)
    assert segment.buffer is not None
    segment.buffer.feed("head tail")
    flush_task = asyncio.create_task(segment.flush())
    await asyncio.wait_for(stream.entered.wait(), timeout=3)
    segment.feed("LATE ")
    stream.release.set()
    await asyncio.wait_for(flush_task, timeout=3)
    assert "".join(stream.written) == "head tailLATE "
    assert segment.pump_task is None
