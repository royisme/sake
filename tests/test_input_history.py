"""Unit tests for Composer input history filtering and browse state."""

from __future__ import annotations

from types import SimpleNamespace

from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.app.tui.input_history import InputHistory, auto_nudge_ids, history_entries
from sake.host.continuation import GOAL_CONTINUATION_PROMPT


def _make_runtime(tape: InMemoryTape) -> SimpleNamespace:
    return SimpleNamespace(record=SimpleNamespace(tape=tape))


def test_history_entries_filters_synthetic_empty_and_adjacent_duplicates() -> None:
    tape = InMemoryTape()
    tape.append_user("first prompt")
    tape.append_user("first prompt")
    tape.append_user("   \n\t  ")
    tape.append_user("")
    tape.append_user("auto nudge text")
    tape.append_event(
        "steering.injected", {"turn": 1, "count": 1, "source": "pre_stop"}
    )
    tape.append_user("manual steer")
    tape.append_event(
        "steering.injected", {"turn": 2, "count": 1, "source": "steering"}
    )
    tape.append_user("manual follow up")
    tape.append_event(
        "steering.injected", {"turn": 3, "count": 1, "source": "follow_up"}
    )
    tape.append_user("<system-reminder>\nDo more work\n</system-reminder>")
    tape.append_user('<skill name="demo" base_dir="/tmp">\nbody\n</skill>\n\narg')
    tape.append_user(GOAL_CONTINUATION_PROMPT)
    tape.append_user("second prompt")
    tape.append_user("first prompt")

    lineage = tape.lineage()
    auto_ids = auto_nudge_ids(tape.entries, {e.id for e in lineage})
    assert history_entries(lineage, auto_ids) == [
        "first prompt",
        "manual steer",
        "manual follow up",
        "second prompt",
        "first prompt",
    ]


def test_history_entries_skips_non_str_and_respects_active_branch() -> None:
    tape = InMemoryTape()
    root = tape.append_user("root prompt")
    tape.append_user("old branch prompt")
    tape.rewind(root.id)
    tape.append_user("active branch prompt")
    tape.append(TapeEntryKind.USER, {"content": ["not", "a", "str"]})

    lineage = tape.lineage()
    assert history_entries(lineage, set()) == ["root prompt", "active branch prompt"]


def test_history_entries_has_no_size_cap() -> None:
    tape = InMemoryTape()
    for i in range(250):
        tape.append_user(f"prompt-{i}")

    lineage = tape.lineage()
    items = history_entries(lineage, set())
    assert len(items) == 250
    assert items[0] == "prompt-0"
    assert items[-1] == "prompt-249"


def test_input_history_older_newer_boundaries_and_draft_restore() -> None:
    tape = InMemoryTape()
    tape.append_user("one")
    tape.append_user("two")
    rt = _make_runtime(tape)

    hist = InputHistory()
    assert hist.browsing is False
    assert hist.newer() is None

    assert hist.older(rt, "work in progress") == "two"
    assert hist.browsing is True
    assert hist.older(rt, "two") == "one"
    assert hist.older(rt, "one") is None
    assert hist.browsing is True

    assert hist.newer() == "two"
    assert hist.browsing is True
    assert hist.newer() == "work in progress"
    assert hist.browsing is False
    assert hist.newer() is None


def test_input_history_empty_tape_stays_unbrowsed() -> None:
    rt = _make_runtime(InMemoryTape())
    hist = InputHistory()
    assert hist.older(rt, "draft") is None
    assert hist.browsing is False
    assert hist.older(None, "draft") is None
    assert hist.browsing is False


def test_input_history_note_text_exits_browse_and_resets_snapshot() -> None:
    tape = InMemoryTape()
    tape.append_user("one")
    tape.append_user("two")
    rt = _make_runtime(tape)

    hist = InputHistory()
    assert hist.older(rt, "") == "two"
    hist.note_text("two")
    assert hist.browsing is True

    hist.note_text("two edited")
    assert hist.browsing is False

    tape.append_user("three")
    assert hist.older(rt, "two edited") == "three"
    assert hist.newer() == "two edited"


def test_input_history_runtime_switch_drops_stale_snapshot() -> None:
    tape_a = InMemoryTape()
    tape_a.append_user("alpha")
    tape_b = InMemoryTape()
    tape_b.append_user("beta")
    rt_a = _make_runtime(tape_a)
    rt_b = _make_runtime(tape_b)

    hist = InputHistory()
    assert hist.older(rt_a, "draft-a") == "alpha"
    assert hist.older(rt_b, "alpha") == "beta"
    assert hist.newer(rt_b, "beta") == "alpha"

    assert hist.older(rt_a, "") == "alpha"
    assert hist.newer(rt_b, "alpha") is None
    assert hist.browsing is False

    tape_c = InMemoryTape()
    tape_c.append_user("gamma")
    rt_a.record.tape = tape_c
    assert hist.older(rt_a, "") == "gamma"
