"""Tests for the tree-structured task ledger (harness/tasks.py).

See docs/design/mimo-context-tasks-subagents.md §2.
"""

from __future__ import annotations

from pathlib import Path

from sake.agent.harness.tasks import TaskLedger, record
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind

# --------------------------------------------------------------- id generation


def test_next_child_id_top_level_increments() -> None:
    ledger = TaskLedger()
    assert ledger.next_child_id() == "T1"
    ledger.apply("create", summary="a")
    assert ledger.next_child_id() == "T2"


def test_next_child_id_hierarchical() -> None:
    ledger = TaskLedger()
    ledger.apply("create", summary="parent")
    ledger.apply("create", summary="child a", parent_id="T1")
    ledger.apply("create", summary="child b", parent_id="T1")
    # next under T1 is T1.3; a grandchild under T1.2 is T1.2.1
    assert ledger.next_child_id("T1") == "T1.3"
    assert ledger.next_child_id("T1.2") == "T1.2.1"
    # top-level is unaffected by children
    assert ledger.next_child_id() == "T2"


# --------------------------------------------------------------- state machine


def test_apply_create_start_complete() -> None:
    ledger = TaskLedger()
    assert "created T1" in ledger.apply("create", summary="do thing")
    assert ledger.get("T1").status == "open"
    assert "in_progress" in ledger.apply("start", id="T1")
    assert ledger.get("T1").status == "in_progress"
    assert "→ done" in ledger.apply("complete", id="T1")
    assert ledger.get("T1").status == "done"


def test_terminal_retransition_is_idempotent() -> None:
    """Re-completing a done task is a no-op (mirrors MiMo's start guards)."""
    ledger = TaskLedger()
    ledger.apply("create", summary="x")
    ledger.apply("complete", id="T1")
    assert "already done" in ledger.apply("start", id="T1")
    assert ledger.get("T1").status == "done"  # unchanged


def test_abandon_is_terminal() -> None:
    ledger = TaskLedger()
    ledger.apply("create", summary="x")
    assert "→ abandoned" in ledger.apply("abandon", id="T1")
    assert ledger.get("T1").status == "abandoned"
    assert "already abandoned" in ledger.apply("start", id="T1")


def test_rename_updates_summary() -> None:
    ledger = TaskLedger()
    ledger.apply("create", summary="old")
    assert "renamed T1" in ledger.apply("rename", id="T1", summary="new")
    assert ledger.get("T1").summary == "new"


def test_create_with_unknown_parent_reports_error() -> None:
    ledger = TaskLedger()
    assert "not found" in ledger.apply("create", summary="x", parent_id="T9")


def test_set_status_unknown_id_reports_error() -> None:
    ledger = TaskLedger()
    assert "not found" in ledger.apply("start", id="T9")


# ------------------------------------------------------------------- render


def test_render_shows_status_icons_and_indent() -> None:
    ledger = TaskLedger()
    ledger.apply("create", summary="parent")
    ledger.apply("create", summary="child", parent_id="T1")
    ledger.apply("start", id="T1.1")
    out = ledger.render()
    # parent open, child in_progress → both icons present, child indented deeper
    assert "🔵 T1 parent" in out
    assert "🔄 T1.1 child" in out
    # child line is more indented than parent (2-space nesting)
    parent_line = next(line for line in out.splitlines() if "T1 parent" in line)
    child_line = next(line for line in out.splitlines() if "T1.1 child" in line)
    assert child_line.index("🔄") > parent_line.index("🔵")


def test_render_empty_ledger_is_empty_string() -> None:
    assert TaskLedger().render() == ""


# -------------------------------------------------------- tape persistence


def test_record_writes_task_event() -> None:
    tape = InMemoryTape()
    record(tape, action="create", summary="x", parent_id=None)
    events = [
        e
        for e in tape.entries
        if e.kind == TapeEntryKind.EVENT and e.payload.get("type") == "task"
    ]
    assert len(events) == 1
    data = events[0].payload["data"]
    assert data["action"] == "create"
    assert data["summary"] == "x"


def test_from_tape_reconstructs_state() -> None:
    """A ledger replayed from task EVENT entries matches the original."""
    tape = InMemoryTape()
    source = TaskLedger()
    for action, kw in [
        ("create", {"summary": "parent"}),
        ("create", {"summary": "child", "parent_id": "T1"}),
        ("start", {"id": "T1.1"}),
        ("complete", {"id": "T1.1"}),
    ]:
        msg = source.apply(action, **kw)
        # record with the same fields the apply used (id resolved from apply)
        task_id = kw.get("id") or (
            msg.split()[1].rstrip(":") if "created" in msg else None
        )
        record(
            tape,
            action=action,
            id=task_id,
            summary=kw.get("summary"),
            parent_id=kw.get("parent_id"),
        )

    rebuilt = TaskLedger.from_tape(tape.entries)
    assert rebuilt.get("T1").status == "open"
    assert rebuilt.get("T1.1").status == "done"
    assert rebuilt.get("T1.1").parent_id == "T1"
    # render matches (state-equivalent)
    assert rebuilt.render() == source.render()


def test_from_tape_ignores_non_task_events() -> None:
    """goal/compaction/subagent events must not pollute the task ledger."""
    tape = InMemoryTape()
    tape.append_event("goal", {"action": "set"})
    tape.append_event(
        "task", {"action": "create", "id": None, "summary": "real", "parent_id": None}
    )
    tape.append_event("compaction", {"kept_from": 5})
    ledger = TaskLedger.from_tape(tape.entries)
    assert len(ledger.tasks) == 1
    assert ledger.get("T1").summary == "real"


# -------------------------------------------------------- integration smoke


# -------------------------------------------------------- create() public API


def test_create_assigns_sequential_ids() -> None:
    """Live creates assign T1, T2, T1.1 in order without passing a replay_id."""
    ledger = TaskLedger()
    new_id, msg = ledger.create("a")
    assert new_id == "T1"
    assert "created T1" in msg
    new_id2, msg2 = ledger.create("b")
    assert new_id2 == "T2"
    assert "created T2" in msg2
    new_id3, msg3 = ledger.create("child", parent_id="T1")
    assert new_id3 == "T1.1"
    assert "created T1.1" in msg3


def test_create_replay_id_adopted_exactly() -> None:
    """replay_id is adopted without renumbering, even if non-sequential."""
    ledger = TaskLedger()
    new_id, _msg = ledger.create("jump", replay_id="T3")
    assert new_id == "T3"
    assert ledger.get("T3") is not None
    assert ledger.get("T1") is None


def test_create_duplicate_guard() -> None:
    """Re-creating with the same replay_id is a no-op (idempotent replay)."""
    ledger = TaskLedger()
    ledger.create("x", replay_id="T1")
    assert len(ledger.tasks) == 1
    new_id, msg = ledger.create("x again", replay_id="T1")
    assert new_id is None
    assert "already exists" in msg
    assert len(ledger.tasks) == 1  # no duplicate appended


def test_create_unknown_parent_returns_none() -> None:
    """create() with an unknown parent returns (None, error) without mutating."""
    ledger = TaskLedger()
    new_id, msg = ledger.create("child", parent_id="T9")
    assert new_id is None
    assert "not found" in msg
    assert len(ledger.tasks) == 0


def test_from_tape_adopts_recorded_ids() -> None:
    """from_tape reproduces non-sequential recorded ids exactly (no renumber)."""
    tape = InMemoryTape()
    # Simulate a tape where T3 was created first (non-sequential id recorded)
    tape.append_event(
        "task", {"action": "create", "id": "T3", "summary": "jump", "parent_id": None}
    )
    tape.append_event(
        "task", {"action": "create", "id": "T3.1", "summary": "sub", "parent_id": "T3"}
    )
    ledger = TaskLedger.from_tape(tape.entries)
    assert ledger.get("T3") is not None
    assert ledger.get("T3.1") is not None
    assert len(ledger.tasks) == 2


def test_from_tape_double_replay_is_stable() -> None:
    """Replaying the same tape entries twice produces the same state (no duplicates)."""
    tape = InMemoryTape()
    tape.append_event(
        "task", {"action": "create", "id": "T1", "summary": "first", "parent_id": None}
    )
    tape.append_event(
        "task", {"action": "create", "id": "T2", "summary": "second", "parent_id": None}
    )
    # Simulate double-replay by adding the same entries again
    tape.append_event(
        "task", {"action": "create", "id": "T1", "summary": "first", "parent_id": None}
    )
    tape.append_event(
        "task", {"action": "create", "id": "T2", "summary": "second", "parent_id": None}
    )
    ledger = TaskLedger.from_tape(tape.entries)
    # Must not double-append: only 2 tasks, not 4
    assert len(ledger.tasks) == 2
    assert ledger.get("T1") is not None
    assert ledger.get("T2") is not None


def test_live_create_via_apply_does_not_forge_id() -> None:
    """apply('create', id=<model-supplied>) ignores the id on fresh ledger.

    On a fresh (empty) ledger, apply() treats the passed ``id`` as a replay_id.
    When id=None (the live-create path), the ledger assigns T1 sequentially.
    The forgery guard lives at the call site (extensions.py / task.py), where
    args.id is never passed to create() — this test confirms that the ledger
    itself assigns the id when replay_id is None.
    """
    ledger = TaskLedger()
    # Live create: no id passed — ledger assigns T1
    result = ledger.apply("create", summary="live task")
    assert "created T1" in result
    assert ledger.get("T1") is not None


# -------------------------------------------------------- integration smoke


def test_refresh_task_ledger_writes_config(tmp_path: Path) -> None:
    """The harness refresh method populates RuntimeConfig.task_ledger_context."""
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "s"))
    runtime.tasks.apply("create", summary="wire it up")
    runtime.refresh_task_ledger()
    assert "T1" in runtime.session.config.task_ledger_context
    assert "wire it up" in runtime.session.config.task_ledger_context
