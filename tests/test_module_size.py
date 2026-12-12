"""Gate: no ``src/sake`` module may grow past its line budget.

A file getting large is a design signal, not just a number — when a module
crosses the budget, the right move is usually to stop and rethink the boundary
(split a facade from its mechanism, pull a cohesive helper into its own module),
not to raise the limit. This test is the hard backstop so a quiet creep can't
land; the *thinking* is documented in ``CLAUDE.md`` and
``docs/tasks/large-file-refactor.md``.

Hard cap: ``MAX_LINES``. Files that legitimately own a single broad
responsibility (the ReAct state machine, the app composition factory, the
Textual shell, the tape/replay API, slash-command dispatch) are listed in
``OWNED_EXEMPTIONS`` with a slightly looser per-file ceiling. That list must
mirror ``docs/tasks/large-file-refactor.md`` Phase 6; adding an entry means
writing a follow-up reason there in the same change.
"""

from __future__ import annotations

from pathlib import Path

# Hard ceiling for any module not in OWNED_EXEMPTIONS.
MAX_LINES = 500

# Files that own a single broad responsibility and carry a documented follow-up
# reason in docs/tasks/large-file-refactor.md (Phase 6). The value is a looser
# ceiling kept close to the current size so a small, justified addition still
# passes but a real regression trips the gate.
OWNED_EXEMPTIONS: dict[str, int] = {
    "app/build.py": 470,
    "app/commands/router.py": 460,
    "agent/loop/runner.py": 500,
    "agent/runtime/executor.py": 470,
    "agent/runtime/tape.py": 460,
    "capability/workflow.py": 480,
}

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "sake"


def _line_count(path: Path) -> int:
    """Physical line count of the file (incl. blanks/comments/docstrings).

    Kept deliberately simple so the budget reads the same as ``rtk wc -l``;
    if we ever want code-only lines, swap this body for an AST-based counter
    without touching the gate structure.
    """
    return len(path.read_text(encoding="utf-8").splitlines())


def test_no_module_exceeds_line_budget() -> None:
    """Fail if any ``src/sake`` module is over its line budget.

    On failure the message names each offender with actual vs. allowed line
    count. To resolve: split the file along its seams (see
    ``docs/tasks/large-file-refactor.md`` for the patterns used so far), or, if
    the file genuinely owns one broad responsibility, register it in
    ``OWNED_EXEMPTIONS`` **and** add a follow-up reason to the Phase 6 table.
    """
    over: list[tuple[str, int, int]] = []  # (relpath, actual, limit)
    for py in sorted(SRC_ROOT.rglob("*.py")):
        rel = str(py.relative_to(SRC_ROOT))
        limit = OWNED_EXEMPTIONS.get(rel, MAX_LINES)
        count = _line_count(py)
        if count > limit:
            over.append((rel, count, limit))
    assert not over, (
        "modules over line budget — rethink the boundary and split the file, "
        "or register an owned exemption in OWNED_EXEMPTIONS + Phase 6 table:\n"
        + "\n".join(f"  {rel}: {count} > {limit}" for rel, count, limit in over)
    )
