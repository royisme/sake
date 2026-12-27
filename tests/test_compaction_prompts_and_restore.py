from __future__ import annotations

import json
from pathlib import Path

import pytest

from sake.agent.runtime.compaction.prompts import compaction_prompt
from sake.agent.runtime.compaction.restore import restore_modified_files
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.agent.runtime.types import CompactMode, CompactPolicy


def _tool_entry(entry_id: int, *calls: tuple[str, dict[str, object]]) -> TapeEntry:
    return TapeEntry(
        id=entry_id,
        kind=TapeEntryKind.ASSISTANT,
        payload={
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{entry_id}_{idx}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args),
                        },
                    }
                    for idx, (name, args) in enumerate(calls)
                ],
            },
            "finish_reason": "tool_calls",
        },
    )


def test_compact_policy_defaults_to_sake_mode() -> None:
    assert CompactPolicy().mode == "sake"
    assert CompactPolicy(mode="codex").mode == "codex"
    assert CompactPolicy(mode="claude").mode == "claude"


def test_compaction_prompt_sake_is_the_default_summarizer_prompt() -> None:
    prompt = compaction_prompt("sake")
    assert prompt.startswith("You compress prior conversation history.")
    assert "context-mode source IDs verbatim" in prompt


@pytest.mark.parametrize(
    ("mode", "expected_fragment"),
    [
        ("codex", "context checkpoint"),
        ("claude", "1. Request and intent:"),
    ],
)
def test_compaction_prompt_presets_include_expected_instructions(
    mode: CompactMode, expected_fragment: str
) -> None:
    prompt = compaction_prompt(mode)
    assert expected_fragment in prompt
    assert prompt != compaction_prompt("sake")


@pytest.mark.parametrize("mode", ["sake", "codex", "claude"])
def test_compaction_prompt_appends_non_blank_focus(mode: CompactMode) -> None:
    base = compaction_prompt(mode)
    focused = compaction_prompt(mode, "auth flow")
    assert focused == f"{base}\n\nFocus requested by the user: auth flow"


def test_compaction_prompt_blank_focus_adds_nothing() -> None:
    base = compaction_prompt("sake")
    assert compaction_prompt("sake", "") == base
    assert compaction_prompt("sake", "   \n\t ") == base


def test_restore_orders_newest_first_and_deduplicates_spellings(
    tmp_path: Path,
) -> None:
    (tmp_path / "src").mkdir()
    a = tmp_path / "src" / "a.py"
    b = tmp_path / "src" / "b.py"
    a.write_text("alpha\n", encoding="utf-8")
    b.write_text("beta\n", encoding="utf-8")

    lineage = [
        _tool_entry(1, ("write", {"path": "src/a.py", "content": "alpha\n"})),
        _tool_entry(2, ("write", {"path": "src/b.py", "content": "beta\n"})),
        _tool_entry(3, ("edit", {"file_path": str(a), "old": "x", "new": "y"})),
    ]

    restored = restore_modified_files(lineage, tmp_path)
    expected = (
        "[Recently modified files, re-read from disk after compaction]\n"
        '<file path="src/a.py">\nalpha\n</file>\n'
        '<file path="src/b.py">\nbeta\n</file>'
    )
    assert restored == expected


def test_restore_reads_current_disk_content_not_tool_call_text(
    tmp_path: Path,
) -> None:
    target = tmp_path / "note.txt"
    target.write_text("current disk content", encoding="utf-8")

    lineage = [
        _tool_entry(
            1,
            ("write_file", {"path": "note.txt", "content": "stale tool-call text"}),
        )
    ]

    restored = restore_modified_files(lineage, tmp_path)
    assert "current disk content" in restored
    assert "stale tool-call text" not in restored


def test_restore_returns_empty_for_only_reads_and_no_writes(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    assert restore_modified_files([], tmp_path) == ""
    lineage = [
        _tool_entry(1, ("read", {"path": "a.py"})),
        _tool_entry(2, ("bash", {"command": "cat a.py"})),
    ]
    assert restore_modified_files(lineage, tmp_path) == ""


def test_restore_keeps_newest_when_more_than_max_files(tmp_path: Path) -> None:
    for name in ("one.py", "two.py", "three.py"):
        (tmp_path / name).write_text(f"{name}\n", encoding="utf-8")

    lineage = [
        _tool_entry(1, ("write", {"path": "one.py"})),
        _tool_entry(2, ("write", {"path": "two.py"})),
        _tool_entry(3, ("write", {"path": "three.py"})),
    ]

    restored = restore_modified_files(lineage, tmp_path, max_files=2)
    assert '<file path="three.py">' in restored
    assert '<file path="two.py">' in restored
    assert "one.py" not in restored


def test_restore_skips_invalid_files_without_using_max_files(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("secret\n", encoding="utf-8")

    a = ws / "a.py"
    b = ws / "b.py"
    a.write_text("a\n", encoding="utf-8")
    b.write_text("b\n", encoding="utf-8")
    (ws / "bad.bin").write_bytes(b"\xff\xfe\x00\x01")
    (ws / "link.py").symlink_to(a)
    outside_dir = tmp_path / "ext_dir"
    outside_dir.mkdir()
    (outside_dir / "sub.py").write_text("sub\n", encoding="utf-8")
    (ws / "dir_link").symlink_to(outside_dir)

    lineage = [
        _tool_entry(1, ("write", {"path": "a.py"})),
        _tool_entry(2, ("write", {"path": "b.py"})),
        _tool_entry(3, ("write", {"path": "missing.py"})),
        _tool_entry(4, ("write", {"path": "bad.bin"})),
        _tool_entry(5, ("write", {"path": "link.py"})),
        _tool_entry(6, ("write", {"path": "dir_link/sub.py"})),
        _tool_entry(7, ("write", {"path": "../outside.py"})),
        _tool_entry(8, ("write", {"path": str(outside)})),
    ]

    restored = restore_modified_files(lineage, ws, max_files=2)
    assert '<file path="b.py">' in restored
    assert '<file path="a.py">' in restored
    for skipped in ("missing.py", "bad.bin", "link.py", "dir_link", "outside.py"):
        assert skipped not in restored


def test_restore_omits_file_over_max_file_tokens(tmp_path: Path) -> None:
    (tmp_path / "small.py").write_text("ok\n", encoding="utf-8")
    (tmp_path / "big.py").write_text("word " * 200, encoding="utf-8")

    lineage = [
        _tool_entry(1, ("write", {"path": "small.py"})),
        _tool_entry(2, ("write", {"path": "big.py"})),
    ]

    restored = restore_modified_files(lineage, tmp_path, max_file_tokens=20)
    assert '<file path="big.py" omitted="too large; read it again if needed" />' in (
        restored
    )
    assert '<file path="small.py">\nok\n</file>' in restored


def test_restore_omits_file_over_remaining_total_tokens(tmp_path: Path) -> None:
    (tmp_path / "tiny.py").write_text("hi\n", encoding="utf-8")
    (tmp_path / "medium.py").write_text("abcd" * 20, encoding="utf-8")
    (tmp_path / "newest.py").write_text("abcd" * 15, encoding="utf-8")

    lineage = [
        _tool_entry(1, ("write", {"path": "tiny.py"})),
        _tool_entry(2, ("write", {"path": "medium.py"})),
        _tool_entry(3, ("write", {"path": "newest.py"})),
    ]

    restored = restore_modified_files(
        lineage,
        tmp_path,
        max_file_tokens=100,
        max_total_tokens=25,
    )
    assert '<file path="newest.py">\n' in restored
    assert (
        '<file path="medium.py" omitted="too large; read it again if needed" />'
        in restored
    )
    assert '<file path="tiny.py">\nhi\n</file>' in restored


def test_restore_resolves_symlinked_workspace(tmp_path: Path) -> None:
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    alias_ws = tmp_path / "alias_ws"
    alias_ws.symlink_to(real_ws)

    (real_ws / "a.py").write_text("hello\n", encoding="utf-8")

    lineage = [
        _tool_entry(1, ("write", {"path": "a.py"})),
        _tool_entry(2, ("edit", {"path": str(alias_ws / "a.py")})),
        _tool_entry(3, ("edit", {"path": str(real_ws / "a.py")})),
    ]

    restored = restore_modified_files(lineage, alias_ws)
    assert restored.count('<file path="a.py">') == 1
