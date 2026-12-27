import json
from pathlib import Path

import pytest

import sake.session.store as session_store
from sake.agent.runtime import TapeEntry, TapeEntryKind
from sake.session import FileTapeStore


def test_file_tape_store_creates_and_lists_sessions(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)

    record = store.create(
        cwd=tmp_path,
        profile="local",
        model="test-model",
        title="Chat",
        session_id="20260616-120000-abcd",
    )

    assert record.path.exists()
    listed = store.list()
    assert listed[0].id == "20260616-120000-abcd"
    assert listed[0].profile == "local"
    assert listed[0].model == "test-model"


def test_file_tape_write_through_and_load_preserves_entries(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="20260616-120000-abcd", title="Chat")

    first = record.tape.append_user("hello")
    second = record.tape.append_event("checkpoint", {"label": "start"})

    loaded = store.load(record.meta.id)

    assert [entry.id for entry in loaded.tape.entries] == [first.id, second.id]
    assert loaded.tape.entries[0].kind == TapeEntryKind.USER
    assert loaded.tape.entries[0].payload["content"] == "hello"
    assert loaded.tape.append_user("again").id == 3


def test_file_tape_rewrite_is_atomic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="atomic")
    original = record.path.read_text(encoding="utf-8")
    original_replace = session_store.os.replace
    record.meta.title = "Changed"

    def fail_replace(_src: object, _dst: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(session_store.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        record.tape.rewrite()

    tmp = record.path.with_suffix(".jsonl.tmp")
    assert record.path.read_text(encoding="utf-8") == original
    assert tmp.exists()

    monkeypatch.setattr(session_store.os, "replace", original_replace)
    record.tape.rewrite()

    assert not tmp.exists()
    assert "Changed" in record.path.read_text(encoding="utf-8")


def test_file_tape_load_skips_truncated_tail_and_keeps_corrupt_copy(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="truncated", title="Chat")
    first = record.tape.append_user("hello")
    second = record.tape.append_user("again")
    with record.path.open("a", encoding="utf-8") as handle:
        handle.write("{ not json")

    loaded = store.load(record.meta.id)

    assert [entry.id for entry in loaded.tape.entries] == [first.id, second.id]
    corrupt_path = record.path.with_suffix(".jsonl.corrupt")
    assert corrupt_path.exists()
    assert "{ not json" in corrupt_path.read_text(encoding="utf-8")


def test_file_tape_load_skips_corrupt_mid_file_line(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="mid-file", title="Chat")
    first = record.tape.append_user("first")
    record.tape.append_user("corrupt")
    third = record.tape.append_user("third")
    lines = record.path.read_text(encoding="utf-8").splitlines()
    lines[2] = "{ not json"
    record.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = store.load(record.meta.id)

    assert [entry.id for entry in loaded.tape.entries] == [first.id, third.id]
    assert loaded.tape.entries[1].parent_id == 2
    assert record.path.with_suffix(".jsonl.corrupt").exists()


def test_file_tape_load_rejects_corrupt_meta(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    path = tmp_path / "corrupt-meta.jsonl"
    path.write_text("{ not json\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        store.load("corrupt-meta")

    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)


def test_file_tape_loads_legacy_linear_entries(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    path = tmp_path / "legacy.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "kind": "SESSION_META",
                        "meta": {
                            "id": "legacy",
                            "title": "Legacy",
                            "cwd": str(tmp_path),
                        },
                    }
                ),
                json.dumps(
                    {
                        "kind": "TAPE_ENTRY",
                        "entry": {
                            "id": 1,
                            "kind": "user",
                            "payload": {"content": "hello"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "kind": "TAPE_ENTRY",
                        "entry": {
                            "id": 2,
                            "kind": "user",
                            "payload": {"content": "again"},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = store.load("legacy")

    assert [message.content for message in loaded.tape.provider_messages()] == [
        "hello",
        "again",
    ]
    assert loaded.tape.entries[1].parent_id == 1
    assert loaded.tape.append_user("new").parent_id == 2


def test_file_tape_preserves_unknown_future_entries_on_rewrite(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    path = tmp_path / "future.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "kind": "SESSION_META",
                        "meta": {
                            "id": "future",
                            "title": "Future",
                            "cwd": str(tmp_path),
                        },
                    }
                ),
                json.dumps(
                    {
                        "kind": "TAPE_ENTRY",
                        "entry": {
                            "id": 1,
                            "kind": "user",
                            "payload": {"content": "hello"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "kind": "TAPE_ENTRY",
                        "entry": {
                            "id": 2,
                            "kind": "future_custom",
                            "payload": {"opaque": True},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = store.load("future")
    loaded.tape.rewrite()

    assert loaded.tape.entries[1].kind == "future_custom"
    assert "future_custom" in path.read_text(encoding="utf-8")


def test_file_tape_truncate_after_appends_leaf_without_rewrite(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="20260616-120000-abcd", title="Chat")
    keep = record.tape.append_user("keep")
    drop = record.tape.append_user("drop")

    record.tape.truncate_after(keep.id)
    loaded = store.load(record.meta.id)

    assert [entry.id for entry in loaded.tape.entries[:2]] == [keep.id, drop.id]
    assert loaded.tape.entries[-1].kind == TapeEntryKind.LEAF
    assert loaded.tape.entries[-1].payload["target_id"] == keep.id
    assert loaded.tape.entries[-1].payload["surface_op"] == "rewind"
    assert [msg.content for msg in loaded.tape.provider_messages()] == ["keep"]
    assert not record.path.with_suffix(record.path.suffix + ".bak").exists()


def test_file_tape_store_list_limit_sorts_by_mtime_and_reads_only_top_n(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    store = FileTapeStore(tmp_path)
    records = [
        store.create(cwd=tmp_path, session_id=f"s-{i}", title=f"Session {i}")
        for i in range(6)
    ]
    internal_rec = store.create(
        cwd=tmp_path, session_id="s-internal", title="Worker", internal=True
    )
    corrupt_path = tmp_path / "s-corrupt.jsonl"
    corrupt_path.write_text("{bad json\n", encoding="utf-8")

    # mtimes: s-corrupt (107) > s-internal (106) > s-5 (105) > ... > s-0 (100)
    for idx, rec in enumerate(records):
        os.utime(rec.path, (100 + idx, 100 + idx))
    os.utime(internal_rec.path, (106, 106))
    os.utime(corrupt_path, (107, 107))

    read_calls: list[str] = []
    original_read = session_store._read_session_file

    def tracked_read(path: Path, *, entries: bool = True):
        read_calls.append(path.name)
        return original_read(path, entries=entries)

    monkeypatch.setattr(session_store, "_read_session_file", tracked_read)

    top3 = store.list(limit=3)
    assert [m.id for m in top3] == ["s-5", "s-4", "s-3"]
    # Read only s-corrupt, s-internal, s-5, s-4, s-3 — never touched s-0, s-1, s-2.
    assert set(read_calls) == {
        "s-corrupt.jsonl",
        "s-internal.jsonl",
        "s-5.jsonl",
        "s-4.jsonl",
        "s-3.jsonl",
    }

    assert store.list(limit=0) == []
    assert [m.id for m in store.list()] == ["s-5", "s-4", "s-3", "s-2", "s-1", "s-0"]
    assert [m.id for m in store.list(limit=2, include_internal=True)] == [
        "s-internal",
        "s-5",
    ]


def test_first_user_message_auto_titles_session(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="auto-title")

    record.tape.append_user("  研究这个是什么:\nhttps://example.com  里面的内容 ")

    assert record.meta.title == "研究这个是什么: https://example.com 里面的内容"
    assert store.load("auto-title").meta.title == record.meta.title
    assert store.list()[0].title == record.meta.title


def test_auto_title_truncates_long_first_message(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="long-title")

    record.tape.append_user("word " * 40)

    assert len(record.meta.title) <= 80
    assert record.meta.title.endswith("…")


def test_auto_title_never_overrides_explicit_title(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    custom = store.create(cwd=tmp_path, session_id="custom", title="Mine")
    renamed = store.create(cwd=tmp_path, session_id="renamed")
    renamed.tape.update_meta(title="Renamed")

    custom.tape.append_user("hello")
    renamed.tape.append_user("hello")

    assert custom.meta.title == "Mine"
    assert renamed.meta.title == "Renamed"
    assert store.load("renamed").meta.title == "Renamed"


def test_auto_title_skips_empty_and_non_text_first_user(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="skip-empty")

    record.tape.append(TapeEntryKind.USER, {"content": None})
    record.tape.append_user("   ")
    assert record.meta.title == "New session"

    record.tape.append_user("real title here")
    assert record.meta.title == "real title here"


def test_list_derives_title_for_legacy_untitled_session(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    path = tmp_path / "legacy-untitled.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "kind": "SESSION_META",
                        "meta": {
                            "id": "legacy-untitled",
                            "title": "New session",
                            "cwd": str(tmp_path),
                        },
                    }
                ),
                json.dumps(
                    {
                        "kind": "TAPE_ENTRY",
                        "entry": {
                            "id": 1,
                            "kind": "user",
                            "payload": {"content": "清理已经完成的分支和worktree"},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert store.list()[0].title == "清理已经完成的分支和worktree"

    loaded = store.load("legacy-untitled")
    loaded.tape.append_user("second message")

    assert loaded.meta.title == "清理已经完成的分支和worktree"
    assert store.load("legacy-untitled").meta.title == "清理已经完成的分支和worktree"


def test_empty_session_keeps_default_title(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    store.create(cwd=tmp_path, session_id="empty")

    assert store.list()[0].title == "New session"


def test_fork_of_untitled_session_is_retitled_from_copied_history(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path)
    seeded = TapeEntry(
        id=1, kind=TapeEntryKind.USER, payload={"content": "original question"}
    )
    record = store.create(
        cwd=tmp_path,
        session_id="fork-untitled",
        title="Fork of New session",
        entries=[seeded],
    )

    record.tape.append_user("follow up")

    assert record.meta.title == "Fork of original question"


def test_auto_title_strips_control_characters(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="controls")

    record.tape.append_user("fix \x1b[31mthe\x07 parser")

    assert "\x1b" not in record.meta.title
    assert "\x07" not in record.meta.title
    assert record.meta.title == "fix [31mthe parser"


def test_auto_title_rolls_back_when_rewrite_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="rollback")

    def failing_rewrite() -> None:
        raise OSError("disk full")

    monkeypatch.setattr(record.tape, "rewrite", failing_rewrite)
    with pytest.raises(OSError, match="disk full"):
        record.tape.append_user("first message")
    assert record.meta.title == "New session"

    monkeypatch.undo()
    record.tape.append_user("second message")

    assert record.meta.title == "first message"


def test_list_scan_tolerates_malformed_user_like_lines(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    path = tmp_path / "malformed.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "kind": "SESSION_META",
                        "meta": {
                            "id": "malformed",
                            "title": "New session",
                            "cwd": str(tmp_path),
                        },
                    }
                ),
                json.dumps({"kind": "user"}),
                json.dumps({"kind": "TAPE_ENTRY", "entry": {"kind": "user"}}),
                json.dumps({"kind": "TAPE_ENTRY", "meta_update": True}),
                json.dumps(
                    {
                        "kind": "TAPE_ENTRY",
                        "entry": {
                            "id": 1,
                            "kind": "user",
                            "payload": {"content": "derived despite junk"},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert store.list()[0].title == "derived despite junk"


def test_session_index_derives_title_for_legacy_untitled_tape(tmp_path: Path) -> None:
    from sake.session.index import _parse_session_file

    def write_tape(path: Path, session_id: str, title: str) -> None:
        path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "kind": "SESSION_META",
                            "meta": {
                                "id": session_id,
                                "title": title,
                                "cwd": str(tmp_path),
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "kind": "TAPE_ENTRY",
                            "entry": {
                                "id": 1,
                                "kind": "user",
                                "payload": {"content": "index derived title"},
                            },
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    write_tape(tmp_path / "legacy.jsonl", "legacy", "New session")
    write_tape(tmp_path / "custom.jsonl", "custom", "Explicit")

    legacy = _parse_session_file(tmp_path / "legacy.jsonl")
    custom = _parse_session_file(tmp_path / "custom.jsonl")

    assert legacy is not None and legacy["sessions"][0][1] == "index derived title"
    assert custom is not None and custom["sessions"][0][1] == "Explicit"
