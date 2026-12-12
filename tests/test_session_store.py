import json
from pathlib import Path

import pytest

import sake.session.store as session_store
from sake.agent.runtime import TapeEntryKind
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
    record = store.create(cwd=tmp_path, session_id="20260616-120000-abcd")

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
    record = store.create(cwd=tmp_path, session_id="truncated")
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
    record = store.create(cwd=tmp_path, session_id="mid-file")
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
    record = store.create(cwd=tmp_path, session_id="20260616-120000-abcd")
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
