"""Tests for structured redacted diff generation in write/edit tools."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from sake.agent.runtime.surface import project_provider_messages
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.tools.types import ToolResult
from sake.capability.tools.diff import (
    MAX_DIFF_BYTES,
    MAX_DIFF_LINE_CHARS,
    MAX_DIFF_LINES,
    build_file_diff,
)
from sake.capability.tools.io import edit_tool, write_tool
from sake.capability.tools.schemas import EditInput, WriteInput
from sake.provider.types import ChatCompletionMessageToolCall, Function, Message, Role
from sake.redact import REDACTED


@pytest.mark.asyncio
async def test_write_tool_emits_new_file_diff(tmp_path: Path) -> None:
    path = tmp_path / "hello.py"
    out = await write_tool(WriteInput(path=str(path), content="a = 1\nb = 2\n"))

    assert out.content == f"wrote {path}"
    diff = out.metadata["diff"]
    assert diff["path"] == str(path)
    assert diff["is_new_file"] is True
    assert diff["added"] == 2
    assert diff["removed"] == 0
    assert diff["truncated"] is False
    assert diff["omitted_lines"] == 0
    assert diff["hunks"] == [
        {
            "old_start": 0,
            "old_count": 0,
            "new_start": 1,
            "new_count": 2,
            "lines": [["+", "a = 1"], ["+", "b = 2"]],
        }
    ]


@pytest.mark.asyncio
async def test_write_tool_empty_new_file_has_no_hunks(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    out = await write_tool(WriteInput(path=str(path), content=""))

    diff = out.metadata["diff"]
    assert diff["is_new_file"] is True
    assert diff["added"] == 0
    assert diff["removed"] == 0
    assert diff["truncated"] is False
    assert diff["hunks"] == []


@pytest.mark.asyncio
async def test_edit_tool_single_replace_diff(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("one\ntwo\nthree\n", encoding="utf-8")

    out = await edit_tool(EditInput(path=str(path), old="two", new="TWO"))

    assert out.content == f"edited {path}"
    diff = out.metadata["diff"]
    assert diff["is_new_file"] is False
    assert diff["added"] == 1
    assert diff["removed"] == 1
    assert diff["truncated"] is False
    assert diff["omitted_lines"] == 0
    assert diff["hunks"] == [
        {
            "old_start": 1,
            "old_count": 3,
            "new_start": 1,
            "new_count": 3,
            "lines": [
                [" ", "one"],
                ["-", "two"],
                ["+", "TWO"],
                [" ", "three"],
            ],
        }
    ]


@pytest.mark.asyncio
async def test_edit_tool_multi_hunk_patch_diff(tmp_path: Path) -> None:
    path = tmp_path / "multi.txt"
    lines = [f"line {i}" for i in range(1, 21)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    patch = (
        "@@ -1,3 +1,3 @@\n"
        " line 1\n"
        "-line 2\n"
        "+line 2 updated\n"
        " line 3\n"
        "@@ -18,3 +18,3 @@\n"
        " line 18\n"
        "-line 19\n"
        "+line 19 updated\n"
        " line 20\n"
    )

    out = await edit_tool(EditInput(path=str(path), patch=patch))

    diff = out.metadata["diff"]
    assert diff["is_new_file"] is False
    assert diff["added"] == 2
    assert diff["removed"] == 2
    assert diff["truncated"] is False
    assert len(diff["hunks"]) == 2
    assert diff["hunks"][0]["old_start"] == 1
    assert diff["hunks"][1]["old_start"] == 16
    assert ["-", "line 2"] in diff["hunks"][0]["lines"]
    assert ["+", "line 2 updated"] in diff["hunks"][0]["lines"]
    assert ["-", "line 19"] in diff["hunks"][1]["lines"]
    assert ["+", "line 19 updated"] in diff["hunks"][1]["lines"]


def test_build_file_diff_truncates_at_max_lines_and_keeps_full_counts() -> None:
    after = "\n".join(f"line {i}" for i in range(MAX_DIFF_LINES + 50)) + "\n"
    diff = build_file_diff("big.txt", before=None, after=after)

    assert diff["added"] == MAX_DIFF_LINES + 50
    assert diff["removed"] == 0
    assert diff["truncated"] is True
    assert diff["omitted_lines"] == 50
    kept = sum(len(h["lines"]) for h in diff["hunks"])
    assert kept == MAX_DIFF_LINES
    assert diff["hunks"][0]["new_count"] == MAX_DIFF_LINES


def test_build_file_diff_truncates_at_max_utf8_bytes() -> None:
    chunk = "x" * 1024
    line_count = 80
    after = "\n".join(f"{i:02d}:{chunk}" for i in range(line_count)) + "\n"
    diff = build_file_diff("wide.txt", before=None, after=after)

    assert diff["added"] == line_count
    assert diff["removed"] == 0
    assert diff["truncated"] is True
    assert diff["omitted_lines"] > 0
    kept_lines = [line for h in diff["hunks"] for line in h["lines"]]
    assert len(kept_lines) < line_count
    total_bytes = sum(len(f"{m}{t}\n".encode()) for m, t in kept_lines)
    assert total_bytes <= MAX_DIFF_BYTES


def test_build_file_diff_clips_an_oversized_line_instead_of_dropping_it() -> None:
    diff = build_file_diff("min.js", before=None, after="x" * (MAX_DIFF_BYTES * 2))

    [[marker, text]] = diff["hunks"][0]["lines"]
    assert marker == "+"
    assert len(text) == MAX_DIFF_LINE_CHARS
    assert text.endswith("…")


def test_build_file_diff_survives_lone_surrogates() -> None:
    diff = build_file_diff("s.txt", before=None, after="bad \udcff byte\n")
    assert diff["added"] == 1


def _pem(body: list[str], *, end: bool = True) -> str:
    lines = ["-----BEGIN RSA PRIVATE KEY-----", *body]
    return "\n".join([*lines, "-----END RSA PRIVATE KEY-----"] if end else lines)


def test_build_file_diff_masks_private_key_bodies_and_keeps_the_rest() -> None:
    before = f"name = 1\n{_pem(['MIIEoldKEYbody', 'c2Vjb25k'])}\ntail = 1\n"
    after = f"name = 1\n{_pem(['MIIEnewKEYbody', 'c2Vjb25k'])}\ntail = 2\n"
    diff = build_file_diff("k.py", before=before, after=after)

    blob = json.dumps(diff)
    assert "KEYbody" not in blob
    assert "c2Vjb25k" not in blob
    assert diff["added"] == diff["removed"] == 2
    assert ["+", REDACTED] in diff["hunks"][0]["lines"]
    assert ["+", "tail = 2"] in diff["hunks"][0]["lines"]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", " \n"])
def test_build_file_diff_masks_a_private_key_without_its_end_marker(
    newline: str,
) -> None:
    key = _pem(["MIIEtruncatedBody", "c2Vjb25k"], end=False)
    after = (f"{key}\n\nDEBUG = True\nport = 8080\n").replace("\n", newline)
    blob = json.dumps(build_file_diff("k.txt", before=None, after=after))
    assert "truncatedBody" not in blob
    assert "c2Vjb25k" not in blob
    assert "DEBUG = True" in blob
    assert "port = 8080" in blob


@pytest.mark.parametrize(
    "row",
    ["MIIEaaaa bbbbcccc", "MIIEaaaa\tbbbbcccc", '  "MIIEaaaabbbb\\n" +', "MIIE+/a="],
)
def test_build_file_diff_masks_wrapped_rows_of_an_unfinished_key(row: str) -> None:
    after = _pem([row, "c2Vjb25k"], end=False) + "\nDEBUG = True\n"
    blob = json.dumps(build_file_diff("k.txt", before=None, after=after))
    assert "MIIE" not in blob
    assert "c2Vjb25k" not in blob
    assert "DEBUG = True" in blob


@pytest.mark.parametrize("prefix", ["", "b", "rb"])
def test_build_file_diff_masks_a_quoted_unfinished_encrypted_key(prefix: str) -> None:
    rows = [
        "-----BEGIN RSA PRIVATE KEY-----",
        "Proc-Type: 4,ENCRYPTED",
        "DEK-Info: AES-256-CBC,00FF",
        "",
        "MIIEencryptedBody",
    ]
    after = "KEY = (\n" + "\n".join(f'    {prefix}"{row}\\n"' for row in rows) + "\n)\n"
    blob = json.dumps(build_file_diff("k.py", before=None, after=after))
    assert "MIIE" not in blob


def test_build_file_diff_scans_a_malformed_key_row_in_linear_time() -> None:
    after = _pem(["+" * 200_000 + "!"], end=False)
    started = time.perf_counter()
    build_file_diff("k.txt", before=None, after=after)
    assert time.perf_counter() - started < 2


def test_build_file_diff_masks_unchanged_body_when_only_the_header_is_added() -> None:
    after = _pem(["MIIEbodyLine", "c2Vjb25k"])
    before = after.split("\n", 1)[1]
    blob = json.dumps(build_file_diff("k.txt", before=before, after=after))
    assert "bodyLine" not in blob
    assert "c2Vjb25k" not in blob


def test_build_file_diff_stops_an_unfinished_key_at_the_next_complete_one() -> None:
    unfinished = _pem(["MIIEfirst"], end=False)
    after = f"{unfinished}\nname = 'keep'\n{_pem(['MIIEsecond'])}\n"
    blob = json.dumps(build_file_diff("k.txt", before=None, after=after))
    assert "MIIE" not in blob
    assert "name = 'keep'" in blob


@pytest.mark.asyncio
async def test_write_and_edit_redact_secrets_in_metadata_without_altering_disk(
    tmp_path: Path,
) -> None:
    secret_key = "sk-ant-api03-secretvalue1234567890"
    aws_key = "AKIA1234567890ABCDEF"
    path = tmp_path / "secrets.env"

    write_out = await write_tool(
        WriteInput(path=str(path), content=f"OPENAI_KEY={secret_key}\n")
    )
    assert path.read_text(encoding="utf-8") == f"OPENAI_KEY={secret_key}\n"
    write_blob = json.dumps(write_out.metadata["diff"])
    assert secret_key not in write_blob
    assert REDACTED in write_blob

    edit_out = await edit_tool(
        EditInput(
            path=str(path),
            old=f"OPENAI_KEY={secret_key}",
            new=f"AWS_KEY={aws_key}",
        )
    )
    assert path.read_text(encoding="utf-8") == f"AWS_KEY={aws_key}\n"
    edit_blob = json.dumps(edit_out.metadata["diff"])
    assert secret_key not in edit_blob
    assert aws_key not in edit_blob
    assert REDACTED in edit_blob


@pytest.mark.asyncio
async def test_surface_projection_carries_zero_diff_tokens(tmp_path: Path) -> None:
    path = tmp_path / "code.py"
    large_body = "\n".join(f"val_{i} = {i}" for i in range(40)) + "\n"
    out = await write_tool(WriteInput(path=str(path), content=large_body))

    tape = InMemoryTape()
    tape.append_user("create code.py")
    assistant_msg = Message(
        role=Role.ASSISTANT,
        content="",
        tool_calls=[
            ChatCompletionMessageToolCall(
                id="call_1",
                type="function",
                function=Function(
                    name="write",
                    arguments=json.dumps({"path": str(path), "content": large_body}),
                ),
            )
        ],
    )
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": assistant_msg.model_dump(mode="json", exclude_none=True)},
    )
    tape.append_tool_result(
        ToolResult(
            tool_call_id="call_1",
            tool_name="write",
            status="ok",
            content=out.content,
            metadata=out.metadata,
        )
    )

    projected = project_provider_messages(tape.entries, tape.active_leaf_id)
    tool_msgs = [m for m in projected if m.role is Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == f"wrote {path}"
    assert "val_0" not in (tool_msgs[0].content or "")
    assert "hunks" not in (tool_msgs[0].content or "")
