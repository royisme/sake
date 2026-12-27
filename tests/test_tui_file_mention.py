"""Tests for @ file-mention indexing, security filtering, and TUI completion."""

from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path

import pytest

from sake.app.build import build_app_runtime
from sake.app.permission_mode import PermissionMode
from sake.app.tui import SakeApp, file_index
from sake.app.tui.attachments import AttachmentBar
from sake.app.tui.file_complete import (
    FileMentionAutocomplete,
    collect_workspace_files,
    extract_at_mention,
    filter_workspace_files,
    format_at_token,
    is_sensitive_path,
    truncate_middle_path,
)
from sake.app.tui.slash_complete import SlashAutocomplete
from sake.app.tui.views import DockView
from sake.capability.prompts import SYSTEM_PROMPT
from sake.session import FileTapeStore


def _make_png(width: int = 2, height: int = 2) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    return b"\x89PNG\r\n\x1a\n" + ihdr + iend


def _make_app(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SAKE_ATTACHMENTS_DIR", str(tmp_path / "attachments"))
    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
    )
    return SakeApp(runtime=runtime, workspace=workspace, trusted=True)


def test_system_prompt_documents_at_path_convention() -> None:
    assert "@path" in SYSTEM_PROMPT


def test_extract_at_mention_boundaries() -> None:
    assert extract_at_mention("") is None
    assert extract_at_mention("user@example.com") is None
    assert extract_at_mention("mail user@example.com ") is None

    m1 = extract_at_mention("@")
    assert m1 is not None and m1.start_col == 0 and m1.query == ""

    m2 = extract_at_mention("check @src/app")
    assert m2 is not None and m2.start_col == 6 and m2.query == "src/app"

    m3 = extract_at_mention('open @"docs/my file')
    assert m3 is not None and m3.quoted and m3.query == "docs/my file"

    assert extract_at_mention('open @"docs/my file.md" ') is None

    escaped = extract_at_mention(r'open @"a \"b\" c')
    assert escaped is not None and escaped.start_col == 5
    assert escaped.query == 'a "b" c'


def test_collect_workspace_files_filters_sensitive_ignored_and_symlinks(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("leak", encoding="utf-8")

    (ws / "src").mkdir()
    (ws / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (ws / "README.md").write_text("# hi\n", encoding="utf-8")
    (ws / ".env").write_text("KEY=1\n", encoding="utf-8")
    (ws / ".env.local").write_text("KEY=2\n", encoding="utf-8")
    (ws / "private.pem").write_text("pem\n", encoding="utf-8")
    (ws / "tls.key").write_text("key\n", encoding="utf-8")
    (ws / "aws_credentials.json").write_text("{}\n", encoding="utf-8")
    (ws / "auth.json").write_text("{}\n", encoding="utf-8")
    (ws / "trust.json").write_text("{}\n", encoding="utf-8")
    (ws / ".ssh").mkdir()
    (ws / ".ssh" / "id_rsa").write_text("ssh\n", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "HEAD").write_text("ref\n", encoding="utf-8")
    (ws / "node_modules").mkdir()
    (ws / "node_modules" / "pkg.js").write_text("js\n", encoding="utf-8")
    os.symlink(outside / "secret.txt", ws / "escape_file.txt")
    os.symlink(outside, ws / "escape_dir")
    os.symlink(ws / ".env", ws / "safe.txt")

    files = collect_workspace_files(ws, use_cache=False)
    assert files == ["README.md", "src/main.py"]
    assert "safe.txt" not in files
    assert is_sensitive_path((".env.prod",)) is True
    assert is_sensitive_path((".envrc",)) is True
    assert is_sensitive_path((".env-prod",)) is True
    assert format_at_token("docs/my note.md") == '@"docs/my note.md" '
    assert format_at_token("src/main.py") == "@src/main.py "


def test_collect_workspace_files_caps_visits_and_keeps_shallow_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a_logs").mkdir()
    for i in range(50):
        (tmp_path / "a_logs" / f"{i}.txt").write_text("", encoding="utf-8")
    (tmp_path / "top.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(file_index, "_MAX_VISITED", 10)

    files = collect_workspace_files(tmp_path, use_cache=False)
    assert files[0] == "top.py"
    assert len(files) <= 10


@pytest.mark.asyncio
async def test_at_mention_rechecks_an_image_swapped_for_an_outside_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (tmp_path / "outside.png").write_bytes(_make_png())
    (ws / "diagram.png").write_bytes(_make_png())

    app = _make_app(ws, tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        bar = pilot.app.query_one("#attachment-bar", AttachmentBar)
        await pilot.press(*"see @diag")
        await pilot.pause()
        (ws / "diagram.png").unlink()
        os.symlink(tmp_path / "outside.png", ws / "diagram.png")

        await pilot.press("enter")
        await pilot.pause()
        assert not bar.has_attachments()


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["@", "/"])
async def test_shift_tab_moves_up_in_a_dropdown_and_keeps_the_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trigger: str
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (ws / name).write_text("", encoding="utf-8")

    app = _make_app(ws, tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        dropdown = dock.file_complete if trigger == "@" else dock.slash_complete
        await pilot.press(trigger)
        await pilot.pause()
        start = dropdown.highlighted
        await pilot.press("down")
        await pilot.pause()
        assert dropdown.highlighted != start
        await pilot.press("shift+tab")
        await pilot.pause()

        assert dropdown.display
        assert dropdown.highlighted == start
        assert dock.composer.has_focus
        assert app.runtime.permission_mode is PermissionMode.AUTO


def test_filter_and_truncate_middle_path_for_narrow_screens() -> None:
    paths = [f"pkg/sub/file_{i}.py" for i in range(25)]
    hits = filter_workspace_files(paths, "file_", limit=20)
    assert len(hits) == 20

    short = truncate_middle_path("src/sake/app/tui/file_complete.py", 24)
    assert len(short) <= 24
    assert short.startswith("…/")
    assert short.endswith("file_complete.py")


@pytest.mark.asyncio
async def test_at_mention_completes_regular_and_spaced_paths_without_submitting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "docs").mkdir()
    (ws / "docs" / "my note.md").write_text("note\n", encoding="utf-8")

    app = _make_app(ws, tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        fc = dock.query_one("#file-complete", FileMentionAutocomplete)
        submitted: list[str] = []
        app.controller.submit_text = lambda text, **kw: submitted.append(text)  # type: ignore[method-assign]

        await pilot.press("r", "e", "a", "d", "space", "@", "a", "p", "p")
        await pilot.pause()
        assert fc.display
        assert fc.selected_path == "src/app.py"

        await pilot.press("tab")
        await pilot.pause()
        assert not fc.display
        assert dock.composer.text == "read @src/app.py "
        assert dock.composer.cursor_location == (0, len("read @src/app.py "))
        assert submitted == []

        await pilot.press("@", '"', "m", "y", "space", "n", "o", "t", "e")
        await pilot.pause()
        assert fc.display
        assert fc.selected_path == "docs/my note.md"

        await pilot.press("enter")
        await pilot.pause()
        assert not fc.display
        assert dock.composer.text == 'read @src/app.py @"docs/my note.md" '
        assert submitted == []


@pytest.mark.asyncio
async def test_at_mention_email_no_trigger_slash_mutex_and_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "alpha.py").write_text("a = 1\n", encoding="utf-8")

    app = _make_app(ws, tmp_path, monkeypatch)
    async with app.run_test(size=(40, 24)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        fc = dock.query_one("#file-complete", FileMentionAutocomplete)
        sc = dock.query_one("#slash-complete", SlashAutocomplete)

        await pilot.press(*"user@alpha")
        await pilot.pause()
        assert not fc.display

        dock.composer.text = ""
        await pilot.press(*"/help")
        await pilot.pause()
        assert sc.display
        assert not fc.display

        await pilot.press("space", "@", "a", "l")
        await pilot.pause()
        assert not sc.display
        assert fc.display

        await pilot.press("escape")
        await pilot.pause()
        assert not fc.display
        assert dock.composer.text == "/help @al"


@pytest.mark.asyncio
async def test_at_mention_image_routes_to_attachment_bar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "diagram.png").write_bytes(_make_png())

    app = _make_app(ws, tmp_path, monkeypatch)
    async with app.run_test(size=(100, 32)) as pilot:
        dock = pilot.app.query_one("#dock", DockView)
        fc = dock.query_one("#file-complete", FileMentionAutocomplete)
        bar = dock.query_one("#attachment-bar", AttachmentBar)

        await pilot.press(*"see @diag")
        await pilot.pause()
        assert fc.display
        assert fc.selected_path == "diagram.png"

        await pilot.press("enter")
        await pilot.pause()
        assert not fc.display
        assert dock.composer.text == "see "
        assert bar.has_attachments()
        assert bar.attachments[0].display_name == "diagram.png"
