from __future__ import annotations

import asyncio
import base64
import json
import shutil
import struct
import sys
import zlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from textual import events

from sake.app.build import build_app_runtime
from sake.app.tui import MessageView, SakeApp
from sake.app.tui import clipboard as tui_clipboard
from sake.app.tui.attachments import AttachmentChip
from sake.app.tui.live_sessions import replay_session
from sake.app.tui.views import DockView
from sake.app.tui.widgets import AssistantMessageView
from sake.provider.media import store_image_bytes
from sake.provider.types import (
    Choice,
    CompletionResponse,
    FinishReason,
    ImageAttachment,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


@pytest.fixture(autouse=True)
def _isolate_sake_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAKE_ATTACHMENTS_DIR", str(tmp_path / "attachments"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))


def _make_png(width: int = 4, height: int = 2) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    return b"\x89PNG\r\n\x1a\n" + ihdr + iend


class _FakeProc:
    def __init__(
        self,
        *,
        returncode: int = 0,
        stdout: bytes = b"",
        hang: bool = False,
    ) -> None:
        self.returncode = returncode
        self._stdout = stdout
        self._hang = hang
        self.killed = False
        self.waited = False

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._hang:
            await asyncio.sleep(10)
        return self._stdout, b""

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        self.waited = True
        return -9


class _FakeProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        self.responses = list(responses)
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return self.responses.pop(0)

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        resp = self.responses.pop(0)
        text = resp.choices[0].message.content or ""
        if text:
            yield StreamEvent(type="text", delta=text)
        yield StreamEvent(type="done", response=resp)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _response(content: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            )
        ]
    )


def _build_app(
    tmp_path: Path,
    *,
    responses: list[CompletionResponse] | None = None,
    model: str | None = "gpt-4o",
) -> SakeApp:
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=_FakeProvider(responses or [_response("done")]),
    )
    runtime.model = model
    return SakeApp(runtime=runtime)


def _messages(app: SakeApp) -> str:
    views = [*app.query(MessageView), *app.query(AssistantMessageView)]
    return "\n".join(view.text for view in views)


def _capture_notifications(
    app: SakeApp,
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str]]:
    notes: list[tuple[str, str]] = []
    original = app.notify

    def spy(message: str, **kwargs: Any) -> None:
        notes.append((message, str(kwargs.get("severity", "information"))))
        original(message, **kwargs)

    monkeypatch.setattr(app, "notify", spy)
    return notes


def test_extract_pasted_file_paths_single_png(tmp_path: Path) -> None:
    img = tmp_path / "shot.png"
    img.write_bytes(_make_png())
    assert tui_clipboard.extract_pasted_file_paths(str(img)) == ([img], [])


def test_extract_pasted_file_paths_quoted_and_escaped_spaces(tmp_path: Path) -> None:
    img = tmp_path / "my screen shot.png"
    img.write_bytes(_make_png())
    quoted = f"'{img}'"
    escaped = str(img).replace(" ", "\\ ")
    assert tui_clipboard.extract_pasted_file_paths(quoted) == ([img], [])
    assert tui_clipboard.extract_pasted_file_paths(escaped) == ([img], [])


def test_extract_pasted_file_paths_file_uri_with_encoded_space(
    tmp_path: Path,
) -> None:
    img = tmp_path / "my shot.png"
    img.write_bytes(_make_png())
    uri = img.as_uri()
    assert "%20" in uri
    assert tui_clipboard.extract_pasted_file_paths(uri) == ([img], [])


def test_extract_pasted_file_paths_multiline_multiple_images(tmp_path: Path) -> None:
    img1 = tmp_path / "one.png"
    img2 = tmp_path / "two space.png"
    img3 = tmp_path / "three space.jpg"
    for p in (img1, img2, img3):
        p.write_bytes(_make_png())
    pasted = f"{img1}\n'{img2}'\n{img3.as_uri()}"
    assert tui_clipboard.extract_pasted_file_paths(pasted) == ([img1, img2, img3], [])


def test_extract_pasted_file_paths_mixed_image_and_other_files(
    tmp_path: Path,
) -> None:
    img1 = tmp_path / "one.png"
    img1.write_bytes(_make_png())
    img2 = tmp_path / "two.png"
    img2.write_bytes(_make_png())
    py_file = tmp_path / "script.py"
    py_file.write_text("print(1)\n", encoding="utf-8")
    notes = tmp_path / "my notes.txt"
    notes.write_text("hi\n", encoding="utf-8")
    pasted = f"{img1}\n{py_file}\n{img2}\n{notes}"
    assert tui_clipboard.extract_pasted_file_paths(pasted) == (
        [img1, img2],
        [py_file, notes],
    )


def test_extract_pasted_file_paths_only_non_images(tmp_path: Path) -> None:
    py_file = tmp_path / "script.py"
    py_file.write_text("print(1)\n", encoding="utf-8")
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hi\n", encoding="utf-8")
    pasted = f"'{py_file}' {txt_file}"
    assert tui_clipboard.extract_pasted_file_paths(pasted) == ([], [py_file, txt_file])


def test_extract_pasted_file_paths_rejects_non_path_text_and_missing(
    tmp_path: Path,
) -> None:
    img = tmp_path / "valid.png"
    img.write_bytes(_make_png())
    py_file = tmp_path / "script.py"
    py_file.write_text("print(1)\n", encoding="utf-8")
    missing = tmp_path / "missing.png"

    for sample in (
        "",
        "   ",
        "hello world",
        f"{img} hello",
        f"{img}\nhello",
        f"{py_file} hello",
        str(missing),
        f"{img}\n{missing}",
        f"{img} {tmp_path}",
    ):
        assert tui_clipboard.extract_pasted_file_paths(sample) == ([], [])


@pytest.mark.asyncio
async def test_read_clipboard_image_macos_pngpaste_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = _make_png()
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/opt/bin/pngpaste" if name == "pngpaste" else None,
    )

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        calls.append(args)
        return _FakeProc(returncode=0, stdout=png)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    result = await tui_clipboard.read_clipboard_image()
    assert result == (png, "image/png", "clipboard.png")
    assert calls == [("pngpaste", "-")]


@pytest.mark.asyncio
async def test_read_clipboard_image_macos_osascript_bytes_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = _make_png()
    payload = json.dumps(
        {
            "kind": "bytes",
            "media_type": "image/png",
            "b64": base64.b64encode(png).decode("ascii"),
        }
    ).encode("utf-8")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        if args[0] == "pngpaste":
            return _FakeProc(returncode=1, stdout=b"")
        return _FakeProc(returncode=0, stdout=payload)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    result = await tui_clipboard.read_clipboard_image()
    assert result == (png, "image/png", "clipboard.png")


@pytest.mark.asyncio
async def test_read_clipboard_image_macos_osascript_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = _make_png()
    img = tmp_path / "finder-copy.png"
    img.write_bytes(png)
    payload = json.dumps({"kind": "path", "path": str(img)}).encode("utf-8")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/osascript" if name == "osascript" else None,
    )

    async def fake_exec(*_args: str, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(returncode=0, stdout=payload)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    result = await tui_clipboard.read_clipboard_image()
    assert result == (png, "image/png", "finder-copy.png")


@pytest.mark.asyncio
async def test_read_clipboard_image_macos_no_image_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    async def fake_exec(*_args: str, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(returncode=1, stdout=b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    assert await tui_clipboard.read_clipboard_image() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["wl-paste", "xclip"])
async def test_read_clipboard_image_linux_success_and_empty(
    tool: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = _make_png()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        shutil, "which", lambda name: f"/usr/bin/{name}" if name == tool else None
    )

    async def fake_exec_ok(*_args: str, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(returncode=0, stdout=png)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_ok)
    assert await tui_clipboard.read_clipboard_image() == (
        png,
        "image/png",
        "clipboard.png",
    )

    async def fake_exec_empty(*_args: str, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(returncode=1, stdout=b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_empty)
    assert await tui_clipboard.read_clipboard_image() is None


@pytest.mark.asyncio
async def test_read_clipboard_image_windows_powershell_success_and_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = _make_png()
    encoded = base64.b64encode(png)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "C:/powershell.exe" if name == "powershell" else None,
    )

    async def fake_exec_ok(*_args: str, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(returncode=0, stdout=encoded)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_ok)
    assert await tui_clipboard.read_clipboard_image() == (
        png,
        "image/png",
        "clipboard.png",
    )

    async def fake_exec_empty(*_args: str, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(returncode=0, stdout=b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_empty)
    assert await tui_clipboard.read_clipboard_image() is None


@pytest.mark.asyncio
async def test_read_clipboard_image_timeout_kills_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = _FakeProc(hang=True)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(tui_clipboard, "_CLIPBOARD_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/opt/bin/pngpaste" if name == "pngpaste" else None,
    )

    async def fake_exec(*_args: str, **_kwargs: Any) -> _FakeProc:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    assert await tui_clipboard.read_clipboard_image() is None
    assert proc.killed is True
    assert proc.waited is True


@pytest.mark.asyncio
async def test_read_clipboard_text_returns_decoded_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/pbpaste" if name == "pbpaste" else None
    )

    async def fake_exec(*_args: str, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(returncode=0, stdout=b"clipboard text")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    assert await tui_clipboard.read_clipboard_text() == "clipboard text"


@pytest.mark.asyncio
async def test_ctrl_v_image_attaches_and_submits_image_only_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = _make_png(8, 6)
    app = _build_app(tmp_path, responses=[_response("seen")], model="gpt-4o")
    assert app.runtime is not None

    submitted: list[tuple[str, tuple[ImageAttachment, ...]]] = []
    orig_submit = app.runtime.submit_user

    async def spy_submit(
        text: str,
        *,
        images: list[ImageAttachment] | tuple[ImageAttachment, ...] | None = None,
    ) -> Any:
        submitted.append((text, tuple(images or ())))
        return await orig_submit(text, images=images)

    monkeypatch.setattr(app.runtime, "submit_user", spy_submit)

    async def fake_clip_image() -> tuple[bytes, str, str | None]:
        return (png, "image/png", "clip.png")

    monkeypatch.setattr("sake.app.tui.views.dock.read_clipboard_image", fake_clip_image)

    async with app.run_test() as pilot:
        await pilot.pause()
        dock = pilot.app.query_one(DockView)
        dock.composer.focus()

        await pilot.press("ctrl+v")
        await pilot.pause()
        await pilot.pause()

        assert dock.attachment_bar.has_attachments() is True
        assert str(dock.attachment_bar.styles.display) == "block"
        assert dock.composer.text == ""

        await pilot.press("enter")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert len(submitted) == 1
        assert submitted[0][0] == ""
        assert len(submitted[0][1]) == 1
        assert submitted[0][1][0].display_name == "clip.png"
        assert dock.attachment_bar.has_attachments() is False
        transcript_text = _messages(pilot.app)
        assert "[Image #1: clip.png (8x6," in transcript_text
        assert "seen" in transcript_text


@pytest.mark.asyncio
async def test_ctrl_v_text_paths_and_empty_clipboard_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = tmp_path / "pasted.png"
    img.write_bytes(_make_png())
    app = _build_app(tmp_path, model="gpt-4o")
    notes = _capture_notifications(app, monkeypatch)

    clip_texts: list[str | None] = ["hello world", str(img), None]

    async def no_image() -> None:
        return None

    async def next_text() -> str | None:
        return clip_texts.pop(0)

    monkeypatch.setattr("sake.app.tui.views.dock.read_clipboard_image", no_image)
    monkeypatch.setattr("sake.app.tui.views.dock.read_clipboard_text", next_text)

    async with app.run_test() as pilot:
        await pilot.pause()
        dock = pilot.app.query_one(DockView)
        dock.composer.focus()

        await pilot.press("ctrl+v")
        await pilot.pause()
        assert dock.composer.text == "hello world"
        assert dock.attachment_bar.has_attachments() is False

        await pilot.press("ctrl+v")
        await pilot.pause()
        await pilot.pause()
        assert dock.attachment_bar.has_attachments() is True
        assert dock.attachment_bar.attachments[0].display_name == "pasted.png"
        assert dock.composer.text == "hello world"

        await pilot.press("ctrl+v")
        await pilot.pause()
        assert any("Clipboard is empty." in msg for msg, _ in notes)


@pytest.mark.asyncio
async def test_paste_event_intercepts_image_paths_and_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = tmp_path / "dragged.png"
    img.write_bytes(_make_png())
    app = _build_app(tmp_path, model="gpt-4o")
    notes = _capture_notifications(app, monkeypatch)

    read_text_calls = 0

    async def no_image() -> None:
        return None

    async def unexpected_read_text() -> str:
        nonlocal read_text_calls
        read_text_calls += 1
        return "should not read"

    monkeypatch.setattr("sake.app.tui.views.dock.read_clipboard_image", no_image)
    monkeypatch.setattr(
        "sake.app.tui.views.dock.read_clipboard_text", unexpected_read_text
    )

    async with app.run_test() as pilot:
        await pilot.pause()
        dock = pilot.app.query_one(DockView)
        dock.composer.focus()

        pilot.app.post_message(events.Paste(str(img)))
        await pilot.pause()
        await pilot.pause()
        assert dock.attachment_bar.has_attachments() is True
        assert dock.attachment_bar.attachments[0].display_name == "dragged.png"
        assert dock.composer.text == ""

        pilot.app.post_message(events.Paste(""))
        await pilot.pause()
        assert read_text_calls == 0
        assert any("Clipboard has no supported image" in msg for msg, _ in notes)


@pytest.mark.asyncio
async def test_paste_event_plain_text_inserts_once(
    tmp_path: Path,
) -> None:
    app = _build_app(tmp_path, model="gpt-4o")

    async with app.run_test() as pilot:
        await pilot.pause()
        dock = pilot.app.query_one(DockView)
        dock.composer.focus()

        pilot.app.post_message(events.Paste("plain text"))
        await pilot.pause()
        assert dock.composer.text == "plain text"


@pytest.mark.asyncio
async def test_paste_event_mixed_and_only_non_images(
    tmp_path: Path,
) -> None:
    img = tmp_path / "dragged.png"
    img.write_bytes(_make_png())
    py_file = tmp_path / "script.py"
    py_file.write_text("print(1)\n", encoding="utf-8")
    txt_file = tmp_path / "my notes.txt"
    txt_file.write_text("hi\n", encoding="utf-8")
    app = _build_app(tmp_path, model="gpt-4o")

    async with app.run_test() as pilot:
        await pilot.pause()
        dock = pilot.app.query_one(DockView)
        dock.composer.focus()

        pilot.app.post_message(events.Paste(f"{img}\n{py_file}"))
        await pilot.pause()
        await pilot.pause()
        assert dock.attachment_bar.has_attachments() is True
        assert dock.attachment_bar.attachments[0].display_name == "dragged.png"
        assert dock.composer.text == f"@{py_file} "

        pilot.app.post_message(events.Paste(str(txt_file)))
        await pilot.pause()
        await pilot.pause()
        assert len(dock.attachment_bar.attachments) == 1
        assert dock.composer.text == f'@{py_file} @"{txt_file}" '


@pytest.mark.asyncio
async def test_remove_attachments_via_chip_click_and_backspace(
    tmp_path: Path,
) -> None:
    img1 = tmp_path / "first.png"
    img2 = tmp_path / "second.png"
    img1.write_bytes(_make_png(4, 2))
    img2.write_bytes(_make_png(6, 4))
    app = _build_app(tmp_path, model="gpt-4o")

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        dock = pilot.app.query_one(DockView)
        dock.composer.focus()

        pilot.app.post_message(events.Paste(f"{img1}\n{img2}"))
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()

        chips = list(dock.attachment_bar.query(AttachmentChip))
        assert [c.attachment.display_name for c in chips] == [
            "first.png",
            "second.png",
        ]

        await pilot.click(chips[0])
        await pilot.pause()
        await pilot.pause()
        assert [a.display_name for a in dock.attachment_bar.attachments] == [
            "second.png"
        ]

        pilot.app.post_message(events.Paste(str(img1)))
        await pilot.pause()
        await pilot.pause()
        assert [a.display_name for a in dock.attachment_bar.attachments] == [
            "second.png",
            "first.png",
        ]

        await pilot.press("backspace")
        await pilot.pause()
        assert [a.display_name for a in dock.attachment_bar.attachments] == [
            "second.png"
        ]

        dock.composer.text = "keep"
        dock.composer.move_cursor(dock.composer.document.end)
        await pilot.press("ctrl+backspace")
        await pilot.pause()
        assert dock.attachment_bar.has_attachments() is True
        assert dock.composer.text == ""
        await pilot.press("ctrl+backspace")
        await pilot.pause()
        assert dock.attachment_bar.has_attachments() is False


@pytest.mark.asyncio
async def test_vision_gate_blocks_non_vision_model_and_preserves_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = tmp_path / "photo.png"
    img.write_bytes(_make_png())
    app = _build_app(tmp_path, model="glm-5.1")
    assert app.runtime is not None
    notes = _capture_notifications(app, monkeypatch)

    submitted: list[str] = []

    async def spy_submit(text: str, **_kwargs: Any) -> Any:
        submitted.append(text)
        raise AssertionError("submit_user should not be called")

    monkeypatch.setattr(app.runtime, "submit_user", spy_submit)

    async with app.run_test() as pilot:
        await pilot.pause()
        dock = pilot.app.query_one(DockView)
        dock.composer.focus()

        pilot.app.post_message(events.Paste(str(img)))
        await pilot.pause()
        dock.composer.text = "keep this draft"

        await pilot.press("enter")
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()

        assert submitted == []
        assert dock.composer.text == "keep this draft"
        assert len(dock.attachment_bar.attachments) == 1
        assert any(
            "does not support image input" in msg and sev == "warning"
            for msg, sev in notes
        )


@pytest.mark.asyncio
async def test_vision_gate_allows_unknown_model_with_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = tmp_path / "diagram.png"
    img.write_bytes(_make_png())
    app = _build_app(tmp_path, responses=[_response("noted")], model="my-custom-model")
    assert app.runtime is not None
    notes = _capture_notifications(app, monkeypatch)

    submitted: list[tuple[str, int]] = []
    orig_submit = app.runtime.submit_user

    async def spy_submit(
        text: str,
        *,
        images: list[ImageAttachment] | tuple[ImageAttachment, ...] | None = None,
    ) -> Any:
        submitted.append((text, len(images or ())))
        return await orig_submit(text, images=images)

    monkeypatch.setattr(app.runtime, "submit_user", spy_submit)

    async with app.run_test() as pilot:
        await pilot.pause()
        dock = pilot.app.query_one(DockView)
        dock.composer.focus()

        pilot.app.post_message(events.Paste(str(img)))
        await pilot.pause()
        dock.composer.text = "inspect"

        await pilot.press("enter")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert submitted == [("inspect", 1)]
        assert any(
            "vision support is unverified" in msg and sev == "information"
            for msg, sev in notes
        )


@pytest.mark.asyncio
async def test_replay_session_renders_image_only_and_mixed_user_entries(
    tmp_path: Path,
) -> None:
    app = _build_app(tmp_path, model="gpt-4o")
    assert app.runtime is not None

    img1 = store_image_bytes(_make_png(4, 2), media_type="image/png", name="only.png")
    img2 = store_image_bytes(_make_png(6, 4), media_type="image/png", name="mix.png")
    tape = app.runtime.record.tape
    tape.append_user("", images=[img1])
    tape.append_user("describe this", images=[img2])

    async with app.run_test() as pilot:
        await pilot.pause()
        await replay_session(pilot.app.controller)
        await pilot.pause()

        transcript_text = _messages(pilot.app)
        assert "[Image #1: only.png (4x2," in transcript_text
        assert "[Image #1: mix.png (6x4," in transcript_text
        assert "describe this" in transcript_text
        user_tags = [str(w._Static__content) for w in pilot.app.query(".role-tag")]
        assert "› you" in user_tags  # noqa: RUF001
