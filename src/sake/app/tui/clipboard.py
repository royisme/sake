"""Async OS clipboard image/text readers and pasted image path extraction."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

from sake.provider.media import (
    IMAGE_EXTENSIONS,
    is_supported_image_path,
    sniff_image_media_type,
)

_CLIPBOARD_TIMEOUT_SECONDS = 3.0

CopyRoute = Literal["native", "tmux", "terminal"]

_MACOS_JXA_READ_IMAGE = """
ObjC.import("AppKit");
ObjC.import("Foundation");
const pb = $.NSPasteboard.generalPasteboard;
const directTypes = [
    ["public.png", "image/png"],
    ["public.jpeg", "image/jpeg"],
    ["com.compuserve.gif", "image/gif"],
    ["org.webmproject.webp", "image/webp"],
];
let result = "";
for (const [uti, mime] of directTypes) {
    const data = pb.dataForType(uti);
    if (data && data.length > 0) {
        const b64 = ObjC.unwrap(data.base64EncodedStringWithOptions(0));
        result = JSON.stringify({kind: "bytes", media_type: mime, b64: b64});
        break;
    }
}
if (!result) {
    const tiff = pb.dataForType("public.tiff");
    if (tiff && tiff.length > 0) {
        const rep = $.NSBitmapImageRep.imageRepWithData(tiff);
        if (rep && !rep.isNil()) {
            const png = rep.representationUsingTypeProperties(4, $({}));
            if (png && !png.isNil() && png.length > 0) {
                const b64 = ObjC.unwrap(png.base64EncodedStringWithOptions(0));
                result = JSON.stringify({
                    kind: "bytes",
                    media_type: "image/png",
                    b64: b64,
                });
            }
        }
    }
}
if (!result) {
    const urlStr = pb.stringForType("public.file-url");
    if (urlStr && !urlStr.isNil()) {
        const nsUrl = $.NSURL.URLWithString(urlStr);
        if (nsUrl && !nsUrl.isNil()) {
            const path = ObjC.unwrap(nsUrl.path);
            if (path) {
                result = JSON.stringify({kind: "path", path: path});
            }
        }
    }
}
result;
""".strip()

_WINDOWS_PS_READ_IMAGE = (
    "Add-Type -AssemblyName System.Windows.Forms; "
    "$img = [System.Windows.Forms.Clipboard]::GetImage(); "
    "if ($null -ne $img) { "
    "$ms = New-Object System.IO.MemoryStream; "
    "$img.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png); "
    "[Convert]::ToBase64String($ms.ToArray()) "
    "}"
)


async def _run_capture(
    *args: str,
    timeout: float = _CLIPBOARD_TIMEOUT_SECONDS,
) -> tuple[int, bytes]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return 127, b""
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, b""
    return proc.returncode or 0, stdout


async def read_clipboard_image() -> tuple[bytes, str, str | None] | None:
    """Read image bytes from the OS clipboard as ``(data, media_type, name)``."""
    if sys.platform == "darwin":
        return await _read_macos_image()
    if sys.platform.startswith("linux"):
        return await _read_linux_image()
    if sys.platform == "win32":
        return await _read_windows_image()
    return None


async def copy_to_clipboard(text: str) -> bool:
    """Write ``text`` to the OS clipboard; return True on success."""
    if not text:
        return False
    commands: list[list[str]] = []
    if sys.platform == "darwin":
        commands = [["pbcopy"]]
    elif sys.platform.startswith("linux"):
        commands = [
            ["wl-copy"],
            ["xclip", "-selection", "clipboard"],
            ["xsel", "--clipboard", "--input"],
        ]
    elif sys.platform == "win32":
        commands = [["clip"]]
    for cmd in commands:
        if await _pipe_text(cmd, text):
            return True
    return False


async def _pipe_text(cmd: list[str], text: str) -> bool:
    if not shutil.which(cmd[0]):
        return False
    env = None
    if cmd[0] == "pbcopy":
        # Without a UTF-8 locale pbcopy garbles everything outside ASCII.
        env = {**os.environ, "LC_ALL": "en_US.UTF-8"}
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
        )
    except OSError:
        return False
    try:
        await asyncio.wait_for(
            proc.communicate(text.encode("utf-8")),
            timeout=_CLIPBOARD_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return False
    return proc.returncode == 0


async def deliver_text(text: str, write_osc52: Callable[[str], None]) -> CopyRoute:
    """Put ``text`` on the clipboard of the machine the user is sitting at.

    Over SSH a native tool would fill the remote clipboard, so the terminal gets
    an OSC 52 write instead. tmux ignores OSC 52 from its panes by default, so
    there the text goes through ``load-buffer -w``, which also passes it on.
    """
    remote = bool(os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"))
    in_tmux = bool(os.environ.get("TMUX")) and (
        await _pipe_text(["tmux", "load-buffer", "-w", "-"], text)
        or await _pipe_text(["tmux", "load-buffer", "-"], text)
    )
    if not remote and await copy_to_clipboard(text):
        return "native"
    write_osc52(text)
    return "tmux" if in_tmux else "terminal"


async def read_clipboard_text() -> str | None:
    """Read plain text from the OS clipboard, or return ``None`` if unavailable."""
    commands: list[tuple[str, ...]] = []
    if sys.platform == "darwin":
        commands = [("pbpaste",)]
    elif sys.platform.startswith("linux"):
        if shutil.which("wl-paste"):
            commands.append(("wl-paste", "--no-newline"))
        if shutil.which("xclip"):
            commands.append(("xclip", "-selection", "clipboard", "-o"))
        if shutil.which("xsel"):
            commands.append(("xsel", "--clipboard", "--output"))
    elif sys.platform == "win32":
        commands = [("powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw")]

    for cmd in commands:
        if not shutil.which(cmd[0]):
            continue
        code, stdout = await _run_capture(*cmd)
        if code == 0 and stdout:
            return stdout.decode("utf-8", errors="replace")
    return None


async def _read_macos_image() -> tuple[bytes, str, str | None] | None:
    if shutil.which("pngpaste"):
        code, data = await _run_capture("pngpaste", "-")
        if code == 0 and data:
            media = sniff_image_media_type(data) or "image/png"
            return data, media, "clipboard.png"

    if not shutil.which("osascript"):
        return None
    code, stdout = await _run_capture(
        "osascript", "-l", "JavaScript", "-e", _MACOS_JXA_READ_IMAGE
    )
    if code != 0 or not stdout.strip():
        return None
    try:
        payload = json.loads(stdout.decode("utf-8", errors="replace").strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("kind") == "bytes":
        raw_b64 = payload.get("b64")
        media = payload.get("media_type")
        if isinstance(raw_b64, str) and raw_b64 and isinstance(media, str):
            try:
                data = base64.b64decode(raw_b64)
            except ValueError:
                return None
            if data:
                ext = ".png" if media == "image/png" else f".{media.split('/')[-1]}"
                return data, sniff_image_media_type(data) or media, f"clipboard{ext}"
    if payload.get("kind") == "path":
        raw_path = payload.get("path")
        if isinstance(raw_path, str) and raw_path:
            path = Path(raw_path)
            if is_supported_image_path(path):
                data = path.read_bytes()
                media = sniff_image_media_type(data) or IMAGE_EXTENSIONS.get(
                    path.suffix.lower()
                )
                if media:
                    return data, media, path.name
    return None


async def _read_linux_image() -> tuple[bytes, str, str | None] | None:
    candidates = [
        ("wl-paste", "--no-newline", "--type", "image/png"),
        ("xclip", "-selection", "clipboard", "-t", "image/png", "-o"),
    ]
    for cmd in candidates:
        if not shutil.which(cmd[0]):
            continue
        code, data = await _run_capture(*cmd)
        if code == 0 and data:
            media = sniff_image_media_type(data) or "image/png"
            return data, media, "clipboard.png"
    return None


async def _read_windows_image() -> tuple[bytes, str, str | None] | None:
    if not shutil.which("powershell"):
        return None
    code, stdout = await _run_capture(
        "powershell", "-NoProfile", "-Command", _WINDOWS_PS_READ_IMAGE
    )
    raw = stdout.decode("utf-8", errors="replace").strip()
    if code != 0 or not raw:
        return None
    try:
        data = base64.b64decode(raw)
    except ValueError:
        return None
    if not data:
        return None
    return data, sniff_image_media_type(data) or "image/png", "clipboard.png"


def _candidate_path(token: str) -> Path | None:
    cleaned = token.strip()
    if not cleaned:
        return None
    if cleaned.startswith("file://"):
        parsed = urlparse(cleaned)
        cleaned = unquote(parsed.path)
    return Path(cleaned).expanduser()


def _split_pasted_tokens(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) > 1:
        tokens: list[str] = []
        for line in lines:
            tokens.extend(_split_single_line(line))
        return tokens
    return _split_single_line(stripped)


def _split_single_line(line: str) -> list[str]:
    direct = _candidate_path(line)
    if direct is not None and direct.is_file():
        return [line]
    try:
        parts = shlex.split(line)
    except ValueError:
        return [line]
    return parts or [line]


def extract_pasted_file_paths(text: str) -> tuple[list[Path], list[Path]]:
    """Split pasted file paths into ``(images, other files)``.

    Returns two empty lists unless every token resolves to an existing file.
    """
    tokens = _split_pasted_tokens(text)
    if not tokens:
        return [], []
    images: list[Path] = []
    files: list[Path] = []
    for token in tokens:
        candidate = _candidate_path(token)
        if candidate is None or not candidate.is_file():
            return [], []
        if is_supported_image_path(candidate):
            images.append(candidate)
        else:
            files.append(candidate)
    return images, files
