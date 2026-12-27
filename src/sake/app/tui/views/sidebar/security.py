"""Read-only preview guard: confinement, sensitive paths, redaction, git exec."""

from __future__ import annotations

import asyncio
import contextlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sake.agent.runtime.roots import PathAction, path_confined
from sake.app.tui.file_index import is_sensitive_path
from sake.redact import redact_text

DENIED_OUTSIDE = "Access denied: outside workspace"
DENIED_SENSITIVE = "Access denied: sensitive file"
GIT_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class PreviewReadResult:
    """Outcome of one guarded preview read."""

    ok: bool
    content: str = ""
    error: str | None = None
    truncated: bool = False
    resolved_path: Path | None = None


def redact_shell_output(text: str) -> str:
    """Return shell output with secrets redacted."""
    return redact_text(text)


def _rel_parts(workspace: Path, target: Path) -> list[str]:
    try:
        return list(target.relative_to(workspace).parts)
    except ValueError:
        return list(Path(os.path.realpath(target)).parts)


def validate_preview_path(
    workspace: Path,
    raw_path: str | Path,
    *,
    access_roots: Any = None,
) -> tuple[Path | None, str | None]:
    """Return the confined target path, or a denial reason."""
    workspace = Path(os.path.realpath(workspace))
    raw = Path(raw_path).expanduser()
    target = raw if raw.is_absolute() else workspace / raw
    if access_roots is not None:
        checked = access_roots.check(str(target), action=PathAction.READ)
        if checked is None:
            return None, DENIED_OUTSIDE
        granted_outside = not Path(checked).is_relative_to(workspace)
        if not granted_outside and not path_confined(workspace, target):
            return None, DENIED_OUTSIDE
    elif not path_confined(workspace, target):
        return None, DENIED_OUTSIDE
    real_target = Path(os.path.realpath(target))
    if is_sensitive_path(_rel_parts(workspace, target)) or is_sensitive_path(
        _rel_parts(workspace, real_target)
    ):
        return None, DENIED_SENSITIVE
    return target, None


def read_safe_preview(
    workspace: Path,
    raw_path: str | Path,
    *,
    access_roots: Any = None,
    max_bytes: int = 256_000,
) -> PreviewReadResult:
    """Read one text file inside the workspace, or explain the denial."""
    workspace = Path(os.path.realpath(workspace))
    target, denial = validate_preview_path(
        workspace, raw_path, access_roots=access_roots
    )
    if target is None:
        return PreviewReadResult(False, error=denial)
    real_target = Path(os.path.realpath(target))
    if not target.exists():
        return PreviewReadResult(False, error=f"File not found: {raw_path}")
    try:
        mode = target.stat().st_mode
    except PermissionError:
        return PreviewReadResult(False, error=f"Permission denied: {raw_path}")
    except OSError as exc:
        return PreviewReadResult(False, error=f"Cannot read {raw_path}: {exc}")
    if stat.S_ISDIR(mode):
        return PreviewReadResult(False, error=f"Is a directory: {raw_path}")
    if not stat.S_ISREG(mode):
        return PreviewReadResult(False, error=f"Not a regular file: {raw_path}")
    try:
        with target.open("rb") as handle:
            data = handle.read(max_bytes + 1)
    except PermissionError:
        return PreviewReadResult(False, error=f"Permission denied: {raw_path}")
    except OSError as exc:
        return PreviewReadResult(False, error=f"Cannot read {raw_path}: {exc}")
    if b"\x00" in data[:8192]:
        return PreviewReadResult(False, error=f"Binary file, no preview: {raw_path}")
    truncated = len(data) > max_bytes
    text = data[:max_bytes].decode("utf-8", errors="replace")
    return PreviewReadResult(
        True,
        content=redact_text(text),
        truncated=truncated,
        resolved_path=real_target,
    )


async def _run_git(
    workspace: Path, args: tuple[str, ...], timeout: float = GIT_TIMEOUT_S
) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        "git",
        "--no-optional-locks",
        "-c",
        "diff.autoRefreshIndex=false",
        "-C",
        str(workspace),
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except (TimeoutError, asyncio.CancelledError):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        raise
    return proc.returncode or 0, out, err


def _dec(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _numstats(*blobs: bytes) -> dict[str, tuple[int | None, int | None]]:
    stats: dict[str, tuple[int | None, int | None]] = {}
    for blob in blobs:
        fields = _dec(blob).split("\x00")
        index = 0
        while index < len(fields):
            parts = fields[index].lstrip("\n").split("\t")
            index += 1
            if len(parts) < 3:
                continue
            path = parts[2]
            if not path and index + 1 < len(fields):
                path = fields[index + 1]
                index += 2
            if not path:
                continue
            a = int(parts[0]) if parts[0].isdigit() else None
            r = int(parts[1]) if parts[1].isdigit() else None
            old = stats.get(path)
            if old is not None and old[0] is not None and a is not None:
                stats[path] = (
                    old[0] + a,
                    old[1] + r if old[1] is not None and r is not None else None,
                )
            else:
                stats[path] = (a, r)
    return stats


def _status_letter(x: str, y: str) -> str:
    pair = x + y
    for letter in ("?", "R", "C", "D", "A"):
        if letter in pair:
            return letter
    return "M"


def _normalize_rel(workspace: Path, raw: Any) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        try:
            path = path.relative_to(Path(workspace))
        except ValueError:
            return None
    parts = [p for p in path.parts if p not in ("", ".")]
    return "/".join(parts) if parts and ".." not in parts else None


def _disambiguate(paths: list[str]) -> dict[str, str]:
    by_name: dict[str, list[str]] = {}
    for path in paths:
        by_name.setdefault(path.rsplit("/", 1)[-1], []).append(path)
    labels: dict[str, str] = {}
    for path in paths:
        name = path.rsplit("/", 1)[-1]
        group = by_name[name]
        if len(group) == 1:
            labels[path] = name
            continue
        parts = path.split("/")
        label = name
        for take in range(2, len(parts) + 1):
            label = "/".join(parts[-take:])
            if label not in {
                "/".join(o.split("/")[-take:]) for o in group if o != path
            }:
                break
        labels[path] = label
    return labels


__all__ = [
    "DENIED_OUTSIDE",
    "DENIED_SENSITIVE",
    "PreviewReadResult",
    "_dec",
    "_disambiguate",
    "_normalize_rel",
    "_numstats",
    "_run_git",
    "_status_letter",
    "read_safe_preview",
    "redact_shell_output",
    "validate_preview_path",
]
