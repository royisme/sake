"""Filesystem persistence, path confinement, and TTL/quota GC for spilled output."""

import os
import re
import time
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from sake.agent.runtime.roots import path_confined

ARTIFACTS_DIR = Path(".sake") / "artifacts"
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_SPILL_NAME = re.compile(r"^[A-Za-z0-9._-]+-[0-9a-f]{12}\.txt$")


class SpillPolicy(BaseModel):
    max_inline_bytes: int = Field(default=200_000, ge=1)
    head_ratio: float = Field(default=0.6, ge=0.1, le=0.9)
    max_total_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    max_age_seconds: int = Field(default=7 * 86400, ge=1)


class SpillGcStats(BaseModel):
    removed_files: int
    reclaimed_bytes: int
    remaining_bytes: int


def safe_call_id(call_id: str) -> str:
    return _UNSAFE_CHARS.sub("_", call_id) or "result"


def artifacts_root(workspace: Path) -> Path:
    raw = os.environ.get("SAKE_ARTIFACT_DIR", "").strip()
    return Path(raw).expanduser().resolve() if raw else workspace / ARTIFACTS_DIR


def _session_dir(root: Path, session_id: str | None) -> Path | None:
    if session_id is None:
        return root / "default"
    parts = session_id.split("/")
    if Path(session_id).is_absolute() or any(
        p in ("", ".", "..") or "\\" in p for p in parts
    ):
        return None
    return root.joinpath(*parts)


def head_tail(text: str, max_bytes: int, head_ratio: float) -> tuple[str, str]:
    if len(encoded := text.encode("utf-8")) <= max_bytes:
        return text, ""
    cut = int(max_bytes * head_ratio)
    head = encoded[:cut].decode("utf-8", errors="ignore")
    tail = encoded[-(max_bytes - cut) :].decode("utf-8", errors="ignore")
    return head, tail


def persist(
    workspace: Path,
    call_id: str,
    text: str,
    session_id: str | None,
    policy: SpillPolicy,
) -> Path | None:
    root = artifacts_root(workspace)
    base = workspace if root == workspace / ARTIFACTS_DIR else root.parent
    directory = _session_dir(root, session_id)
    if directory is None or not path_confined(base, root):
        return None
    path = directory / f"{safe_call_id(call_id)}-{uuid4().hex[:12]}.txt"
    if not (path_confined(base, directory) and path_confined(base, path)):
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if not path_confined(base, directory):
            return None
        path.write_text(text, encoding="utf-8")
    except OSError:
        return None
    collect(root, policy, time.time(), workspace=base)
    return path


def collect(
    root: Path, policy: SpillPolicy, now: float, *, workspace: Path | None = None
) -> SpillGcStats:
    base = workspace if workspace is not None else root.parent.parent
    if not path_confined(base, root):
        return SpillGcStats(removed_files=0, reclaimed_bytes=0, remaining_bytes=0)
    removed = reclaimed = 0
    kept: list[tuple[float, int, Path]] = []
    for parent, _dirs, names in os.walk(root, followlinks=False):
        for name in names:
            path = Path(parent, name)
            if not _SPILL_NAME.fullmatch(name) or path.is_symlink():
                continue
            try:
                stat = path.stat()
                if now - stat.st_mtime > policy.max_age_seconds:
                    path.unlink()
                    removed += 1
                    reclaimed += stat.st_size
                else:
                    kept.append((stat.st_mtime, stat.st_size, path))
            except OSError:
                continue
    kept.sort(key=lambda item: item[0])
    remaining = sum(size for _mtime, size, _path in kept)
    for _mtime, size, path in kept:
        if remaining <= policy.max_total_bytes:
            break
        try:
            path.unlink()
        except OSError:
            continue
        removed += 1
        reclaimed += size
        remaining -= size
    return SpillGcStats(
        removed_files=removed, reclaimed_bytes=reclaimed, remaining_bytes=remaining
    )
