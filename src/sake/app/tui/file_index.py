"""Workspace file indexing, security filtering, and ``@`` token parsing."""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from rich.cells import cell_len

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".ssh",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".eggs",
        "dist",
        "build",
    }
)
_SENSITIVE_PARTS = frozenset({".git", ".ssh"})
_SENSITIVE_EXACT_FILES = frozenset({"auth.json", "trust.json"})
_SENSITIVE_SUFFIXES = (".pem", ".key")
_CACHE_TTL_S = 15.0
_MAX_VISITED = 20_000
_MAX_INDEX_FILES = 5000
_DEFAULT_LIMIT = 20

_file_cache: dict[str, tuple[float, list[str]]] = {}


@dataclass(frozen=True)
class AtMentionMatch:
    """Active ``@`` token detected immediately before the composer cursor."""

    start_col: int
    end_col: int
    query: str
    quoted: bool = False


def is_sensitive_path(parts: Sequence[str]) -> bool:
    """Return True for credential/secret paths excluded from ``@`` mentions."""
    if not parts:
        return True
    lowered = [part.lower() for part in parts]
    if any(part in _SENSITIVE_PARTS for part in lowered[:-1]):
        return True
    name = lowered[-1]
    if name in _SENSITIVE_PARTS:
        return True
    if name.startswith(".env"):
        return True
    if name.endswith(_SENSITIVE_SUFFIXES):
        return True
    if "credentials" in name:
        return True
    return name in _SENSITIVE_EXACT_FILES


def resolve_mention(workspace: Path, rel_path: str) -> Path | None:
    """Resolve to a regular, non-sensitive file inside the root, else None."""
    real_root = os.path.realpath(workspace)
    real_file = os.path.realpath(os.path.join(real_root, rel_path))
    if not os.path.isfile(real_file):
        return None
    if os.path.commonpath([real_root, real_file]) != real_root:
        return None
    real_rel = Path(os.path.relpath(real_file, real_root)).as_posix()
    if is_sensitive_path(rel_path.split("/")) or is_sensitive_path(real_rel.split("/")):
        return None
    return Path(real_file)


def _scan_files(real_root: str, max_files: int) -> list[str]:
    """Walk breadth-first so the visit cap drops the deepest entries first."""
    collected: list[str] = []
    pending = deque([""])
    visited = 0
    while pending and visited < _MAX_VISITED:
        rel_dir = pending.popleft()
        try:
            with os.scandir(os.path.join(real_root, rel_dir)) as it:
                entries = list(islice(it, _MAX_VISITED - visited))
        except OSError:
            continue
        visited += len(entries)
        for entry in sorted(entries, key=lambda e: e.name):
            rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
            if entry.is_dir(follow_symlinks=False):
                if entry.name not in _IGNORED_DIRS:
                    pending.append(rel)
                continue
            allowed = (
                resolve_mention(Path(real_root), rel) is not None
                if entry.is_symlink()
                else entry.is_file() and not is_sensitive_path(rel.split("/"))
            )
            if allowed:
                collected.append(rel)
                if len(collected) >= max_files:
                    return collected
    return collected


def collect_workspace_files(
    workspace: Path,
    *,
    max_files: int = _MAX_INDEX_FILES,
    use_cache: bool = True,
) -> list[str]:
    """Return sorted relative POSIX file paths inside ``workspace``."""
    real_root = os.path.realpath(workspace)
    if use_cache:
        cached = _file_cache.get(real_root)
        if cached is not None and (time.monotonic() - cached[0]) < _CACHE_TTL_S:
            return cached[1]

    collected = _scan_files(real_root, max_files)
    collected.sort(key=lambda p: (p.count("/"), p.lower()))
    if use_cache:
        if len(_file_cache) >= 8:
            _file_cache.clear()
        _file_cache[real_root] = (time.monotonic(), collected)
    return collected


def _subsequence_span(query: str, target: str) -> int | None:
    pos = 0
    first: int | None = None
    for ch in query:
        idx = target.find(ch, pos)
        if idx < 0:
            return None
        if first is None:
            first = idx
        pos = idx + 1
    assert first is not None
    return pos - first


def filter_workspace_files(
    files: Sequence[str],
    query: str,
    *,
    limit: int = _DEFAULT_LIMIT,
) -> list[str]:
    """Rank and return up to ``limit`` file paths matching ``query``."""
    q = query.lower()
    if not q:
        return list(files[:limit])

    scored: list[tuple[tuple[int, int, int, int, str], str]] = []
    for rel_path in files:
        lower_path = rel_path.lower()
        basename = lower_path.rsplit("/", 1)[-1]
        depth = rel_path.count("/")
        if basename.startswith(q):
            rank = (0, 0, depth, len(basename), lower_path)
        elif (b_idx := basename.find(q)) >= 0:
            rank = (1, b_idx, depth, len(rel_path), lower_path)
        elif (p_idx := lower_path.find(q)) >= 0:
            rank = (2, p_idx, depth, len(rel_path), lower_path)
        elif (span := _subsequence_span(q, lower_path)) is not None:
            rank = (3, span, depth, len(rel_path), lower_path)
        else:
            continue
        scored.append((rank, rel_path))

    scored.sort(key=lambda item: item[0])
    return [path for _, path in scored[:limit]]


def extract_at_mention(line_before_cursor: str) -> AtMentionMatch | None:
    """Detect an active ``@`` file token immediately before the cursor."""
    in_quote_at: int | None = None
    token_start: int | None = None
    for idx, ch in enumerate(line_before_cursor):
        if in_quote_at is not None:
            if ch == '"' and line_before_cursor[idx - 1] != "\\":
                in_quote_at = None
            continue
        if ch == '"' and token_start is not None and idx == token_start + 1:
            in_quote_at = token_start
            token_start = None
            continue
        if ch.isspace():
            token_start = None
            continue
        if ch == "@" and (idx == 0 or line_before_cursor[idx - 1].isspace()):
            token_start = idx

    if in_quote_at is not None:
        return AtMentionMatch(
            start_col=in_quote_at,
            end_col=len(line_before_cursor),
            query=line_before_cursor[in_quote_at + 2 :].replace('\\"', '"'),
            quoted=True,
        )
    if token_start is not None:
        return AtMentionMatch(
            start_col=token_start,
            end_col=len(line_before_cursor),
            query=line_before_cursor[token_start + 1 :],
            quoted=False,
        )
    return None


def truncate_middle_path(path: str, max_width: int) -> str:
    """Preserve the trailing filename when shortening long paths for narrow screens."""
    if max_width <= 0 or cell_len(path) <= max_width:
        return path
    if max_width == 1:
        return "…"
    parts = path.split("/")
    if len(parts) > 1:
        for keep in range(len(parts) - 1, 0, -1):
            candidate = "…/" + "/".join(parts[-keep:])
            if cell_len(candidate) <= max_width:
                return candidate
    suffix_budget = max_width - 1
    out: list[str] = []
    used = 0
    for ch in reversed(path):
        w = cell_len(ch)
        if used + w > suffix_budget:
            break
        out.append(ch)
        used += w
    return "…" + "".join(reversed(out))


def format_at_token(rel_path: str) -> str:
    """Format a selected file path as an inline ``@path `` token."""
    if any(ch.isspace() for ch in rel_path) or '"' in rel_path:
        escaped = rel_path.replace('"', '\\"')
        return f'@"{escaped}" '
    return f"@{rel_path} "


__all__ = [
    "AtMentionMatch",
    "collect_workspace_files",
    "extract_at_mention",
    "filter_workspace_files",
    "format_at_token",
    "is_sensitive_path",
    "resolve_mention",
    "truncate_middle_path",
]
