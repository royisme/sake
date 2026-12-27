"""Post-compaction re-read of recently modified workspace files."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sake.agent.runtime.compaction.extract import iter_written_paths
from sake.agent.runtime.roots import path_confined
from sake.agent.runtime.tape import TapeEntry
from sake.agent.runtime.tokens import estimate_text_tokens

_HEADER = "[Recently modified files, re-read from disk after compaction]"
_OMITTED_ATTR = 'omitted="too large; read it again if needed"'


def _resolve_in_workspace(
    raw_path: str,
    workspace: Path,
    root: Path,
) -> Path | None:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    elif candidate.is_relative_to(workspace):
        candidate = root / candidate.relative_to(workspace)
    if not path_confined(root, candidate):
        return None
    return candidate


def restore_modified_files(
    lineage: Sequence[TapeEntry],
    workspace: Path,
    *,
    max_files: int = 5,
    max_file_tokens: int = 5_000,
    max_total_tokens: int = 25_000,
    model: str | None = None,
) -> str:
    """Return XML blocks with current disk content for recently modified files."""
    root = workspace.resolve()
    seen: set[Path] = set()
    blocks: list[str] = []
    used_tokens = 0

    for raw_path in reversed(list(iter_written_paths(lineage))):
        if len(blocks) >= max_files:
            break
        candidate = _resolve_in_workspace(raw_path, workspace, root)
        if candidate is None or candidate in seen:
            continue
        seen.add(candidate)
        try:
            if not candidate.is_file():
                continue
            content = candidate.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = candidate.relative_to(root).as_posix()
        tokens = estimate_text_tokens(content, model)
        if tokens > max_file_tokens or used_tokens + tokens > max_total_tokens:
            blocks.append(f'<file path="{rel}" {_OMITTED_ATTR} />')
            continue
        used_tokens += tokens
        body = content if content.endswith("\n") else f"{content}\n"
        blocks.append(f'<file path="{rel}">\n{body}</file>')

    if not blocks:
        return ""
    return "\n".join([_HEADER, *blocks])


__all__ = ["restore_modified_files"]
