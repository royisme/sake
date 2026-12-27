"""Deterministic, zero-LLM extraction of structured facts from tape entries.

Used two ways (see ``docs/design/compaction-strategies.md``):

- :func:`extract_manifest` — the file/commit hedge appended to an LLM summary so
  structured facts survive even if the prose drops them.
- :class:`ExtractCompactor` — a full pure-extraction compactor (sections +
  cross-compaction merge), enabled by ``compactor="extract"``.

Extraction is honest about its limits: it is lossless only for the dimensions the
rules catch (file paths from a known tool-name allowlist; commit subjects from
inline ``git commit -m``), and lossy for everything else (reasoning, the *why*).
That is why the manifest *adds* to the LLM summary rather than replacing it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from sake.agent.runtime.tape import TapeEntry, TapeEntryKind, _entry_kind

# Tool-name allowlists (lower-cased, matched loosely like pi-vcc).
_READ_TOOLS = {"read", "read_file", "view", "cat"}
_CREATE_TOOLS = {"write", "write_file", "create"}
_EDIT_TOOLS = {"edit", "edit_file", "multiedit", "str_replace", "str_replace_editor"}
_PATH_KEYS = ("path", "file_path", "filepath", "file")
_BASH_TOOLS = {"bash", "shell", "run", "exec"}
_CMD_KEYS = ("cmd", "command", "script")

# Inline ``git commit … -m "msg"`` (single- or double-quoted). Heredoc/-F forms
# are intentionally not matched — see the doc's honesty note.
_COMMIT_RE = re.compile(r"git\s+commit\b[^\n|&;]*?-m\s+(['\"])(.+?)\1", re.DOTALL)
# Best-effort blocker/error signal for [Outstanding Context].
_BLOCKER_RE = re.compile(
    r"\b(fail(?:ing|ed|s)?|broken|cannot|can't|won't work|still failing|"
    r"blocked|error|unresolved|todo|pending)\b",
    re.IGNORECASE,
)

# Per-section caps (mirroring pi-vcc).
_GOAL_CAP = 8
_COMMIT_CAP = 8
_FILE_CAP = 10
_OUTSTANDING_CAP = 5
_LINE_CHARS = 200


@dataclass
class Sections:
    """Extracted, mergeable summary sections."""

    goal: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    created: list[str] = field(default_factory=list)
    read: list[str] = field(default_factory=list)
    commits: list[str] = field(default_factory=list)
    outstanding: list[str] = field(default_factory=list)


def _iter_tool_calls(entries: Sequence[TapeEntry]) -> Iterator[tuple[str, dict]]:
    """Yield ``(tool_name_lower, arguments_dict)`` for every assistant tool call.

    Malformed calls (missing name, non-JSON arguments) are skipped defensively —
    streaming providers occasionally emit partial tool-call fragments.
    """
    for entry in entries:
        if _entry_kind(entry) != TapeEntryKind.ASSISTANT:
            continue
        message = entry.payload.get("message")
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            name = str(function.get("name") or "").strip().lower()
            if not name:
                continue
            raw_args = function.get("arguments")
            args: dict = {}
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        args = parsed
                except (ValueError, TypeError):
                    args = {}
            yield name, args


def _path_of(args: dict) -> str | None:
    for key in _PATH_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _cmd_of(args: dict) -> str | None:
    for key in _CMD_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _dedup(items: list[str]) -> list[str]:
    """Order-preserving dedup."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def completed_file_effects(metadata: object) -> list[tuple[str, str]]:
    """Return ``(tool, path)`` for files ``run_code`` receipts prove were written."""
    effects = metadata.get("codemode_effects") if isinstance(metadata, dict) else None
    found: list[tuple[str, str]] = []
    for effect in effects if isinstance(effects, list) else []:
        if not isinstance(effect, dict) or effect.get("state") != "completed":
            continue
        tool, path = str(effect.get("tool") or "").lower(), effect.get("target")
        if tool in _CREATE_TOOLS | _EDIT_TOOLS and isinstance(path, str) and path:
            found.append((tool, path))
    return found


def _iter_file_calls(entries: Sequence[TapeEntry]) -> Iterator[tuple[str, str]]:
    """Yield ``(tool, path)`` from direct and ``run_code`` calls in entry order."""
    for entry in entries:
        if _entry_kind(entry) == TapeEntryKind.TOOL_RESULT:
            if entry.payload.get("tool_name") == "run_code":
                yield from completed_file_effects(entry.payload.get("metadata"))
            continue
        for name, args in _iter_tool_calls([entry]):
            path = _path_of(args)
            if path is not None:
                yield name, path


def iter_written_paths(entries: Sequence[TapeEntry]) -> Iterator[str]:
    """Yield raw paths from direct and nested write and edit calls in entry order."""
    for name, path in _iter_file_calls(entries):
        if name in _CREATE_TOOLS or name in _EDIT_TOOLS:
            yield path


def extract_files(entries: list[TapeEntry]) -> tuple[list[str], list[str], list[str]]:
    """Return ``(modified, created, read)`` paths.

    Categories are deduped and made disjoint: Modified wins over Created (the file
    pre-existed), and any written/edited path is dropped from Read.
    """
    modified: list[str] = []
    created: list[str] = []
    read: list[str] = []
    for name, path in _iter_file_calls(entries):
        if name in _EDIT_TOOLS:
            modified.append(path)
        elif name in _CREATE_TOOLS:
            created.append(path)
        elif name in _READ_TOOLS:
            read.append(path)
    modified = _dedup(modified)
    created = [p for p in _dedup(created) if p not in set(modified)]
    touched = set(modified) | set(created)
    read = [p for p in _dedup(read) if p not in touched]
    return modified, created, read


def extract_commits(entries: list[TapeEntry]) -> list[str]:
    """Return commit subject lines from inline ``git commit -m`` bash calls."""
    commits: list[str] = []
    for name, args in _iter_tool_calls(entries):
        if name not in _BASH_TOOLS:
            continue
        cmd = _cmd_of(args)
        if not cmd:
            continue
        for match in _COMMIT_RE.finditer(cmd):
            subject = match.group(2).splitlines()[0].strip()
            if subject:
                commits.append(subject[:_LINE_CHARS])
    return _dedup(commits)


def extract_goal(entries: list[TapeEntry]) -> list[str]:
    """Distil the session goal from the first user turn."""
    for entry in entries:
        if _entry_kind(entry) != TapeEntryKind.USER:
            continue
        content = str(entry.payload.get("content", "")).strip()
        if not content:
            continue
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        return [line[:_LINE_CHARS] for line in lines[:_GOAL_CAP]]
    return []


def extract_outstanding(entries: list[TapeEntry]) -> list[str]:
    """Best-effort open-item detection (blocker/error lines). Volatile.

    Deterministically detecting "an unanswered question" is hard; this only
    surfaces blocker/error-shaped lines and is intentionally fresh-only.
    """
    found: list[str] = []
    for entry in entries:
        kind = _entry_kind(entry)
        if kind == TapeEntryKind.ASSISTANT:
            message = entry.payload.get("message")
            text = message.get("content") if isinstance(message, dict) else ""
        elif kind == TapeEntryKind.TOOL_RESULT:
            text = entry.payload.get("content", "")
        else:
            continue
        for line in str(text or "").splitlines():
            stripped = line.strip()
            if stripped and _BLOCKER_RE.search(stripped):
                found.append(stripped[:_LINE_CHARS])
    return _dedup(found)[-_OUTSTANDING_CAP:]


def extract_sections(entries: list[TapeEntry]) -> Sections:
    """Extract all dimensions from one slice of entries (no merge)."""
    modified, created, read = extract_files(entries)
    return Sections(
        goal=extract_goal(entries),
        modified=modified,
        created=created,
        read=read,
        commits=extract_commits(entries),
        outstanding=extract_outstanding(entries),
    )


def extract_manifest(entries: list[TapeEntry]) -> str:
    """Render the deterministic file/commit manifest for the LLM hedge.

    Returns ``""`` when nothing was touched, so the caller appends nothing.
    """
    modified, created, read = extract_files(entries)
    commits = extract_commits(entries)
    if not (modified or created or read or commits):
        return ""
    lines = ["[Files And Changes]"]
    lines.extend(_render_file_lines(modified, created, read))
    if commits:
        lines.append("")
        lines.append("[Commits]")
        lines.extend(f"- {c}" for c in commits[:_COMMIT_CAP])
    return "\n".join(lines)


def _render_file_lines(
    modified: list[str], created: list[str], read: list[str]
) -> list[str]:
    lines: list[str] = []
    for label, paths in (("Modified", modified), ("Created", created), ("Read", read)):
        if not paths:
            continue
        shown = paths[:_FILE_CAP]
        suffix = f" (+{len(paths) - _FILE_CAP} more)" if len(paths) > _FILE_CAP else ""
        lines.append(f"- {label}: {', '.join(shown)}{suffix}")
    return lines


def render_sections(sections: Sections) -> str:
    """Render :class:`Sections` to the bracketed-section text format."""
    blocks: list[str] = []
    if sections.goal:
        blocks.append(
            "[Session Goal]\n" + "\n".join(f"- {g}" for g in sections.goal[:_GOAL_CAP])
        )
    file_lines = _render_file_lines(sections.modified, sections.created, sections.read)
    if file_lines:
        blocks.append("[Files And Changes]\n" + "\n".join(file_lines))
    if sections.commits:
        blocks.append(
            "[Commits]\n" + "\n".join(f"- {c}" for c in sections.commits[:_COMMIT_CAP])
        )
    if sections.outstanding:
        blocks.append(
            "[Outstanding Context]\n"
            + "\n".join(f"- {o}" for o in sections.outstanding[:_OUTSTANDING_CAP])
        )
    return "\n\n".join(blocks)


# --- cross-compaction merge --------------------------------------------------

_FILE_LINE_RE = re.compile(r"-\s*(Modified|Created|Read):\s*(.+)")


def parse_sections(text: str | None) -> Sections:
    """Parse a previously rendered summary back into :class:`Sections`.

    Tolerant: unknown lines are ignored. A ``(+N more)`` suffix is stripped (the
    elided paths are unrecoverable from text, which is the documented bound).
    """
    sections = Sections()
    if not text:
        return sections
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        header = line.lower()
        if header.startswith("[session goal]"):
            current = "goal"
            continue
        if header.startswith("[files and changes]"):
            current = "files"
            continue
        if header.startswith("[commits]"):
            current = "commits"
            continue
        if header.startswith("[outstanding context]"):
            current = "outstanding"
            continue
        if current == "files":
            match = _FILE_LINE_RE.match(line)
            if not match:
                continue
            category, rest = match.group(1), match.group(2)
            rest = re.sub(r"\s*\(\+\d+ more\)\s*$", "", rest)
            paths = [p.strip() for p in rest.split(",") if p.strip()]
            target = {"Modified": sections.modified, "Created": sections.created}.get(
                category, sections.read
            )
            target.extend(paths)
        elif current and line.startswith("- "):
            getattr(sections, current).append(line[2:].strip())
    return sections


def merge_sections(previous: Sections, fresh: Sections) -> Sections:
    """Merge a previous summary with a fresh extraction.

    Sticky sections (goal, commits, files) union+dedup then cap, keeping the
    newest beyond the cap. ``outstanding`` is volatile: fresh replaces previous.
    Files keep Modified∩Created disjoint with Modified winning.
    """
    modified = _dedup([*previous.modified, *fresh.modified])
    modified_set = set(modified)
    created = [
        p for p in _dedup([*previous.created, *fresh.created]) if p not in modified_set
    ]
    touched = modified_set | set(created)
    read = [p for p in _dedup([*previous.read, *fresh.read]) if p not in touched]
    return Sections(
        goal=_dedup([*previous.goal, *fresh.goal])[-_GOAL_CAP:],
        modified=modified,
        created=created,
        read=read,
        commits=_dedup([*previous.commits, *fresh.commits])[-_COMMIT_CAP:],
        outstanding=fresh.outstanding,  # volatile — fresh only
    )


class ExtractCompactor:
    """Zero-LLM compactor: extract structured sections, merge across compactions."""

    async def summarize(
        self,
        entries: list[TapeEntry],
        *,
        previous_summary: str | None,
    ) -> str:
        fresh = extract_sections(entries)
        merged = merge_sections(parse_sections(previous_summary), fresh)
        rendered = render_sections(merged)
        return rendered or "(no extractable facts)"


__all__ = [
    "ExtractCompactor",
    "Sections",
    "completed_file_effects",
    "extract_commits",
    "extract_files",
    "extract_goal",
    "extract_manifest",
    "extract_outstanding",
    "extract_sections",
    "iter_written_paths",
    "merge_sections",
    "parse_sections",
    "render_sections",
]
