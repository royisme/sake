"""Pure-function read/write security gate for file-backed agent memory."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from sake.agent.memory.types import MemoryEntry
from sake.redact import redact_text

MAX_SLUG_LEN = 64
MAX_RUN_ID_LEN = 128
MAX_OBJECTIVE_LEN = 160
MAX_TAGS = 8
MAX_TAG_LEN = 32
MAX_FACT_LEN = 2000
MAX_JOURNAL_NOTE_BYTES = 4096
MAX_JOURNAL_OBJECTIVE_LEN = 256
MAX_LESSON_FILE_BYTES = 65536

_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SOURCE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
_WINDOWS_RESERVED = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{n}" for n in range(1, 10)),
        *(f"LPT{n}" for n in range(1, 10)),
    }
)
_PROTOCOL_TAG_RE = re.compile(
    r"<(?:/?(?:system-reminder|system|skill|tool_call|tool_result|"
    r"function_calls|invoke|parameter|memory-context|instructions|"
    r"antml:[a-z0-9_:-]+))(?:\s[^>]*)?/?>",
    re.IGNORECASE,
)
_CHAT_TEMPLATE_RE = re.compile(r"<\|[^|\n>]{1,64}\|>")


@dataclass(frozen=True)
class SanitizedLesson:
    """Validated and sanitized lesson fields ready for persistence."""

    slug: str
    objective: str
    fact: str
    tags: list[str]
    findings: list[str]


def validate_slug(slug: str) -> str:
    """Return normalized lesson slug or raise ``ValueError`` on unsafe input."""
    if _has_control_or_invisible(slug):
        msg = f"invalid lesson slug: {slug!r}"
        raise ValueError(msg)
    normalized = slug.strip()
    if (
        not normalized
        or len(normalized) > MAX_SLUG_LEN
        or ".." in normalized
        or normalized.endswith(".")
        or not _SLUG_RE.fullmatch(normalized)
        or normalized.split(".", 1)[0].upper() in _WINDOWS_RESERVED
    ):
        msg = f"invalid lesson slug: {slug!r}"
        raise ValueError(msg)
    return normalized


def validate_run_id(run_id: str) -> str:
    """Return validated journal filename stem or raise ``ValueError``."""
    if (
        _has_control_or_invisible(run_id)
        or not run_id
        or len(run_id) > MAX_RUN_ID_LEN
        or ".." in run_id
        or run_id.endswith(".")
        or not _SLUG_RE.fullmatch(run_id)
        or run_id.split(".", 1)[0].upper() in _WINDOWS_RESERVED
    ):
        msg = f"invalid run_id: {run_id!r}"
        raise ValueError(msg)
    return run_id


def validate_source(source: str | None) -> str | None:
    """Validate optional lesson source identifier (e.g. ``auto``, ``dream``)."""
    if source is None:
        return None
    if sanitize_read_line(source) != source or not _SOURCE_RE.fullmatch(source):
        msg = f"invalid lesson source: {source!r}"
        raise ValueError(msg)
    return source


def content_hash(text: str) -> str:
    """Return deterministic 16-hex-char SHA-256 digest of normalized ``text``."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def ensure_confined_file(root: Path, path: Path) -> Path:
    """Reject symlinks within ``root`` and any path resolving outside ``root``."""
    resolved_root = root.resolve()
    cur = path
    while True:
        if cur.is_symlink():
            msg = f"symlink not allowed in memory store: {cur}"
            raise ValueError(msg)
        if cur == root or cur == cur.parent:
            break
        cur = cur.parent
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_root):
        msg = f"memory path escapes store root: {path}"
        raise ValueError(msg)
    return resolved_path


def scan_and_sanitize(text: str, *, multiline: bool = True) -> tuple[str, list[str]]:
    """Apply R1-R4 sanitization and return ``(cleaned_text, finding_codes)``."""
    findings: list[str] = []
    normalized = text.replace("\r\n", "\n")

    cleaned, had_invisible = _strip_invisible(normalized)
    if had_invisible:
        findings.append("invisible_chars")

    if multiline:
        cleaned, had_control = _strip_control_multiline(cleaned)
    else:
        cleaned, had_control = _collapse_single_line(cleaned)
    if had_control:
        findings.append("control_chars")

    cleaned, had_tags = _neutralize_protocol_tags(cleaned)
    if had_tags:
        findings.append("protocol_tags")

    redacted = redact_text(cleaned)
    if redacted != cleaned:
        findings.append("secrets")

    return redacted, findings


def sanitize_read_text(text: str) -> str:
    """Sanitize multi-line memory text on read."""
    return scan_and_sanitize(text, multiline=True)[0]


def sanitize_read_line(text: str) -> str:
    """Sanitize single-line memory metadata on read."""
    return scan_and_sanitize(text, multiline=False)[0].strip()


def sanitize_write_lesson(
    slug: str,
    objective: str,
    fact: str,
    tags: list[str] | None = None,
) -> SanitizedLesson:
    """Validate and sanitize all lesson fields before writing to disk."""
    clean_slug = validate_slug(slug)
    if _has_control_chars(objective):
        msg = "lesson objective must not contain control characters or newlines"
        raise ValueError(msg)
    clean_objective, obj_findings = scan_and_sanitize(objective, multiline=False)
    clean_objective = clean_objective.strip()
    if len(clean_objective) > MAX_OBJECTIVE_LEN:
        msg = f"lesson objective exceeds {MAX_OBJECTIVE_LEN} characters"
        raise ValueError(msg)

    raw_tags = list(tags) if tags is not None else []
    if len(raw_tags) > MAX_TAGS:
        msg = f"lesson tags exceed {MAX_TAGS} items"
        raise ValueError(msg)

    clean_tags: list[str] = []
    tag_findings: list[str] = []
    for raw_tag in raw_tags:
        if _has_control_chars(raw_tag):
            msg = "lesson tag must not contain control characters or newlines"
            raise ValueError(msg)
        clean_tag, t_findings = scan_and_sanitize(raw_tag, multiline=False)
        clean_tag = clean_tag.strip()
        if not clean_tag:
            msg = "lesson tag must not be empty"
            raise ValueError(msg)
        if len(clean_tag) > MAX_TAG_LEN:
            msg = f"lesson tag exceeds {MAX_TAG_LEN} characters"
            raise ValueError(msg)
        clean_tags.append(clean_tag)
        tag_findings.extend(t_findings)

    clean_fact, fact_findings = scan_and_sanitize(fact, multiline=True)
    clean_fact = clean_fact.strip()
    if len(clean_fact) > MAX_FACT_LEN:
        msg = f"lesson fact exceeds {MAX_FACT_LEN} characters"
        raise ValueError(msg)

    findings = list(dict.fromkeys([*obj_findings, *tag_findings, *fact_findings]))
    return SanitizedLesson(
        slug=clean_slug,
        objective=clean_objective,
        fact=clean_fact,
        tags=clean_tags,
        findings=findings,
    )


def sanitize_write_journal(entry: MemoryEntry) -> MemoryEntry:
    """Validate ``run_id`` and sanitize/truncate short-term journal fields."""
    clean_run_id = validate_run_id(entry.run_id)
    clean_objective = scan_and_sanitize(entry.objective, multiline=False)[0].strip()
    clean_objective = clean_objective[:MAX_JOURNAL_OBJECTIVE_LEN]
    clean_note = _truncate_utf8(
        scan_and_sanitize(entry.note, multiline=True)[0].strip(),
        MAX_JOURNAL_NOTE_BYTES,
    )
    clean_tags: list[str] = []
    for raw_tag in entry.tags[:MAX_TAGS]:
        tag = scan_and_sanitize(raw_tag, multiline=False)[0].strip()[:MAX_TAG_LEN]
        if tag:
            clean_tags.append(tag)
    return entry.model_copy(
        update={
            "run_id": clean_run_id,
            "objective": clean_objective,
            "note": clean_note,
            "tags": clean_tags,
        }
    )


def _is_invisible(char: str) -> bool:
    return unicodedata.category(char) == "Cf" or 0xE0000 <= ord(char) <= 0xE007F


def _has_control_chars(text: str) -> bool:
    return any(unicodedata.category(char) == "Cc" for char in text)


def _has_control_or_invisible(text: str) -> bool:
    return any(
        unicodedata.category(char) == "Cc" or _is_invisible(char) for char in text
    )


def _strip_invisible(text: str) -> tuple[str, bool]:
    kept = [char for char in text if not _is_invisible(char)]
    if len(kept) == len(text):
        return text, False
    return "".join(kept), True


def _strip_control_multiline(text: str) -> tuple[str, bool]:
    kept = [
        char
        for char in text
        if char in ("\n", "\t") or unicodedata.category(char) != "Cc"
    ]
    if len(kept) == len(text):
        return text, False
    return "".join(kept), True


def _collapse_single_line(text: str) -> tuple[str, bool]:
    changed = False
    out: list[str] = []
    for char in text:
        if char in ("\r", "\n", "\t"):
            out.append(" ")
            changed = True
        elif unicodedata.category(char) == "Cc":
            changed = True
        else:
            out.append(char)
    if not changed:
        return text, False
    return "".join(out), True


def _neutralize_protocol_tags(text: str) -> tuple[str, bool]:
    changed = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal changed
        changed = True
        return "\u2039" + match.group(0)[1:]

    updated = _PROTOCOL_TAG_RE.sub(_replace, text)
    updated = _CHAT_TEMPLATE_RE.sub(_replace, updated)
    return updated, changed


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")
