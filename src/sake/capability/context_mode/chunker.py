"""Markdown-aware text chunking for the context-mode index."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHUNK_BYTES = 4096
MAX_HEADING_CHARS = 120

_HEADING_LINE = re.compile(r"^#{1,6}\s+.*$")
_FENCE = "```"


@dataclass(frozen=True)
class TextChunk:
    """One indexed slice of a source text, tagged with its heading."""

    index: int
    heading: str
    content: str


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _clip_heading(heading: str) -> str:
    clean = " ".join(heading.split())
    if len(clean) <= MAX_HEADING_CHARS:
        return clean
    return clean[: MAX_HEADING_CHARS - 1] + "…"


def _split_oversized(text: str, max_bytes: int) -> list[str]:
    """Split ``text`` at UTF-8 safe boundaries into <= ``max_bytes`` pieces."""
    pieces: list[str] = []
    current = ""
    for char in text:
        if current and _utf8_len(current + char) > max_bytes:
            pieces.append(current)
            current = char
        else:
            current += char
    if current:
        pieces.append(current)
    return pieces or [""]


def _blocks_by_heading(text: str) -> list[tuple[str, list[str]]]:
    """Parse fence state first, then split on headings outside fences.

    Flushes prose preceding a fence as its own block so fitting fenced code
    blocks stay whole across chunk boundaries.
    """
    segments: list[tuple[str, list[str]]] = []
    heading = ""
    blocks: list[str] = []
    prose: list[str] = []
    fence: list[str] = []
    in_fence = False

    def flush_prose() -> None:
        if prose:
            blocks.append("".join(prose))
            prose.clear()

    def flush_segment() -> None:
        flush_prose()
        if fence:
            blocks.append("".join(fence))
            fence.clear()
        if blocks:
            segments.append((heading, list(blocks)))
            blocks.clear()

    for line in text.splitlines(keepends=True):
        is_fence_line = line.lstrip().startswith(_FENCE)
        if in_fence:
            fence.append(line)
            if is_fence_line:
                blocks.append("".join(fence))
                fence.clear()
                in_fence = False
            continue
        if is_fence_line:
            flush_prose()
            fence.append(line)
            in_fence = True
            continue
        if _HEADING_LINE.match(line.rstrip("\r\n")):
            flush_segment()
            heading = _clip_heading(line)
            prose.append(line)
        else:
            prose.append(line)
    flush_segment()
    return segments or [("", [text])]


def chunk_text(text: str, max_bytes: int = MAX_CHUNK_BYTES) -> list[TextChunk]:
    """Chunk ``text`` heading-aware, preserving fences, UTF-8 safe."""
    if not text:
        return []
    chunks: list[TextChunk] = []

    def emit(heading: str, piece: str) -> None:
        chunks.append(TextChunk(index=len(chunks), heading=heading, content=piece))

    for heading, raw_blocks in _blocks_by_heading(text):
        pieces: list[str] = []
        for block in raw_blocks:
            if _utf8_len(block) <= max_bytes:
                pieces.append(block)
            else:
                pieces.extend(_split_oversized(block, max_bytes))
        buffer = ""
        for piece in pieces:
            if buffer and _utf8_len(buffer + piece) > max_bytes:
                emit(heading, buffer)
                buffer = piece
            else:
                buffer += piece
        if buffer:
            emit(heading, buffer)
    return chunks
