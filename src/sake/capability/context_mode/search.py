"""FTS query building, snippet clipping, and RRF fusion for context search."""

from __future__ import annotations

from collections.abc import Sequence

SNIPPET_MAX_BYTES = 800
RRF_K = 60


def build_fts_query(raw: str) -> str:
    """Quote every whitespace token for FTS5 ``MATCH``, joined with ``OR``."""
    tokens = [tok.replace("\x00", "").replace('"', '""') for tok in raw.split()]
    tokens = [tok for tok in tokens if tok]
    return " OR ".join(f'"{tok}"' for tok in tokens)


def extract_short_tokens(raw: str) -> list[str]:
    """Return tokens too short for trigram (< 3 chars) needing ``instr``."""
    seen: list[str] = []
    for token in raw.split():
        cleaned = token.strip('"').replace("\x00", "")
        if 1 <= len(cleaned) < 3 and cleaned not in seen:
            seen.append(cleaned)
    return seen


def _clip_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def clip_snippet(content: str, query: str, max_bytes: int = SNIPPET_MAX_BYTES) -> str:
    """Center a UTF-8 safe snippet on the first query-token match."""
    lowered = content.lower()
    start = -1
    match_len = 0
    for token in query.split():
        token = token.strip('"').replace("\x00", "")
        if not token:
            continue
        position = lowered.find(token.lower())
        if position >= 0 and (start < 0 or position < start):
            start, match_len = position, len(token)
    if start < 0:
        return _clip_utf8(content, max_bytes)
    budget = max(0, max_bytes - len(content[start : start + match_len].encode()))
    headroom = budget // 2
    tailroom = budget - headroom
    left = content[:start]
    left_bytes = len(left.encode("utf-8"))
    if left_bytes > headroom:
        left = left.encode("utf-8")[left_bytes - headroom :].decode(
            "utf-8", errors="ignore"
        )
    right = content[start + match_len :]
    right = _clip_utf8(right, tailroom)
    middle = content[start : start + match_len]
    snippet = f"{left}{middle}{right}"
    if len(snippet.encode("utf-8")) > max_bytes:
        snippet = _clip_utf8(snippet, max_bytes)
    return snippet


def fuse_rrf(
    ranked_lists: Sequence[Sequence[int]], k: int = RRF_K
) -> list[tuple[int, float]]:
    """Fuse ranked id lists with reciprocal-rank fusion."""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
