"""Shared token estimation for runtime projections and evaluator evidence."""

import math
from functools import lru_cache
from typing import Any


def estimate_text_tokens(text: str, model: str | None) -> int:
    """Estimate text tokens with an available tokenizer or multilingual fallback."""
    if not text:
        return 0
    tiktoken_count = _count_with_tiktoken(text, model)
    if tiktoken_count is not None:
        return tiktoken_count
    if text.isascii():
        return max(1, math.ceil(len(text) / 4))
    ascii_count = sum(1 for ch in text if ord(ch) < 128)
    return max(1, math.ceil(ascii_count / 4) + (len(text) - ascii_count))


def _count_with_tiktoken(text: str, model: str | None) -> int | None:
    encoding = _tiktoken_encoding(model)
    if encoding is None:
        return None
    return len(encoding.encode(text))


@lru_cache(maxsize=64)
def _tiktoken_encoding(model: str | None) -> Any | None:
    if not _looks_like_openai_model(model):
        return None
    try:
        import tiktoken  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        return tiktoken.encoding_for_model(model or "")
    except Exception:
        try:
            return tiktoken.get_encoding("o200k_base")
        except Exception:
            return None


def _looks_like_openai_model(model: str | None) -> bool:
    if model is None:
        return False
    return model.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4", "o5"))
