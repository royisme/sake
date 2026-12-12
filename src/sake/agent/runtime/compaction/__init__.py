"""Swappable, layered tape compaction (see ``docs/design/compaction-strategies.md``)."""

from sake.agent.runtime.compaction.base import Compactor
from sake.agent.runtime.compaction.extract import (
    ExtractCompactor,
    Sections,
    extract_manifest,
    extract_sections,
    merge_sections,
)
from sake.agent.runtime.compaction.llm import LLMCompactor, render_transcript

__all__ = [
    "Compactor",
    "ExtractCompactor",
    "LLMCompactor",
    "Sections",
    "extract_manifest",
    "extract_sections",
    "merge_sections",
    "render_transcript",
]
