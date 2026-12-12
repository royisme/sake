"""Lightweight media attachment metadata carried across sessions and providers."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

SUPPORTED_IMAGE_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
    }
)


def format_byte_size(size_bytes: int | None) -> str:
    """Format a byte count into a short human-readable string."""
    if size_bytes is None or size_bytes < 0:
        return ""
    if size_bytes < 1024:
        return f"{size_bytes}B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.0f}KB"
    return f"{size_bytes / (1024 * 1024):.1f}MB"


class ImageAttachment(BaseModel):
    """Reference to an image stored on disk (never embeds base64 in transcripts)."""

    path: str
    media_type: str
    name: str = ""
    size_bytes: int | None = None
    width: int | None = None
    height: int | None = None
    sha256: str | None = None

    @property
    def display_name(self) -> str:
        """Return the short filename shown in UI chips and placeholders."""
        if self.name:
            return self.name
        return Path(self.path).name or "image"

    def summary_details(self) -> str:
        """Return compact dimension/size details, e.g. ``1280x720, 42KB``."""
        parts: list[str] = []
        if self.width and self.height:
            parts.append(f"{self.width}x{self.height}")
        size_label = format_byte_size(self.size_bytes)
        if size_label:
            parts.append(size_label)
        return ", ".join(parts)

    def placeholder_text(self, *, reason: str | None = None) -> str:
        """Return a concise text fallback for logs, compaction, or non-vision models."""
        details = self.summary_details()
        core = f"{self.display_name} ({details})" if details else self.display_name
        if reason:
            return f"[Image omitted: {core} — {reason}]"
        return f"[Image: {core}]"
