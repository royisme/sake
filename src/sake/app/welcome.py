"""Welcome-screen content: version, captions, and changelog helpers."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

WORDMARK = "s a k e"
OPEN_CAPTION = "開酒 · open"
POUR_CAPTION = "乾杯 · cheers"


def app_version() -> str:
    """Return the installed sake version, or ``dev`` if not packaged."""
    try:
        return version("sake")
    except PackageNotFoundError:  # pragma: no cover - only in non-installed runs
        return "dev"


def format_version_tag(ver: str | None = None) -> str:
    """Format a compact version tag like ``v0.1.0`` or ``dev``."""
    raw = (app_version() if ver is None else ver).strip() or "dev"
    if raw == "dev" or raw.startswith("v"):
        return raw
    return f"v{raw}"


def load_changelog_text() -> str:
    """Find and read the repo ``changelog.md`` by walking up from this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "changelog.md"
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    return ""


def recent_changelog(text: str, max_versions: int = 1, max_entries: int = 5) -> str:
    """Return the first version block(s), capped at ``max_entries`` bullets."""
    lines = text.splitlines()
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in lines:
        if line.startswith("## "):
            if current is not None:
                blocks.append(current)
            current = [line]
        elif current is not None:
            current.append(line)
    if current is not None:
        blocks.append(current)
    out: list[str] = []
    entries = 0
    for block in blocks[:max_versions]:
        out.append(block[0])
        for line in block[1:]:
            if not line.startswith("- "):
                continue
            if entries >= max_entries:
                break
            out.append(line)
            entries += 1
        if entries >= max_entries:
            break
    return "\n".join(out).strip()


def format_changelog_view(
    text: str | None = None,
    *,
    max_versions: int = 2,
    max_entries: int = 10,
) -> str:
    """Format recent changelog entries for on-demand ``/changelog`` display."""
    raw = load_changelog_text() if text is None else text
    excerpt = recent_changelog(raw, max_versions=max_versions, max_entries=max_entries)
    if not excerpt:
        return "No changelog entries found."
    return f"Recent changes:\n{excerpt}"


def welcome_banner(
    version: str,
    changelog: str = "",
    *,
    workspace: str | None = None,
    model: str | None = None,
    compact: bool = False,
    mode: str = "pour",
) -> str:
    """Minimal sake welcome text; pixel art is rendered by the TUI motion layer."""
    del changelog, workspace, model, compact
    caption = OPEN_CAPTION if mode == "open" else POUR_CAPTION
    return f"{WORDMARK}  {format_version_tag(version)}\n{caption}"


def goodbye_banner(
    title: str | None, session_id: str | None, *, inline: bool = False
) -> str:
    """Compact exit summary with session label and copy-paste resume command."""
    label = (title or "").strip() or "session"
    if len(label) > 50:
        label = label[:49] + "…"
    lines = ["清  sake  ·  乾杯", f"Session  {label}"]
    if session_id:
        command = "sake --inline" if inline else "sake"
        lines.append(f"Resume   {command} --resume {session_id}")
    return "\n".join(lines)


def exit_banner(runtime: Any | None, *, inline: bool = False) -> str | None:
    """Farewell for the shell after exit, or ``None`` with nothing to resume."""
    if runtime is None or not any(
        entry.kind_value in ("user", "assistant")
        for entry in runtime.record.tape.entries
    ):
        return None
    meta = runtime.record.meta
    return goodbye_banner(meta.title, meta.id, inline=inline)
