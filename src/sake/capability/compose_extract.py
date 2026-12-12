"""Extract the bundled compose skills to disk (C4).

The compose skills ship as package data under
``sake.capability.compose_bundle``. We extract them to a per-user data dir
on first run so two things work:

1. The ``read`` tool can open them by absolute path (the model often
   wants the full body, not just the menu).
2. User / project skills with the same name override the bundled copy
   (last-wins precedence in ``discover_skills``).

Idempotent: the ``.extracted`` marker per ``<version>`` holds a content
fingerprint of the bundle, so an unchanged bundle short-circuits the
re-extract while a changed one overwrites in place. Versioned by
``sake.__version__`` so an upgrade re-extracts under a fresh directory
without disturbing the old one.

See ``docs/tasks/compose-mode-plan.md`` §C4.
"""

from __future__ import annotations

import hashlib
import logging
import os
from importlib import resources
from pathlib import Path

from sake.config import config_dir

log = logging.getLogger(__name__)

_BUNDLE_PACKAGE = "sake.capability.compose_bundle"
_MARKER_NAME = ".extracted"


def _bundle_version() -> str:
    """Return the version key for the extraction directory.

    Uses ``sake.__version__`` when available; falls back to ``dev`` so
    an editable install without metadata still extracts somewhere
    deterministic.
    """
    try:
        from sake import __version__ as v  # type: ignore[attr-defined]

        return v
    except (ImportError, AttributeError):
        return "dev"


def _walk_traversable(root, prefix: str = "") -> list[tuple[str, object]]:
    """Yield ``(relative_path, traversable)`` for every file under ``root``.

    ``importlib.resources.Traversable`` has no ``rglob``; walk manually.
    Skip ``__pycache__`` dirs and ``__init__.py`` files (Python package
    machinery, not skill content).
    """
    out: list[tuple[str, object]] = []
    for entry in root.iterdir():
        name = entry.name
        if name == "__pycache__":
            continue
        rel = f"{prefix}{name}" if not prefix else f"{prefix}/{name}"
        if entry.is_dir():
            out.extend(_walk_traversable(entry, rel))
            continue
        if name == "__init__.py":
            continue
        if entry.is_file():
            out.append((rel, entry))
    return out


def _iter_bundle_files() -> list[tuple[str, str]]:
    """Return ``[(relative_path, content), ...]`` for every file in the bundle.

    Walks the package via ``importlib.resources``. Returns ``[]`` if the
    package is missing (packaging bug — logged, not raised).
    """
    try:
        root = resources.files(_BUNDLE_PACKAGE)
    except (ModuleNotFoundError, FileNotFoundError) as exc:
        log.warning(
            "compose bundle package %s not found (%s); skipping extraction",
            _BUNDLE_PACKAGE,
            exc,
        )
        return []
    out: list[tuple[str, str]] = []
    for rel, entry in _walk_traversable(root):
        try:
            content = entry.read_text(encoding="utf-8")  # type: ignore[attr-defined]
        except (OSError, UnicodeDecodeError) as exc:
            log.warning("skipping bundle file %s (%s)", rel, exc)
            continue
        out.append((rel, content))
    return out


def _bundle_fingerprint(files: list[tuple[str, str]]) -> str:
    """Content hash of the bundle; a changed bundle must re-extract."""
    digest = hashlib.sha256()
    for rel, content in sorted(files):
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _read_marker(marker: Path) -> str | None:
    try:
        return marker.read_text(encoding="utf-8").strip() or None
    except (OSError, UnicodeDecodeError):
        return None


def extract_compose_bundle(*, version: str | None = None) -> Path:
    """Materialise the bundled compose skills under ``~/.sake/compose/<version>``.

    Returns the directory containing the extracted skills. Idempotent:
    once the ``.extracted`` marker's fingerprint matches the bundled
    content, returns immediately; a bundle whose content changed is
    re-extracted over the same directory. Creates the directory tree
    fresh each version so an upgrade doesn't inherit stale files from a
    prior release.
    """
    ver = version or _bundle_version()
    root = config_dir() / "compose" / ver
    marker = root / _MARKER_NAME
    files = _iter_bundle_files()
    fingerprint = _bundle_fingerprint(files)
    if _read_marker(marker) == fingerprint:
        return root

    if not files:
        # Nothing bundled yet (e.g. C5 not landed). Return the empty
        # root so callers can treat the path uniformly; discovery will
        # find no skills there.
        root.mkdir(parents=True, exist_ok=True)
        marker.write_text(fingerprint, encoding="utf-8")
        return root

    # Write all files first, then the marker — partial extracts
    # are retried on the next run (marker still stale or absent).
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    marker.write_text(fingerprint, encoding="utf-8")
    log.info(
        "extracted compose bundle (%d files) to %s, version %s",
        len(files),
        root,
        ver,
    )
    return root


def compose_bundle_disabled() -> bool:
    """``True`` when the user opted out of compose skills via env."""
    return os.environ.get("SAKE_DISABLE_COMPOSE_SKILLS", "").lower() in (
        "1",
        "true",
        "yes",
    )


__all__ = [
    "compose_bundle_disabled",
    "extract_compose_bundle",
]
