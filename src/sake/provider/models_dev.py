"""Lazy, fail-soft loader for the bundled models.dev snapshot."""

from __future__ import annotations

import json
import logging
from functools import cache
from importlib import resources

log = logging.getLogger(__name__)

_PACKAGE = "sake.provider.model_data"
_FILE = "models_dev.json"


@cache
def load_models_dev() -> dict[str, dict[str, object]]:
    """Read the bundled snapshot once. Missing/malformed data yields ``{}``."""
    try:
        text = resources.files(_PACKAGE).joinpath(_FILE).read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
        log.warning("models.dev snapshot not found (%s); falling back to empty", exc)
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        log.warning("models.dev snapshot is malformed (%s); falling back to empty", exc)
        return {}
    if not isinstance(data, dict):
        log.warning("models.dev snapshot is not a dict; falling back to empty")
        return {}
    return {
        model_id: entry
        for model_id, entry in data.items()
        if isinstance(model_id, str) and isinstance(entry, dict)
    }


def clear_models_dev_cache() -> None:
    """Drop the cached snapshot; the next load re-reads the bundle."""
    load_models_dev.cache_clear()
