"""``/cache`` — render prompt-cache efficiency for the session or lifetime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.app.extensions.builtins.cache_efficiency import (
    STATE_FILENAME,
    aggregate_records,
    extract_records,
    load_state,
    merge_models,
    render_report,
)

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession


def _lifetime_report(runtime: AgentSession) -> str | None:
    manager = getattr(runtime, "extension_manager", None)
    contexts = getattr(manager, "contexts", None) or []
    for ctx in contexts:
        if getattr(ctx, "name", None) == "cache_efficiency":
            # _storage_dir avoids the mkdir side effect of the public
            # storage_dir property on this read-only path.
            base = getattr(ctx, "_storage_dir", None)
            if base is None:
                return None
            models = merge_models(load_state(base / STATE_FILENAME))
            if models:
                return render_report(models, scope="lifetime, this workspace")
            return None
    return None


def cache_view(runtime: AgentSession, *, lifetime: bool = False) -> str:
    """Format cache-efficiency stats; live from tape unless ``lifetime``."""
    if lifetime:
        return _lifetime_report(runtime) or (
            "No lifetime cache data yet — it accumulates as runs finish "
            "with the cache_efficiency extension enabled."
        )
    try:
        entries = runtime.record.tape.entries
    except Exception:
        return "No usage recorded yet this session."
    records = extract_records(entries)
    if not records:
        return (
            "No usage recorded yet this session — /cache needs at least "
            "one completed model call."
        )
    return render_report(
        aggregate_records(records), scope="this session", records=records
    )
