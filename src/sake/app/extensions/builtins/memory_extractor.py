"""Built-in extension: background memory candidate extraction via ``side_query``."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from sake import config
from sake.agent.harness.memory_flow import auto_memory_eligible
from sake.agent.memory.candidates import CandidateStore
from sake.agent.memory.gate import sanitize_read_text
from sake.agent.runtime.events import RuntimeEvent
from sake.agent.runtime.surface import AUTO_INJECTED_SOURCES, injected_user_sources
from sake.agent.runtime.tape import TapeEntryKind
from sake.app.extensions.models import ExtensionAPI, ExtensionContext

logger = logging.getLogger(__name__)

_USER_MAX_CHARS = 2000
_ASSISTANT_MAX_CHARS = 4000
_MAX_CANDIDATES = 3
_MAX_ANCHORS = 256
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_PROMPT_TEMPLATE = (
    "Extract up to 3 durable, project-reusable engineering facts or lessons "
    "from this turn.\n"
    "Ignore transient status, greetings, or turn-specific trivia.\n"
    "Reply with JSON only:\n"
    '{{"candidates": [{{"slug": "short-kebab-slug", "objective": "when this applies", '
    '"fact": "concise durable fact", "tags": ["tag"]}}]}}\n'
    'If nothing worth remembering occurred, reply: {{"candidates": []}}\n\n'
    "User:\n{user_text}\n\n"
    "Assistant:\n{assistant_text}"
)


def _extract_turn_snapshot(tape: Any) -> tuple[int, str, str] | None:
    lineage = tape.lineage() if tape is not None else []
    if not lineage:
        return None
    raw_entries = getattr(tape, "entries", lineage)
    injected = injected_user_sources(raw_entries, {entry.id for entry in lineage})

    user_idx: int | None = None
    anchor: int | None = None
    user_text = ""
    for idx in range(len(lineage) - 1, -1, -1):
        entry = lineage[idx]
        if (
            entry.kind_value != TapeEntryKind.USER
            or injected.get(entry.id) in AUTO_INJECTED_SOURCES
        ):
            continue
        content = entry.payload.get("content")
        if isinstance(content, str) and content.strip():
            cleaned = sanitize_read_text(content).strip()[:_USER_MAX_CHARS].strip()
            if not cleaned:
                return None
            user_idx = idx
            anchor = int(entry.id)
            user_text = cleaned
            break

    if user_idx is None or anchor is None:
        return None

    assistant_text = ""
    for idx in range(len(lineage) - 1, user_idx, -1):
        entry = lineage[idx]
        if entry.kind_value != TapeEntryKind.ASSISTANT:
            continue
        message = entry.payload.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str) and content.strip():
            cleaned = sanitize_read_text(content).strip()[:_ASSISTANT_MAX_CHARS].strip()
            if not cleaned:
                return None
            assistant_text = cleaned
            break

    if not assistant_text:
        return None
    return anchor, user_text, assistant_text


def _parse_candidates(raw: str) -> list[tuple[str, str, str, list[str]]]:
    fenced = _FENCE_RE.search(raw)
    body = fenced.group(1) if fenced else raw.strip()
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        logger.debug("memory_extractor ignored invalid JSON: %s", exc)
        return []
    if not isinstance(parsed, dict) or not isinstance(parsed.get("candidates"), list):
        return []

    valid: list[tuple[str, str, str, list[str]]] = []
    for item in parsed["candidates"]:
        if not isinstance(item, dict):
            continue
        slug = item.get("slug")
        objective = item.get("objective")
        fact = item.get("fact")
        raw_tags = item.get("tags")
        tags = [] if raw_tags is None else raw_tags
        if (
            not isinstance(slug, str)
            or not isinstance(objective, str)
            or not isinstance(fact, str)
        ):
            continue
        if not slug.strip() or not objective.strip() or not fact.strip():
            continue
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            continue
        valid.append((slug, objective, fact, list(tags)))
    return valid


def _is_eligible_runtime(ctx: ExtensionContext, rt: Any) -> bool:
    if not ctx.active or ctx.runtime is not rt:
        return False
    return auto_memory_eligible(rt) and getattr(rt, "memory_store", None) is not None


def setup(api: ExtensionAPI) -> None:
    """Register background candidate extraction on completed runs when enabled."""
    if config.effective_prefs(api.context.workspace).memory_extractor is not True:
        return

    ctx = api.context
    in_flight: set[str] = set()
    processed_anchors: dict[tuple[str, int], None] = {}

    def _mark_processed(sid: str, anchor: int) -> None:
        processed_anchors[(sid, anchor)] = None
        if len(processed_anchors) > _MAX_ANCHORS:
            processed_anchors.pop(next(iter(processed_anchors)))

    def on_event(ev: RuntimeEvent) -> None:
        if ev.type != "loop.finish" or ev.data.get("status") != "completed":
            return
        if (rt := ctx.runtime) is None or (sid := ctx.session_id) is None:
            return
        if not auto_memory_eligible(rt) or getattr(rt, "memory_store", None) is None:
            return
        if sid in in_flight:
            return
        snapshot = _extract_turn_snapshot(rt.record.tape)
        if snapshot is None:
            return
        anchor, user_text, assistant_text = snapshot
        if (sid, anchor) in processed_anchors:
            return
        prompt = _PROMPT_TEMPLATE.format(
            user_text=user_text, assistant_text=assistant_text
        )
        in_flight.add(sid)
        try:
            ctx.spawn(f"memory_extract:{sid}", _run(rt, sid, anchor, prompt))
        except Exception:
            in_flight.discard(sid)
            raise

    async def _run(rt: Any, sid: str, anchor: int, prompt: str) -> None:
        try:
            if not _is_eligible_runtime(ctx, rt):
                return
            raw = await ctx.side_query(
                prompt,
                slot="fast",
                max_tokens=400,
                timeout_s=15.0,
                allow_default_fallback=False,
                caller="memory_extractor",
            )
            if not _is_eligible_runtime(ctx, rt):
                return
            _mark_processed(sid, anchor)
            if raw is None:
                return
            candidates = _parse_candidates(raw)
            if not candidates:
                return
            store = CandidateStore(rt.memory_store.root)
            staged = 0
            for slug, objective, fact, tags in candidates:
                if not _is_eligible_runtime(ctx, rt):
                    return
                try:
                    await store.stage(
                        slug,
                        objective,
                        fact,
                        tags,
                        source_session=sid,
                        source_entry_id=anchor,
                    )
                except (OSError, ValueError) as exc:
                    logger.debug("memory_extractor candidate skipped: %s", exc)
                    continue
                staged += 1
                if staged >= _MAX_CANDIDATES:
                    break
        finally:
            in_flight.discard(sid)

    api.on(RuntimeEvent, on_event)
