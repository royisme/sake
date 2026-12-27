"""AfterToolCall interceptor indexing oversized outputs into context mode."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sake.agent.runtime.events import AfterToolCall
from sake.agent.runtime.nested import is_nested_call
from sake.agent.runtime.spill import artifacts_root
from sake.agent.tools.types import ToolResult
from sake.capability.context_mode.store import ContextStore
from sake.redact import redact_text

DEFAULT_TRIGGER_BYTES = 4096
MAX_SUMMARY_BYTES = 1200
_MAX_HEADING_CHARS = 100
_SPILL_MARKER = "[output truncated to "

SKIP_TOOLS: frozenset[str] = frozenset(
    {
        "read",
        "edit",
        "write",
        "ctx_index",
        "ctx_search",
        "ctx_stats",
        "ctx_purge",
        "memory_search",
        "memory_save",
        "memory_forget",
        "skill",
        "todo_write",
    }
)

_HEADING = re.compile(r"^#{1,6}\s+.*$", re.MULTILINE)
_PREVIEW_BYTES = 400
CONCLUSION_INLINE_BYTES = 16 * 1024
STDOUT_INLINE_BYTES = 4096
MAX_STDOUT_INDEX_BYTES = 256 * 1024
_STDOUT_TRUNC_MARKER = "[context-mode stdout truncated at 256 KiB]"
_FALLBACK = object()


def _clip_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stdout_index_text(stdout: str) -> str:
    redacted = redact_text(stdout)
    budget = MAX_STDOUT_INDEX_BYTES - len(_STDOUT_TRUNC_MARKER.encode("utf-8")) - 1
    if len(redacted.encode("utf-8")) <= MAX_STDOUT_INDEX_BYTES:
        return redacted
    clipped = _clip_utf8(redacted, budget)
    return f"{clipped}\n{_STDOUT_TRUNC_MARKER}"


def _clip_heading(heading: str) -> str:
    clean = " ".join(heading.split())
    if len(clean) <= _MAX_HEADING_CHARS:
        return clean
    return clean[: _MAX_HEADING_CHARS - 1] + "…"


class ContextInterceptor:
    """Replace oversized tool outputs with an indexed ``ctx_search`` pointer."""

    def __init__(
        self,
        store: ContextStore,
        *,
        workspace: Path,
        get_session_id: Callable[[], str],
        trigger_bytes: int = DEFAULT_TRIGGER_BYTES,
        enabled: bool = True,
        get_trusted: Callable[[], bool | None] | None = None,
        get_executor: Callable[[], Any] | None = None,
    ) -> None:
        self._store = store
        self._workspace = Path(workspace)
        self._get_session_id = get_session_id
        self._get_trusted = get_trusted
        self._get_executor = get_executor
        self.trigger_bytes = trigger_bytes
        self.enabled = enabled

    async def handle(self, event: AfterToolCall) -> AfterToolCall | None:
        """Index one oversized result, or return ``None`` to leave it be."""
        if not self.enabled:
            return None
        if self._get_trusted is not None and self._get_trusted() is False:
            return None
        result = event.result
        if not isinstance(result, ToolResult):
            return None
        if result.status != "ok" or result.fatal or result.terminate:
            return None
        if result.images:
            return None
        if event.tool_name in SKIP_TOOLS:
            return None
        executor = self._get_executor() if self._get_executor is not None else None
        if is_nested_call(event.tool_call_id, executor=executor):
            return None
        session_id = self._get_session_id()
        raw_text, reopened = await self._full_text(result)
        if event.tool_name == "run_code":
            dual = await self._dual_channel(
                event, result, raw_text, session_id, reopened=reopened
            )
            if dual is not _FALLBACK:
                return dual  # type: ignore[return-value]
        if len(raw_text.encode("utf-8")) <= self.trigger_bytes:
            return None
        if self._get_session_id() != session_id:
            return None
        redacted = redact_text(raw_text)
        summary_by_id: dict[str, str] = {}

        def _returned(public_id: str) -> int:
            summary = self._summary(public_id, event.tool_name, redacted)
            summary_by_id[public_id] = summary
            return len(summary.encode("utf-8"))

        try:
            indexed = await self._store.index_text(
                session_id,
                f"{event.tool_name} output",
                event.tool_name,
                redacted,
                returned_bytes=0,
                is_auto=True,
                returned_bytes_fn=_returned,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        summary = summary_by_id.get(indexed.public_id)
        if summary is None:
            return None
        new_meta = dict(result.metadata)
        new_meta.pop("spill_ref", None)
        new_meta["context_mode"] = {
            "source": indexed.public_id,
            "source_id": indexed.public_id,
            "session_id": session_id,
            "channel": "output",
            "raw_bytes": indexed.raw_bytes,
            "summary_sha256": _sha256(summary),
        }
        new_result = result.model_copy(
            update={"content": summary, "metadata": new_meta}
        )
        return AfterToolCall(
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
            result=new_result,
        )

    async def _dual_channel(
        self,
        event: AfterToolCall,
        result: ToolResult,
        full_text: str,
        session_id: str,
        *,
        reopened: bool = False,
    ) -> Any:
        channels = result.metadata.get("codemode_channels")
        if not isinstance(channels, dict):
            return _FALLBACK
        expected = channels.get("envelope_sha256")
        if not isinstance(expected, str) or not expected:
            return _FALLBACK
        if _sha256(full_text) != expected:
            return _FALLBACK
        declared = channels.get("conclusion_bytes")
        if type(declared) is int and declared > CONCLUSION_INLINE_BYTES:
            return _FALLBACK
        offset, length = (
            channels.get("raw_stdout_offset"),
            channels.get("raw_stdout_length"),
        )
        if type(offset) is not int or type(length) is not int:
            if len(full_text.encode("utf-8")) <= CONCLUSION_INLINE_BYTES:
                return None
            return _FALLBACK
        if offset < 0 or length < 0 or offset + length > len(full_text):
            return _FALLBACK
        if reopened and not result.content.startswith(full_text[:offset]):
            # The file was reopened from its spill preview, so earlier
            # reducers only saw result.content. The conclusion is the
            # envelope prefix before stdout; if the preview does not cover
            # it whole, its middle was never reviewed — never inline it.
            return _FALLBACK
        try:
            stdout = json.loads(full_text[offset : offset + length])
        except (TypeError, ValueError):
            return _FALLBACK
        if not isinstance(stdout, str):
            return _FALLBACK
        if len(stdout.encode("utf-8", errors="replace")) <= STDOUT_INLINE_BYTES:
            if len(full_text.encode("utf-8")) <= CONCLUSION_INLINE_BYTES:
                return None
            return _FALLBACK
        if self._get_session_id() != session_id:
            return None
        try:
            envelope = json.loads(full_text)
        except (TypeError, ValueError):
            return _FALLBACK
        if not isinstance(envelope, dict):
            return _FALLBACK
        conclusion_only = {k: v for k, v in envelope.items() if k != "stdout"}
        conclusion_bytes = len(
            json.dumps(conclusion_only, ensure_ascii=False).encode("utf-8")
        )
        if conclusion_bytes > CONCLUSION_INLINE_BYTES:
            return _FALLBACK
        indexed_text = _stdout_index_text(stdout)
        raw_bytes = len(indexed_text.encode("utf-8"))
        line_count = len(indexed_text.splitlines())
        content_by_id: dict[str, str] = {}

        def _returned(public_id: str) -> int:
            pointer = (
                f"[context-mode stdout indexed as {public_id}: {raw_bytes:,} B / "
                f"{line_count} lines from run_code; use "
                f'ctx_search(queries=["<keywords>"], source="{public_id}") '
                "to inspect specific sections.]"
            )
            replaced = dict(envelope)
            replaced["stdout"] = pointer
            content = json.dumps(replaced, ensure_ascii=False)
            content_by_id[public_id] = content
            return len(content.encode("utf-8"))

        try:
            indexed = await self._store.index_text(
                session_id,
                "run_code stdout",
                "run_code",
                indexed_text,
                returned_bytes=0,
                is_auto=True,
                returned_bytes_fn=_returned,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        content = content_by_id.get(indexed.public_id)
        if content is None or self._get_session_id() != session_id:
            return None
        new_meta = dict(result.metadata)
        new_meta.pop("spill_ref", None)
        new_meta["context_mode"] = {
            "source": indexed.public_id,
            "source_id": indexed.public_id,
            "session_id": session_id,
            "channel": "stdout",
            "raw_bytes": indexed.raw_bytes,
            "summary_sha256": _sha256(content),
        }
        new_result = result.model_copy(
            update={"content": content, "metadata": new_meta}
        )
        return AfterToolCall(
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
            result=new_result,
        )

    async def _full_text(self, result: ToolResult) -> tuple[str, bool]:
        # Only reopen a spill artifact when result.content is byte-for-byte
        # identical to the spill preview (proving no earlier reducer redacted
        # or modified even a single byte of the preview).
        spill = result.metadata.get("spill_ref") if result.metadata else None
        if isinstance(spill, dict) and _SPILL_MARKER in result.content:
            artifact = spill.get("artifact_path")
            expected_sha = spill.get("preview_sha256")
            expected_full_sha = spill.get("full_sha256")
            actual_sha = hashlib.sha256(result.content.encode("utf-8")).hexdigest()
            if (
                isinstance(artifact, str)
                and artifact
                and artifact in result.content
                and isinstance(expected_sha, str)
                and expected_sha
                and actual_sha == expected_sha
                and isinstance(expected_full_sha, str)
                and expected_full_sha
            ):
                path = self._spilled_artifact(Path(artifact))
                if path is not None:
                    try:
                        full = await asyncio.to_thread(path.read_text, encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        return result.content, False
                    full_sha = hashlib.sha256(full.encode("utf-8")).hexdigest()
                    if full_sha == expected_full_sha:
                        return full, True
        return result.content, False

    def _spilled_artifact(self, candidate: Path) -> Path | None:
        root = artifacts_root(self._workspace)
        try:
            resolved = candidate.resolve()
        except OSError:
            return None
        if not resolved.is_relative_to(root):
            return None
        return resolved if resolved.is_file() else None

    def _summary(self, public_id: str, tool_name: str, redacted_text: str) -> str:
        raw_bytes = len(redacted_text.encode("utf-8"))
        line_count = len(redacted_text.splitlines())
        header = (
            f"[context-mode indexed {public_id}: "
            f"{raw_bytes:,} B / {line_count} lines from {tool_name}]"
        )
        footer = (
            f'Use ctx_search(queries=["<keywords>"], source="{public_id}") '
            "to inspect specific sections."
        )
        headings = [_clip_heading(h) for h in _HEADING.findall(redacted_text)[:6]]
        preview = _clip_utf8(redacted_text, _PREVIEW_BYTES).strip()
        middle_parts: list[str] = []
        if headings:
            middle_parts.append("\n".join(headings))
        if preview:
            middle_parts.append(preview)
        middle = "\n\n".join(middle_parts)
        fixed_bytes = len(f"{header}\n\n\n\n{footer}".encode())
        budget = max(0, MAX_SUMMARY_BYTES - fixed_bytes)
        if middle:
            clipped_middle = _clip_utf8(middle, budget).strip()
            if clipped_middle:
                return f"{header}\n\n{clipped_middle}\n\n{footer}"
        return _clip_utf8(f"{header}\n\n{footer}", MAX_SUMMARY_BYTES)


def as_handler(interceptor: ContextInterceptor) -> Callable[[Any], Any]:
    """Adapt an interceptor to an EventBus handler callable."""
    return interceptor.handle
