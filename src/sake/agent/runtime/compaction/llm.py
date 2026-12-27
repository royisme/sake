"""LLM-backed compactor: today's summarizer, hedged with a deterministic manifest.

This is the moved body of ``AgentSession._summarize_entries`` plus two additive
hedges (see ``docs/design/compaction-strategies.md`` step 4):

- **preserve-and-extend**: when a previous summary exists it is fed back in
  (wrapped in ``<previous-summary>``) so repeated compactions extend rather than
  re-derive — fixing the prior summary thinning out across idle compactions.
- **manifest hedge**: a deterministic file/commit manifest is appended so those
  facts survive even when the prose summary omits them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from sake.agent.runtime.aux_metering import (
    AuxSink,
    metered_with_retry,
    no_sdk_retries,
)
from sake.agent.runtime.compaction.extract import extract_manifest
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.provider.client import ProviderClient
from sake.provider.exceptions import ContextLengthError, LlmError
from sake.provider.types import CompletionResponse, Message, MessageInput, Role

_EXTEND_INSTRUCTION = (
    "The summary below already records earlier history. Extend it with the new "
    "transcript that follows; preserve every fact already recorded and add what "
    "is new. Output only the merged summary."
)

_PREFIX_EXTEND_INSTRUCTION = (
    "The conversation above already begins with a summary of earlier history. "
    "Extend it with what came after; preserve every fact already recorded and add "
    "what is new. Output only the merged summary."
)

_OMITTED_NOTE = "[Earlier history omitted: it did not fit]"

_MAX_TOOL_ARGS_CHARS = 500


def format_entry_images(payload: dict[str, object]) -> str:
    """Render an entry's image attachments as ``[Image: name]`` notes."""
    raw = payload.get("images")
    if not isinstance(raw, list) or not raw:
        return ""
    notes: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("path") or "image")
            notes.append(f"[Image: {name}]")
    return " ".join(notes)


def render_transcript(entries: list[TapeEntry]) -> str:
    """Render replay entries as a plain ``Role: text`` transcript for the model."""
    return "\n".join(_render_entries(entries))


def _render_entries(entries: list[TapeEntry]) -> list[str]:
    lines: list[str] = []
    for entry in entries:
        if entry.kind in (TapeEntryKind.USER, TapeEntryKind.COMPACTION):
            text = str(entry.payload.get("content", ""))
            img_note = format_entry_images(entry.payload)
            combined = f"{text} {img_note}".strip() if img_note else text
            lines.append(f"User: {combined}")
        elif entry.kind == TapeEntryKind.ASSISTANT:
            message = entry.payload.get("message", {})
            if not isinstance(message, dict):
                message = {}
            rendered = f"Assistant: {message.get('content') or ''}"
            calls = _render_tool_calls(message.get("tool_calls"))
            if calls:
                rendered = f"{rendered}\n{calls}"
            lines.append(rendered)
        elif entry.kind == TapeEntryKind.TOOL_RESULT:
            name = entry.payload.get("tool_name", "")
            text = str(entry.payload.get("content", ""))
            img_note = format_entry_images(entry.payload)
            combined = f"{text} {img_note}".strip() if img_note else text
            lines.append(f"Tool[{name}]: {combined}")
    return lines


def _render_tool_calls(tool_calls: object) -> str:
    """One line per assistant tool call; arguments capped to bound the prompt."""
    if not isinstance(tool_calls, list):
        return ""
    lines: list[str] = []
    for call in tool_calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            continue
        arguments = str(function.get("arguments", ""))
        if len(arguments) > _MAX_TOOL_ARGS_CHARS:
            arguments = arguments[:_MAX_TOOL_ARGS_CHARS] + "...[truncated]"
        lines.append(f"ToolCall[{function.get('name', '')}]: {arguments}")
    return "\n".join(lines)


class LLMCompactor:
    """Summarize via a provider call, then append the deterministic manifest."""

    def __init__(
        self,
        provider: ProviderClient,
        model: str | None,
        system_prompt: str,
        *,
        tape: AuxSink | None = None,
        profile: str | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._system_prompt = system_prompt
        self.tape = tape
        self._profile = profile
        self.last_prefix_fallback: str | None = None
        self.last_mode: Literal["prefix", "incremental", "prefix_fallback"] | None = (
            None
        )

    async def summarize(
        self,
        entries: list[TapeEntry],
        *,
        previous_summary: str | None,
        prefix_messages: Sequence[Message] | None = None,
    ) -> str:
        self.last_prefix_fallback = None
        self.last_mode = "incremental"
        if prefix_messages and (
            not previous_summary or _prefix_is_cheaper(prefix_messages, entries)
        ):
            instruction = self._build_prefix_instruction(
                previous_summary, prefix_messages
            )
            prefix_prompt: list[MessageInput] = [
                *prefix_messages,
                Message(role=Role.USER, content=instruction),
            ]
            try:
                response = await self._complete(prefix_prompt, "prefix")
            except LlmError as exc:
                self.last_prefix_fallback = f"{type(exc).__name__}: {exc}"
                self.last_mode = "prefix_fallback"
            else:
                self.last_mode = "prefix"
                return _with_manifest(
                    response.choices[0].message.content or "(summary unavailable)",
                    entries,
                )

        head: list[MessageInput] = [
            Message(role=Role.SYSTEM, content=self._system_prompt)
        ]
        if previous_summary:
            head.append(
                Message(
                    role=Role.USER,
                    content=(
                        f"{_EXTEND_INSTRUCTION}\n\n<previous-summary>\n"
                        f"{previous_summary}\n</previous-summary>"
                    ),
                )
            )
        rendered = _render_entries(entries)
        omitted = False
        while True:
            body = "\n".join(rendered)
            try:
                response = await self._complete(
                    [
                        *head,
                        Message(
                            role=Role.USER,
                            content=f"{_OMITTED_NOTE}\n{body}" if omitted else body,
                        ),
                    ],
                    "incremental",
                )
            except ContextLengthError:
                if len(rendered) <= 1:
                    raise
                rendered = rendered[len(rendered) // 2 :]
                omitted = True
                continue
            return _with_manifest(
                response.choices[0].message.content or "(summary unavailable)",
                entries,
            )

    async def _complete(
        self, messages: list[MessageInput], caller: str
    ) -> CompletionResponse:
        client = no_sdk_retries(self._provider)
        return await metered_with_retry(
            lambda: client.create_chat_completion(messages, model=self._model),
            self.tape,
            source="compaction",
            caller=caller,
            model=self._model,
            provider=self._profile,
        )

    def _build_prefix_instruction(
        self, previous_summary: str | None, prefix_messages: Sequence[Message]
    ) -> str:
        if previous_summary:
            if any(previous_summary in str(m.content) for m in prefix_messages):
                return f"{self._system_prompt}\n\n{_PREFIX_EXTEND_INSTRUCTION}"
            return (
                f"{self._system_prompt}\n\n{_EXTEND_INSTRUCTION}\n\n"
                f"<previous-summary>\n{previous_summary}\n</previous-summary>"
            )
        return (
            f"{self._system_prompt}\n\n"
            "Summarize the conversation above. Output only the summary."
        )


def _prefix_is_cheaper(
    prefix_messages: Sequence[Message], entries: list[TapeEntry]
) -> bool:
    """auto_10x: a 0.1x cached prefix read wins while it is under 10x the delta."""
    prefix_chars = sum(
        len(message.model_dump_json(exclude_none=True)) for message in prefix_messages
    )
    delta_tokens = len(render_transcript(entries)) // 4
    return prefix_chars // 4 < 10 * delta_tokens


def _with_manifest(summary: str, entries: list[TapeEntry]) -> str:
    manifest = extract_manifest(entries)
    if manifest:
        return f"{summary}\n\n{manifest}"
    return summary


__all__ = ["LLMCompactor", "format_entry_images", "render_transcript"]
