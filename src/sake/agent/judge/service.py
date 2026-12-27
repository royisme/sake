"""``JudgeService`` — calls the LLM judge and parses a structured ``Verdict``.

The judge runs at stop-time only: when the working agent wants to finish
a turn AND the session has an active ``Goal`` whose ``gate_kind`` is
``"judge"``. ``AgentSession`` calls ``evaluate(...)``; on satisfied/
impossible it lets the loop stop, on not-satisfied it injects a synthetic
``<system-reminder>`` user turn and re-enters.

Unverified outcomes
-------------------

Provider, parsing, and evidence-budget failures return
``Verdict(ok=False, judge_failed=True)``. The harness pauses the goal and
allows the turn to stop without claiming completion. Cancellation propagates.

JSON shape
----------

The judge prompt asks for one of three JSON shapes (see ``prompts.py``):
- ``{"ok": true, "reason": "..."}``
- ``{"ok": false, "reason": "..."}``
- ``{"ok": false, "impossible": true, "reason": "..."}``

We parse with pydantic; missing/wrong-typed fields → ``judge_failed`` →
an unverified verdict. Markdown code fences around the JSON are stripped.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, ValidationError

from sake.agent.judge.prompts import JUDGE_SYSTEM, judge_user
from sake.agent.runtime.aux_metering import (
    AuxSink,
    metered_with_retry,
    no_sdk_retries,
)
from sake.agent.runtime.tokens import estimate_text_tokens
from sake.provider import model_registry
from sake.provider.client import ProviderClient
from sake.provider.types.enums import Role
from sake.provider.types.message import Message

log = logging.getLogger(__name__)


# Strip leading ``\`\`\`json`` / ``\`\`\``` fences and trailing fences from a
# free-form reply. Some models wrap structured output despite explicit
# instructions.
_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?```?\s*$",
    re.DOTALL,
)


class _RawVerdict(BaseModel):
    """JSON shape we parse from the judge's reply.

    ``strict=True`` rejects pydantic's default lenient coercions (e.g.
    ``"yes"`` → ``True``). The judge prompt asks for canonical JSON
    booleans; anything else is a parse failure → unverified."""

    model_config = ConfigDict(strict=True)

    ok: bool
    impossible: bool = False
    reason: str


@dataclass(frozen=True)
class Verdict:
    """Structured judge verdict.

    Attributes:
        ok: ``True`` only when the judge reports satisfaction.
        impossible: ``True`` only when the judge concluded the goal is
            unachievable in this session. Forces stop like ``ok``.
        reason: Free-form explanation, quoted from the transcript when
            possible. Used as the body of the ``<system-reminder>``
            re-entry message and rendered to the user.
        judge_failed: ``True`` when the judge call raised or its reply
            could not be parsed, or evidence exceeds budget. Paired with
            ``ok=False``; the harness records and pauses the goal.
    """

    ok: bool
    impossible: bool = False
    reason: str = ""
    judge_failed: bool = False


def _strip_code_fence(text: str) -> str:
    r"""Pull JSON out of a ``\`\`\`json …\`\`\``` wrapper if present."""
    match = _FENCE_RE.match(text.strip())
    return match.group(1) if match else text


def _parse_reply(text: str) -> Verdict:
    """Parse a judge reply into a ``Verdict``.

    Returns an unverified ``Verdict(ok=False, judge_failed=True)`` on any
    parse error. The caller logs / records the failure; the agent
    proceeds to stop.
    """
    body = _strip_code_fence(text or "")
    if not body.strip():
        return Verdict(
            ok=False,
            judge_failed=True,
            reason="judge returned empty reply",
        )
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        return Verdict(
            ok=False,
            judge_failed=True,
            reason=f"judge reply was not JSON: {exc.msg}",
        )
    try:
        raw = _RawVerdict.model_validate(data)
    except ValidationError as exc:
        return Verdict(
            ok=False,
            judge_failed=True,
            reason=f"judge reply failed schema: {exc.errors()[0]['msg']}",
        )
    return Verdict(ok=raw.ok, impossible=raw.impossible, reason=raw.reason)


class JudgeService:
    """Evaluate evidence with the selected provider/model and explicit failure state."""

    def __init__(
        self,
        *,
        provider: ProviderClient,
        model: str,
        system_prompt: str = JUDGE_SYSTEM,
    ) -> None:
        self._provider = provider
        self._model = model
        self._system_prompt = system_prompt
        self.tape: AuxSink | None = None
        self.profile: str | None = None

    async def evaluate(
        self,
        *,
        condition: str,
        transcript: list[Message],
    ) -> Verdict:
        """Ask the judge if ``condition`` is satisfied by ``transcript``.

        The harness supplies active-branch evidence as labeled text messages,
        including tool calls/results and summary provenance. It does not replay
        vendor-specific tool or reasoning blocks into a different judge provider.
        Expected provider/parsing failures return an unverified verdict.
        """
        # Compose: system + transcript + trailing user question. The
        # working agent's own system prompt is intentionally NOT
        # included — the judge has its own job description.
        messages: list[Message] = [
            Message(role=Role.SYSTEM, content=self._system_prompt),
            *transcript,
            Message(role=Role.USER, content=judge_user(condition)),
        ]
        window = model_registry.lookup(self._model).context_window or 200_000
        size = estimate_text_tokens(
            json.dumps([m.model_dump() for m in messages], ensure_ascii=False),
            self._model,
        )
        if size > window - min(8_000, window // 4):
            return Verdict(
                ok=False,
                judge_failed=True,
                reason="judge evidence exceeds context budget",
            )
        client = no_sdk_retries(self._provider)
        try:
            # temperature=0 reduces sampling variance where a provider accepts
            # it; it is not determinism. The Anthropic client drops it.
            response = await metered_with_retry(
                lambda: client.create_chat_completion(
                    [m.model_dump() for m in messages],
                    model=self._model,
                    temperature=0,
                    max_tokens=min(1024, window // 4),
                ),
                self.tape,
                source="judge",
                caller="goal_judge",
                model=self._model,
                provider=self.profile,
            )
        except Exception as exc:  # provider failure becomes an unverified outcome
            log.warning("judge call failed (%s); leaving goal unverified", exc)
            return Verdict(
                ok=False,
                judge_failed=True,
                reason=f"judge call failed: {exc}",
            )

        if not response.choices:
            return Verdict(
                ok=False,
                judge_failed=True,
                reason="judge returned no choices",
            )
        text = response.choices[0].message.content or ""
        return _parse_reply(text)


__all__ = ["JudgeService", "Verdict"]
