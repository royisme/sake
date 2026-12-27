"""Bounded side-effect receipts and failure evidence for ``run_code``."""

from __future__ import annotations

from typing import Any, Literal, NamedTuple

from sake.agent.tools.types import PathAction, ToolDefinition, ToolResult
from sake.redact import redact_text

EffectState = Literal["denied", "started", "completed", "unknown"]

EFFECTS_KEY = "codemode_effects"
MAX_EFFECTS = 50
MAX_TARGET_CHARS = 200
MAX_PATH_CHARS = 1024
_MAX_BODY_EFFECTS = 20
_MAX_MESSAGE_CHARS = 4000
_MAX_SOURCE_CHARS = 160
_TAIL_BYTES = 1024
_NEVER_RAN = frozenset({"denied", "invalid_arguments", "unknown_tool"})


class EffectDescription(NamedTuple):
    """Canonical identity of one nested call, free of argument bodies."""

    tool: str
    side_effect: str
    target: str | None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def effect_target(definition: ToolDefinition, arguments: Any) -> str | None:
    """Return the bounded file, command, or ``server.tool`` a call acts on."""
    try:
        parsed = definition.input_model.model_validate(arguments)
        command = getattr(parsed, "cmd", None)
        if isinstance(command, str):
            return _clip(redact_text(" ".join(command.split())), MAX_TARGET_CHARS)
        if definition.paths is not None and definition.path_action != PathAction.CWD:
            paths = ", ".join(definition.paths(parsed))
            return _clip(redact_text(paths), MAX_PATH_CHARS) or None
    except Exception:
        return None
    parts = [getattr(parsed, key, None) for key in ("server", "tool")]
    named = ".".join(part for part in parts if isinstance(part, str) and part)
    return _clip(redact_text(named), MAX_TARGET_CHARS) or None


def settled_state(result: ToolResult) -> EffectState:
    """Map a returned result to what is known about its side effect.

    A handler that raised may have acted first, so only an error that proves the
    tool ran to its end counts as completed.
    """
    if result.status in _NEVER_RAN:
        return "denied"
    finished = (
        result.status == "ok"
        or result.metadata.get("exit_code") is not None
        or result.metadata.get("error_code") == "PTC_RESULT_TOO_LARGE"
    )
    return "completed" if finished and result.status != "timeout" else "unknown"


def new_effect(
    seq: int, name: str, description: EffectDescription | None
) -> dict[str, Any]:
    """Build one receipt; it reads ``denied`` until the call is dispatched."""
    tool, side_effect, target = description or EffectDescription(
        _clip(name, MAX_TARGET_CHARS), "unknown", None
    )
    return {
        "seq": seq,
        "tool": tool,
        "side_effect": side_effect,
        "target": target,
        "state": "denied",
    }


def retarget(effect: dict[str, Any], target: Any) -> None:
    """Replace a receipt target with the bounded actual one, when known.

    Producers already bound non-path targets to ``MAX_TARGET_CHARS``; paths
    may legitimately run to ``MAX_PATH_CHARS``, so only that wider bound is
    applied here.
    """
    if isinstance(target, str) and target:
        effect["target"] = _clip(redact_text(target), MAX_PATH_CHARS)


def settle_interrupted(effect: dict[str, Any]) -> None:
    """A call that started and never reported back has an unknown outcome."""
    if effect["state"] == "started":
        effect["state"] = "unknown"


class EffectLedger:
    """Receipts for the non-read-only nested calls of one ``run_code``."""

    def __init__(self) -> None:
        self._effects: list[dict[str, Any]] = []
        self._omitted = 0

    def add(self, effect: dict[str, Any]) -> None:
        if len(self._effects) < MAX_EFFECTS:
            self._effects.append(effect)
        else:
            self._omitted += 1

    def metadata(self) -> dict[str, Any]:
        """Return the bounded ``TOOL_RESULT`` metadata for this run."""
        for effect in self._effects:
            settle_interrupted(effect)
        meta: dict[str, Any] = {EFFECTS_KEY: [dict(e) for e in self._effects]}
        if self._omitted:
            meta[f"{EFFECTS_KEY}_omitted"] = self._omitted
        return meta

    def summary_lines(self) -> list[str]:
        """List unknown then completed calls, ending with a verification note."""
        effects = self.metadata()[EFFECTS_KEY]
        unknown = [e for e in effects if e["state"] == "unknown"]
        completed = [e for e in effects if e["state"] == "completed"]
        shown = [*unknown, *completed]
        if not shown:
            return []
        lines = [
            f"Non-read-only calls: {len(completed)} completed, {len(unknown)} unknown"
        ]
        for effect in shown[:_MAX_BODY_EFFECTS]:
            target = _clip(effect["target"] or "", MAX_TARGET_CHARS)
            label = f"{effect['tool']} {target}".rstrip()
            lines.append(f"- #{effect['seq']} {label}: {effect['state']}")
        hidden = max(0, len(shown) - _MAX_BODY_EFFECTS) + self._omitted
        if hidden:
            lines.append(f"- (+{hidden} more)")
        lines.append(
            "The run may be partly applied: check the current state before "
            "retrying, and do not repeat completed calls."
        )
        return lines


def _tail(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    raw = value.encode("utf-8", errors="replace")
    return raw[-_TAIL_BYTES:].decode("utf-8", errors="ignore").strip("\n")


def failure_body(
    message: str, code: str, evidence: dict[str, Any], ledger: EffectLedger
) -> str:
    """Compose the model-visible text for a failed or timed-out run."""
    lines = [_clip(message, _MAX_MESSAGE_CHARS)]
    source = code.splitlines()
    number = evidence.get("line")
    if isinstance(number, int) and 1 <= number <= len(source):
        shown = _clip(source[number - 1].strip(), _MAX_SOURCE_CHARS)
        lines.append(f"At <run_code> line {number}: {shown}")
    for label in ("stdout", "texts"):
        if tail := _tail(evidence.get(f"{label}_tail")):
            lines.append(f"{label} tail:\n{tail}")
    return "\n".join([*lines, *ledger.summary_lines()])


def attach_receipt(
    error: Exception, metadata: dict[str, Any], code: str, ledger: EffectLedger
) -> None:
    """Give ``error`` its full body and receipts; raw tails stay out of metadata."""
    evidence = {
        key: metadata.pop(key, None) for key in ("line", "stdout_tail", "texts_tail")
    }
    error.args = (failure_body(str(error), code, evidence, ledger),)
    metadata.update(ledger.metadata())
