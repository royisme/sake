"""Error, rejection, validation, and spill result builders for ToolExecutor."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from sake.agent.runtime.executor_results import classify_failure
from sake.agent.runtime.roots import AccessRoots, PathAction
from sake.agent.runtime.spill import SpillRef, SpillStore, head_tail
from sake.agent.runtime.types import ToolExecutionStatus
from sake.agent.tools import ToolDefinition, ToolOutput, ToolResult, ToolTimeoutError
from sake.provider.types import ChatCompletionMessageToolCall
from sake.redact import redact_text, safe_head_tail_trim

MAX_TIMEOUT_REDACT_BYTES = 256 * 1024

_EDIT_VALIDATION_HINT = (
    "Use exactly one mutually exclusive operation with path: "
    "(1) exact replacement: path + old + new (do not pair old with content), "
    "(2) insertion: path + insert_before or insert_after + content, "
    "(3) unified diff: path + patch."
)


class HookRewriteInvalid(ValueError):
    """Raised when a before-tool hook rewrites arguments into an invalid shape."""

    def __init__(
        self,
        validation_error: ValidationError,
        definition: ToolDefinition | None = None,
    ) -> None:
        super().__init__("hook rewrite produced invalid arguments")
        self.validation_error = validation_error
        self.definition = definition


def duration_ms(started: float) -> int:
    """Return elapsed whole milliseconds since ``started``."""
    return int((time.monotonic() - started) * 1000)


def _expected_schema(definition: ToolDefinition) -> dict[str, Any]:
    schema = definition.input_model.model_json_schema()
    properties: dict[str, Any] = {}
    for name, prop in (schema.get("properties") or {}).items():
        if not isinstance(prop, dict):
            properties[name] = "object"
            continue
        kind = prop.get("type")
        if kind is None:
            branches = prop.get("anyOf") or prop.get("oneOf") or []
            kinds = [
                branch.get("type")
                for branch in branches
                if isinstance(branch, dict) and branch.get("type")
            ]
            kind = kinds or prop.get("$ref", "object")
        properties[name] = kind
    summary: dict[str, Any] = {
        "required": list(schema.get("required") or []),
        "properties": properties,
    }
    while properties and len(json.dumps(summary).encode("utf-8")) > 1024:
        properties.popitem()
    if len(json.dumps(summary).encode("utf-8")) > 1024:
        return {"required": [], "properties": {}}
    return summary


def _validation_hint(
    tool_name: str,
    missing: list[str],
    issues: list[dict[str, Any]],
) -> str:
    if tool_name == "edit":
        return _EDIT_VALIDATION_HINT
    if missing:
        fields = ", ".join(missing)
        return f"Provide required field(s): {fields}. Check expected schema and retry."
    bad_fields = sorted(
        {
            ".".join(str(part) for part in issue["loc"])
            for issue in issues
            if issue.get("loc")
        }
    )
    if bad_fields:
        fields = ", ".join(bad_fields)
        return f"Fix invalid field(s): {fields} to match the expected schema and retry."
    if issues and isinstance(issues[0].get("msg"), str):
        return f"Fix arguments ({issues[0]['msg']}) to match the expected schema."
    return "Fix arguments to match the expected schema and retry."


def validation_error_result(
    call_id: str,
    tool_name: str,
    definition: ToolDefinition,
    exc: ValidationError,
    *,
    source: str | None = None,
) -> ToolResult:
    """Return a sanitized invalid-arguments result without echoing inputs."""
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    issues = [
        {"loc": list(error["loc"]), "type": error["type"], "msg": error["msg"]}
        for error in errors
    ]
    missing = sorted(
        {
            ".".join(str(part) for part in error["loc"])
            for error in errors
            if error.get("type") == "missing"
        }
    )
    content: dict[str, Any] = {
        "error": "validation_error",
        "message": "invalid arguments",
        "missing": missing,
        "issues": issues,
        "expected": _expected_schema(definition),
        "hint": _validation_hint(tool_name, missing, issues),
    }
    metadata: dict[str, Any] = {"duration_ms": 0}
    if source is not None:
        content["source"] = source
        metadata["source"] = source
    return ToolResult(
        tool_call_id=call_id,
        tool_name=tool_name,
        status=ToolExecutionStatus.INVALID_ARGUMENTS.value,
        content=json.dumps(content, sort_keys=True),
        metadata=metadata,
    )


def error_result(
    tool_call: ChatCompletionMessageToolCall,
    status: ToolExecutionStatus,
    content: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
    fatal: bool = False,
    started: float,
) -> ToolResult:
    """Build a JSON-encoded error ToolResult with elapsed duration."""
    data = dict(metadata or {})
    data["duration_ms"] = duration_ms(started)
    return ToolResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.function.name,
        status=status.value,
        content=json.dumps(content, sort_keys=True),
        metadata=data,
        fatal=fatal,
    )


def _escape_hint(
    action: PathAction,
    *,
    allow_read_grant: bool,
    can_add_read_dir: bool,
) -> str:
    if action is PathAction.READ and allow_read_grant:
        if can_add_read_dir:
            return (
                "Path is outside allowed roots. Use --add-dir or /add-dir to "
                "grant read-only access, or choose a path in the workspace."
            )
        return "Path is outside allowed roots. Choose a path in the workspace."
    if action is PathAction.WRITE:
        return (
            "Path is outside the writable workspace root. "
            "Choose a path inside the workspace."
        )
    if action is PathAction.CWD:
        return (
            "Working directory is outside the writable workspace root. "
            "Choose a cwd inside the workspace."
        )
    return "Path is outside the workspace root. Choose a path inside the workspace."


def escaped_result(
    tool_call: ChatCompletionMessageToolCall,
    path: str,
    started: float,
    *,
    roots: AccessRoots | None = None,
    action: PathAction = PathAction.READ,
    allow_read_grant: bool = True,
    can_add_read_dir: bool = False,
) -> ToolResult:
    """Build a denied ToolResult for a path outside the permitted roots."""
    return error_result(
        tool_call,
        ToolExecutionStatus.DENIED,
        {
            "error": "path_escapes_workspace",
            "path": path,
            "tool": tool_call.function.name,
            "allowed_roots": (
                roots.describe()
                if roots is not None
                else {"workspace": [], "read_only": []}
            ),
            "hint": _escape_hint(
                action,
                allow_read_grant=allow_read_grant,
                can_add_read_dir=can_add_read_dir,
            ),
        },
        started=started,
    )


def denied_result(
    tool_call: ChatCompletionMessageToolCall, decision: Any, started: float
) -> ToolResult:
    """Build a denied ToolResult from a policy decision."""
    return error_result(
        tool_call,
        ToolExecutionStatus.DENIED,
        {
            "error": "tool_call_denied",
            "reason": decision.reason,
            "tool": tool_call.function.name,
        },
        metadata=decision.metadata,
        fatal=decision.fatal,
        started=started,
    )


def failure_result(
    tool_call: ChatCompletionMessageToolCall, exc: Exception, started: float
) -> ToolResult:
    """Build an error or timeout ToolResult from a handler exception."""
    timed_out, message, metadata, fatal = classify_failure(exc)
    if timed_out and metadata is not None:
        # Loop gate resets bash failure streaks whenever exit_code is present.
        metadata.pop("exit_code", None)
    return error_result(
        tool_call,
        ToolExecutionStatus.TIMEOUT if timed_out else ToolExecutionStatus.ERROR,
        {
            "error": "tool_timeout" if timed_out else type(exc).__name__,
            "message": message,
        },
        metadata=metadata,
        fatal=fatal,
        started=started,
    )


def _timeout_trailer(
    tool_name: str,
    message: str,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    clean = message.strip() or "tool timed out"
    if clean.startswith("[") and clean.endswith("]"):
        return clean
    meta = metadata or {}
    if meta.get("remote_state_unknown") or meta.get("backend") == "ssh":
        if "remote state unknown" not in clean:
            return f"[{clean}; local ssh client terminated, remote state unknown]"
        return f"[{clean}]"
    if tool_name == "bash" and "process group killed" not in clean:
        return f"[{clean}; process group killed]"
    return f"[{clean}]"


def _bound_before_redaction(text: str, limit: int = MAX_TIMEOUT_REDACT_BYTES) -> str:
    return safe_head_tail_trim(
        text,
        limit,
        head_ratio=0.6,
        marker_template="[... {omitted} bytes omitted before redaction ...]",
    )


def _bounded_timeout_body(
    text: str, trailer: str, max_bytes: int, head_ratio: float
) -> str:
    clean = text.rstrip()
    candidate = f"{clean}\n{trailer}" if clean else trailer
    if len(candidate.encode("utf-8")) <= max_bytes:
        return candidate
    trailer_bytes = len(trailer.encode("utf-8"))
    if max_bytes <= trailer_bytes:
        return trailer.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    body_budget = max_bytes - trailer_bytes - 1
    if body_budget <= 0:
        return trailer
    marker = "\n[truncated]\n"
    marker_bytes = len(marker.encode("utf-8"))
    if body_budget > marker_bytes + 2:
        head, tail = head_tail(clean, body_budget - marker_bytes, head_ratio)
        body = f"{head}{marker}{tail}".rstrip()
    else:
        body = (
            clean.encode("utf-8")[:body_budget]
            .decode("utf-8", errors="ignore")
            .rstrip()
        )
    return f"{body}\n{trailer}" if body else trailer


def timeout_partial_result(
    tool_call: ChatCompletionMessageToolCall,
    exc: ToolTimeoutError,
    content: str,
    ref: SpillRef | None,
    max_bytes: int,
    started: float,
    *,
    body_override: str | None = None,
) -> ToolResult:
    """Build a plain-text timeout ToolResult carrying spilled partial output."""
    metadata = dict(exc.metadata)
    # Loop gate resets bash failure streaks whenever exit_code is present.
    metadata.pop("exit_code", None)
    metadata["duration_ms"] = duration_ms(started)
    if ref is not None:
        metadata.update(ref.model_dump())
        metadata["spill_ref"] = ref.model_dump()
        metadata["max_bytes"] = max_bytes
    if body_override is not None:
        body = body_override
    else:
        trailer = _timeout_trailer(tool_call.function.name, str(exc), exc.metadata)
        body = f"{content.rstrip()}\n{trailer}" if content.strip() else trailer
    return ToolResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.function.name,
        status=ToolExecutionStatus.TIMEOUT.value,
        content=body,
        metadata=metadata,
        fatal=bool(exc.fatal),
    )


def effective_max_output_bytes(
    definition: ToolDefinition, arguments: Any, default_bytes: int
) -> int:
    """Return the effective inline output cap, narrowed by max_output_bytes."""
    tool_cap = definition.max_output_bytes or default_bytes
    requested = getattr(arguments, "max_output_bytes", None)
    if isinstance(requested, int) and not isinstance(requested, bool) and requested > 0:
        return min(tool_cap, requested)
    return tool_cap


async def handle_execution_error(
    spill: SpillStore,
    workspace: Path,
    tool_call: ChatCompletionMessageToolCall,
    definition: ToolDefinition,
    arguments: Any,
    exc: Exception,
    started: float,
    *,
    allow_spill: bool = True,
    max_result_bytes: int | None = None,
) -> ToolResult:
    """Normalize a handler exception, spilling and redacting timeout partial output."""
    max_bytes = effective_max_output_bytes(
        definition, arguments, spill.policy.max_inline_bytes
    )
    if max_result_bytes is not None:
        max_bytes = min(max_bytes, max_result_bytes)
    if (
        isinstance(exc, ToolTimeoutError)
        and exc.partial_output
        and exc.partial_output.strip()
    ):
        redacted = await asyncio.to_thread(
            lambda raw: redact_text(_bound_before_redaction(raw)),
            exc.partial_output,
        )
        if not allow_spill:
            trailer = _timeout_trailer(tool_call.function.name, str(exc), exc.metadata)
            body = _bounded_timeout_body(
                redacted, trailer, max_bytes, spill.policy.head_ratio
            )
            return timeout_partial_result(
                tool_call,
                exc,
                "",
                None,
                max_bytes,
                started,
                body_override=body,
            )
        content, ref = await spill.spill(
            workspace, tool_call.id, redacted, max_bytes=max_bytes
        )
        return timeout_partial_result(tool_call, exc, content, ref, max_bytes, started)
    result = failure_result(tool_call, exc, started)
    if (
        not allow_spill
        and result.status == ToolExecutionStatus.TIMEOUT.value
        and len(result.content.encode("utf-8")) > max_bytes
    ):
        trailer = _timeout_trailer(
            tool_call.function.name,
            str(exc),
            exc.metadata if isinstance(exc, ToolTimeoutError) else None,
        )
        bounded_body = _bounded_timeout_body(
            "", trailer, max_bytes, spill.policy.head_ratio
        )
        return result.model_copy(update={"content": bounded_body})
    return result


def spilled_result(
    tool_call: ChatCompletionMessageToolCall,
    output: ToolOutput,
    content: str,
    ref: SpillRef | None,
    max_bytes: int,
    started: float,
) -> ToolResult:
    """Build a normalized ToolResult after applying output spill policy."""
    metadata = dict(output.metadata)
    metadata["duration_ms"] = duration_ms(started)
    if ref is not None:
        metadata.update(ref.model_dump())
        metadata["spill_ref"] = ref.model_dump()
        metadata["max_bytes"] = max_bytes
    status = ToolExecutionStatus.OK
    if tool_call.function.name == "bash" and metadata.get("exit_code") not in (0, None):
        status = ToolExecutionStatus.ERROR
    return ToolResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.function.name,
        status=status.value,
        content=content,
        metadata=metadata,
        images=list(output.images),
        terminate=output.terminate,
    )
