"""Token-bounded code search extension over ripgrep."""

import asyncio
import os
import shutil
import signal
from contextlib import suppress

from pydantic import BaseModel, Field

from sake.agent.tools import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
    ToolTimeoutError,
)


def code_search_available() -> bool:
    """Return True when ripgrep is present on PATH."""
    return shutil.which("rg") is not None


class CodeSearchInput(BaseModel):
    """Input for the optional `code_search` extension."""

    pattern: str
    path: str = "."
    max_output_bytes: int = Field(default=20_000, gt=0)
    timeout_seconds: float = Field(default=10, gt=0)


async def code_search_tool(input_data: BaseModel) -> ToolOutput:
    """Run ripgrep with bounded output."""
    data = CodeSearchInput.model_validate(input_data.model_dump())
    process = await asyncio.create_subprocess_exec(
        "rg",
        "--line-number",
        "--no-heading",
        # `-e` keeps a leading-dash pattern from being parsed as a flag, and
        # `--` keeps the path from being parsed as one.
        "-e",
        data.pattern,
        "--",
        data.path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=data.timeout_seconds,
        )
    except TimeoutError as exc:
        await _kill_and_reap(process)
        raise ToolTimeoutError("code_search timed out") from exc
    except asyncio.CancelledError:
        await _kill_and_reap(process)
        raise
    output = stdout.decode("utf-8", errors="replace")
    error = stderr.decode("utf-8", errors="replace")
    content, truncated = _cap_text(output, data.max_output_bytes)
    return ToolOutput(
        content=content,
        metadata={
            "exit_code": process.returncode,
            "truncated": truncated,
            "pattern": data.pattern,
            "path": data.path,
            "stderr": error or None,
        },
    )


def code_search_definition() -> ToolDefinition:
    """Return the optional code_search tool definition."""
    return ToolDefinition(
        name="code_search",
        description="Search code with ripgrep and return bounded line matches.",
        input_model=CodeSearchInput,
        handler=code_search_tool,
        side_effect=ToolSideEffect.READ,
        permission=ToolPermission.READ_WORKSPACE,
        timeout_seconds=10,
        max_output_bytes=20_000,
        paths=lambda a: [a.path],
    )


def _cap_text(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    return encoded[:max_bytes].decode("utf-8", errors="ignore"), True


async def _kill_and_reap(process: asyncio.subprocess.Process) -> None:
    """SIGKILL the child's process group, then reap the child."""
    killpg = getattr(os, "killpg", None)
    if killpg is None:  # pragma: no cover - Windows has no process groups
        process.kill()
    else:
        with suppress(ProcessLookupError):
            killpg(process.pid, signal.SIGKILL)
    await process.wait()
