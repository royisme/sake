"""Trial isolation from the host's Sake config, mode overrides, and preferences."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from sake.capability.codemode.sandbox import CODEMODE_ENV, UNSANDBOXED_ENV
from sake.capability.context_mode.controller import CONTEXT_MODE_ENV
from sake.eval.models import EvalCase

_HOME_ENV = "SAKE_HOME"
_ISOLATED_ENV = (_HOME_ENV, CODEMODE_ENV, CONTEXT_MODE_ENV, UNSANDBOXED_ENV)
# The environment is process-wide, so overlapping windows would restore each other.
_ENV_LOCK = asyncio.Lock()


class ModeIsolationError(RuntimeError):
    """A trial is not running in the modes its case asked for."""


@asynccontextmanager
async def isolated_config(home: Path) -> AsyncIterator[None]:
    """Hide the host's config dir and mode variables while a session is built."""
    async with _ENV_LOCK:
        saved = {name: os.environ.pop(name, None) for name in _ISOLATED_ENV}
        os.environ[_HOME_ENV] = str(home)
        try:
            yield
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def verify_modes(session: Any, case: EvalCase) -> str:
    """Return the worker sandbox backend, or raise when the live modes differ."""
    codemode, context_mode = session.codemode, session.context_mode
    actual = (codemode.mode, context_mode.mode)
    wanted = (case.codemode, case.context_mode)
    if actual != wanted:
        raise ModeIsolationError(
            f"trial modes (codemode, context_mode) are {actual}, expected {wanted}"
        )
    if case.codemode != "off" and not codemode.sandboxed:
        raise ModeIsolationError("trial run_code worker is not sandboxed")
    return str(codemode.sandbox_backend)


async def activate_modes(session: Any, case: EvalCase) -> str:
    """Put ``session`` in the case's modes before its first turn, and verify."""
    await session.codemode.set_mode(case.codemode)
    await session.context_mode.set_mode(case.context_mode)
    return verify_modes(session, case)
