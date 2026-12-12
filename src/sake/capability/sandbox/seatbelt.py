"""macOS Seatbelt backend: ``sandbox-exec`` under a generated SBPL profile."""

from __future__ import annotations

import os
from collections.abc import Sequence

from sake.capability.sandbox.base import (
    SandboxRunner,
    probe_reason,
    run_probe,
    scratch_root,
)
from sake.capability.sandbox.diagnostics import seatbelt_denial
from sake.capability.sandbox.policy import (
    SandboxDenial,
    SandboxMode,
    SandboxPolicy,
)

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# Re-opening fds the command already holds (shells implement `> /dev/stderr`
# that way) grants nothing new: outside files were refused when first opened.
_WRITABLE_DEVICES = (
    '(subpath "/dev/fd")',
    '(literal "/dev/null")',
    '(literal "/dev/stderr")',
    '(literal "/dev/stdin")',
    '(literal "/dev/stdout")',
)


def build_seatbelt_profile(policy: SandboxPolicy) -> str:
    """SBPL enforcing ``policy``; everything it does not name stays allowed."""
    writable: list[str] = list(_WRITABLE_DEVICES)
    if policy.mode is SandboxMode.WORKSPACE_WRITE:
        # Build tools stage temp files outside the workspace. bwrap hands them a
        # private tmpfs; seatbelt has only the user's real temp dir.
        roots = (scratch_root(), *(str(root) for root in policy.write_roots))
        writable[0:0] = [f'(subpath "{_sbpl_string(root)}")' for root in roots]
    rules = ["(version 1)", "(allow default)"]
    if not policy.allow_network:
        rules.append("(deny network*)")
    rules.append("(deny file-write*)")
    rules.append(f"(allow file-write* {' '.join(writable)})")
    for root in policy.unreadable_roots:
        # A denied read must also be write-protected: renaming or truncating the
        # file would leak or destroy exactly what the read deny hides.
        path = f'(subpath "{_sbpl_string(str(root))}")'
        rules.append(f"(deny file-read* {path})")
        rules.append(f"(deny file-write* {path})")
    return "\n".join(rules)


def _sbpl_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return escaped.replace("\n", "\\n")


class SeatbeltBackend:
    """Confine commands with the macOS Seatbelt through ``sandbox-exec``."""

    name = "seatbelt"

    def __init__(
        self, *, binary: str = SANDBOX_EXEC, runner: SandboxRunner = run_probe
    ) -> None:
        self._binary = binary
        self._runner = runner

    async def unavailable_reason(self, policy: SandboxPolicy) -> str | None:
        if not os.access(self._binary, os.X_OK):
            return f"{self._binary} is not executable"
        return await probe_reason(self, policy, self._runner)

    async def wrap(self, argv: Sequence[str], policy: SandboxPolicy) -> list[str]:
        return [self._binary, "-p", build_seatbelt_profile(policy), *argv]

    async def diagnose(
        self, output: str, *, returncode: int | None, policy: SandboxPolicy
    ) -> SandboxDenial | None:
        return await seatbelt_denial(output, returncode=returncode, policy=policy)
