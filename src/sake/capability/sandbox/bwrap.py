"""Linux bubblewrap backend: ``bwrap`` mount namespaces per policy."""

from __future__ import annotations

import shutil
from collections.abc import Sequence

from sake.capability.sandbox.base import (
    SandboxRunner,
    probe_reason,
    run_probe,
    scratch_root,
)
from sake.capability.sandbox.diagnostics import bwrap_denial
from sake.capability.sandbox.policy import (
    SandboxDenial,
    SandboxMode,
    SandboxPolicy,
)


def build_bwrap_args(policy: SandboxPolicy) -> list[str]:
    """bwrap options (everything before ``--``) enforcing ``policy``."""
    args = ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    if not policy.allow_network:
        args.append("--unshare-net")
    if policy.mode is SandboxMode.WORKSPACE_WRITE:
        roots = (scratch_root(), "/tmp", *(str(root) for root in policy.write_roots))
        for root in dict.fromkeys(roots):
            args.extend(("--bind", root, root))
    for root in policy.unreadable_roots:
        if not root.exists():
            continue
        # bwrap cannot deny a read under the root bind, so mount an empty
        # directory (or an empty file) over the path instead.
        if root.is_dir():
            args.extend(("--tmpfs", str(root)))
        else:
            args.extend(("--ro-bind", "/dev/null", str(root)))
    return args


class BwrapBackend:
    """Confine commands with bubblewrap's mount and network namespaces."""

    name = "bwrap"

    def __init__(
        self, *, binary: str | None = None, runner: SandboxRunner = run_probe
    ) -> None:
        self._binary = binary
        self._runner = runner

    async def unavailable_reason(self, policy: SandboxPolicy) -> str | None:
        if self._command() is None:
            return "`bwrap` not found on PATH"
        return await probe_reason(self, policy, self._runner)

    async def wrap(self, argv: Sequence[str], policy: SandboxPolicy) -> list[str]:
        return [self._command() or "bwrap", *build_bwrap_args(policy), "--", *argv]

    async def diagnose(
        self, output: str, *, returncode: int | None, policy: SandboxPolicy
    ) -> SandboxDenial | None:
        return await bwrap_denial(output, returncode=returncode, policy=policy)

    def _command(self) -> str | None:
        return self._binary or shutil.which("bwrap")
