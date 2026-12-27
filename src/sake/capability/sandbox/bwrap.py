"""Linux bubblewrap backend: ``bwrap`` mount namespaces per policy."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

from sake.capability.sandbox.base import (
    SandboxRunner,
    probe_reason,
    run_probe,
    writable_roots,
)
from sake.capability.sandbox.diagnostics import bwrap_denial
from sake.capability.sandbox.policy import (
    SandboxDenial,
    SandboxMode,
    SandboxPolicy,
)


def build_bwrap_args(policy: SandboxPolicy) -> list[str]:
    """bwrap options (everything before ``--``) enforcing ``policy``."""
    # A private PID namespace hides the agent's processes from the command;
    # bwrap then needs a mounted /proc, and --die-with-parent reaps the
    # namespace together with bwrap itself.
    args = [
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--unshare-pid",
        "--die-with-parent",
    ]
    if not policy.allow_network:
        args.append("--unshare-net")
    if not policy.allow_subprocess:
        args.append("--new-session")
    if policy.mode is SandboxMode.WORKSPACE_WRITE:
        for root in dict.fromkeys((*writable_roots(policy), "/tmp")):
            args.extend(("--bind", root, root))
    mounted: list[Path] = []
    for root in sorted(policy.unreadable_roots, key=lambda path: len(path.parts)):
        if not root.exists():
            # A bind needs an existing mount point, and nothing is there to read.
            continue
        # Mounting a child under an already remounted-ro parent tmpfs would
        # need a mkdir there and fail with EROFS.
        if any(
            parent.is_dir() and _is_strict_child(root, parent) for parent in mounted
        ):
            continue
        mounted.append(root)
        # bwrap cannot deny a read under the root bind, so mount something empty
        # over the path instead; remounting keeps the placeholder read-only.
        path = str(root)
        if root.is_dir():
            args.extend(("--tmpfs", path, "--remount-ro", path))
        else:
            args.extend(("--ro-bind", "/dev/null", path))
    return args


def _is_strict_child(path: Path, parent: Path) -> bool:
    return path != parent and str(path).startswith(f"{str(parent).rstrip('/')}/")


class BwrapBackend:
    """Confine commands with bubblewrap's mount, PID, and network namespaces."""

    name = "bwrap"

    def __init__(
        self, *, binary: str | None = None, runner: SandboxRunner = run_probe
    ) -> None:
        self._binary = binary
        self._runner = runner

    async def unavailable_reason(self, policy: SandboxPolicy) -> str | None:
        if not policy.allow_subprocess:
            return "bwrap cannot enforce allow_subprocess=False without seccomp-bpf"
        if self._command() is None:
            return "`bwrap` not found on PATH"
        return await probe_reason(self, policy, self._runner)

    async def wrap(self, argv: Sequence[str], policy: SandboxPolicy) -> list[str]:
        return [self._command() or "bwrap", *build_bwrap_args(policy), "--", *argv]

    async def diagnose(
        self,
        output: str,
        *,
        returncode: int | None,
        policy: SandboxPolicy,
        cwd: Path | None = None,
    ) -> SandboxDenial | None:
        return await bwrap_denial(output, returncode=returncode, policy=policy, cwd=cwd)

    def _command(self) -> str | None:
        return self._binary or shutil.which("bwrap")
