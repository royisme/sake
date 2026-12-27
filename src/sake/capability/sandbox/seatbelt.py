"""macOS Seatbelt backend: ``sandbox-exec`` under a generated SBPL profile."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from sake.capability.sandbox.base import (
    SandboxRunner,
    pinned_ancestors,
    probe_reason,
    run_probe,
    writable_roots,
)
from sake.capability.sandbox.diagnostics import seatbelt_denial
from sake.capability.sandbox.policy import (
    SandboxDenial,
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
# What a command cannot reach directly it could still ask a daemon to do:
# LaunchServices launches unsandboxed apps (`open`), cfprefsd writes plists,
# the keychain hands out secrets. IPC is therefore deny-by-default; these are
# the only lookups ordinary development tools were measured to need.
_ACCOUNT_LOOKUPS = ("com.apple.system.opendirectoryd.libinfo",)
_NETWORK_LOOKUPS = (
    "com.apple.TrustEvaluationAgent",
    "com.apple.mDNSResponder",
    "com.apple.ocspd",
    "com.apple.trustd",
    "com.apple.trustd.agent",
)


def build_seatbelt_profile(policy: SandboxPolicy) -> str:
    """SBPL enforcing ``policy``; a later rule wins over an earlier one."""
    rules = ["(version 1)", "(allow default)"]
    if not policy.allow_network:
        rules.append("(deny network*)")
    if not policy.allow_subprocess:
        rules.append("(deny process-fork)")
        exec_paths = policy.executable_paths
        if exec_paths:
            clauses = " ".join(
                f'(literal "{_sbpl_string(str(p))}")' for p in exec_paths
            )
            rules.append("(deny process-exec)")
            rules.append(f"(allow process-exec {clauses})")
    rules.append("(deny file-write*)")
    rules.append(f"(allow file-write* {' '.join(_writable_filters(policy))})")
    if policy.allow_read_paths or policy.allow_read_files:
        read_clauses = ['(literal "/")']
        read_clauses.extend(
            f'(subpath "{_sbpl_string(str(root))}")' for root in policy.readable_roots
        )
        read_clauses.extend(
            f'(literal "{_sbpl_string(str(path))}")' for path in policy.readable_files
        )
        rules.append("(deny file-read-data)")
        rules.append(f"(allow file-read-data {' '.join(read_clauses)})")
    rules.extend(_denied_path_rules(policy))
    # APFS directory clonefile(2)/fclonefileat(2) only checks the top-level
    # source, so it would bypass descendant (deny file-read* ...) rules or
    # expose nested files beneath an allow_read_files entry; plain policies
    # with no hidden paths omit it so tools like bun install keep directory
    # cloning.
    if policy.unreadable_roots or policy.readable_files:
        rules.append("(deny file-clone (vnode-type DIRECTORY))")
    rules.append("(deny appleevent-send)")
    rules.append("(deny mach-lookup)")
    lookups = _ACCOUNT_LOOKUPS + (_NETWORK_LOOKUPS if policy.allow_network else ())
    rules.append(f"(allow mach-lookup {_global_names(lookups)})")
    # Only processes inside this sandbox may be signalled: "same-sandbox" admits
    # a command's own children wherever they sit, and the agent stays untouchable
    # however the command was launched.
    rules.append("(deny signal)")
    rules.append("(allow signal (target same-sandbox))")
    return "\n".join(rules)


def _writable_filters(policy: SandboxPolicy) -> list[str]:
    return [
        *(f'(subpath "{_sbpl_string(root)}")' for root in writable_roots(policy)),
        *_WRITABLE_DEVICES,
    ]


def _denied_path_rules(policy: SandboxPolicy) -> list[str]:
    rules: list[str] = []
    for denied in policy.unreadable_roots:
        # A denied read must also be write-protected: renaming or truncating the
        # file would leak or destroy exactly what the read deny hides.
        path = f'(subpath "{_sbpl_string(str(denied))}")'
        rules.append(f"(deny file-read* {path})")
        rules.append(f"(deny file-write* {path})")
    rules.extend(
        f'(deny file-write-unlink (literal "{_sbpl_string(pinned)}"))'
        for pinned in pinned_ancestors(policy)
    )
    return rules


def _global_names(services: tuple[str, ...]) -> str:
    return " ".join(f'(global-name "{service}")' for service in services)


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
        self,
        output: str,
        *,
        returncode: int | None,
        policy: SandboxPolicy,
        cwd: Path | None = None,
    ) -> SandboxDenial | None:
        return await seatbelt_denial(
            output, returncode=returncode, policy=policy, cwd=cwd
        )
