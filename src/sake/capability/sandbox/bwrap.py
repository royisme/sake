"""Linux bubblewrap backend: ``bwrap`` mount namespaces per policy."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from sake.capability.sandbox import seccomp_launcher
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
    SandboxUnavailableError,
)

LAUNCHER_SCRIPT = Path(seccomp_launcher.__file__).resolve()
# bwrap provides its own versions of these, never the host's.
_PRIVATE_MOUNTS = (Path("/dev"), Path("/proc"))
_MAX_SYMLINKS = 40


def build_bwrap_args(policy: SandboxPolicy) -> list[str]:
    """bwrap options (everything before ``--``) enforcing ``policy``."""
    visible = _visible_paths(policy)
    args: list[str] = []
    if visible is None:
        args.extend(("--ro-bind", "/", "/"))
    else:
        # bwrap starts from an empty root, so whatever is not bound here does
        # not exist for the command.
        for path in visible:
            args.extend(("--ro-bind", str(path), str(path)))
        for link, target in _needed_symlinks(policy, visible).items():
            args.extend(("--symlink", target, str(link)))
    # A private PID namespace hides the agent's processes from the command;
    # bwrap then needs a mounted /proc, and --die-with-parent reaps the
    # namespace together with bwrap itself.
    args.extend(
        ("--dev", "/dev", "--proc", "/proc", "--unshare-pid", "--die-with-parent")
    )
    if not policy.allow_network:
        args.append("--unshare-net")
    if not policy.allow_subprocess:
        # bwrap's own init process runs without the seccomp filter, and the
        # command could drive it through /proc/1/mem. As PID 1 itself, the
        # command has no unfiltered process to reach. Root would otherwise keep
        # capabilities that can undo the mounts.
        args.extend(
            ("--new-session", "--as-pid-1", "--unshare-ipc", "--cap-drop", "ALL")
        )
    if policy.mode is SandboxMode.WORKSPACE_WRITE:
        for root in dict.fromkeys((*writable_roots(policy), "/tmp")):
            args.extend(("--bind", root, root))
    mounted: list[Path] = []
    for root in sorted(policy.unreadable_roots, key=lambda path: len(path.parts)):
        if not root.exists():
            # A bind needs an existing mount point, and nothing is there to read.
            continue
        if visible is not None and not _overlaps(root, policy, visible):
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
    if visible is not None:
        # Only now: bwrap creates the mount points above inside this root.
        args.extend(("--remount-ro", "/"))
    return args


def _visible_paths(policy: SandboxPolicy) -> list[Path] | None:
    """Real paths to bind under a read allowlist; ``None`` without one."""
    if not policy.allow_read_paths and not policy.allow_read_files:
        return None
    wanted = {*policy.readable_roots, *policy.readable_files}
    wanted.update(Path(os.path.realpath(path)) for path in policy.executable_paths)
    if not policy.allow_subprocess:
        wanted.add(LAUNCHER_SCRIPT)
    visible: list[Path] = []
    for path in sorted(wanted, key=lambda path: (len(path.parts), str(path))):
        if path.exists() and not _is_covered(path, (*_PRIVATE_MOUNTS, *visible)):
            visible.append(path)
    return visible


def _needed_symlinks(policy: SandboxPolicy, visible: list[Path]) -> dict[Path, str]:
    """Links that lead from the policy's own spellings to the bound real paths.

    ``/lib64`` or a virtualenv's ``bin/python`` is usually a symlink, and an
    empty root has none of them.
    """
    links: dict[Path, str] = {}
    for path in (
        *policy.allow_read_paths,
        *policy.allow_read_files,
        *policy.allowed_exec_paths,
    ):
        for link, target in _symlinks_along(path):
            if not _is_covered(link, (*_PRIVATE_MOUNTS, *visible)):
                links[link] = target
    return links


def _symlinks_along(path: Path) -> Iterator[tuple[Path, str]]:
    """Every symlink the kernel follows while resolving ``path``, in order."""
    current = Path("/")
    pending = list(path.parts[1:])
    followed = 0
    while pending and followed < _MAX_SYMLINKS:
        part = pending.pop(0)
        if part == "..":
            current = current.parent
            continue
        step = current / part
        if not step.is_symlink():
            current = step
            continue
        followed += 1
        target = os.readlink(step)
        yield step, target
        parts = Path(target).parts
        if os.path.isabs(target):
            current, parts = Path("/"), parts[1:]
        pending[:0] = parts


def _is_covered(path: Path, roots: Sequence[Path]) -> bool:
    return any(path.is_relative_to(root) for root in roots)


def _overlaps(denied: Path, policy: SandboxPolicy, visible: list[Path]) -> bool:
    """Whether hiding ``denied`` matters: something bound is in or around it."""
    bound = [*visible, *(Path(root) for root in writable_roots(policy))]
    return _is_covered(denied, bound) or any(
        root.is_relative_to(denied) for root in bound
    )


def _seccomp_argv(argv: Sequence[str], policy: SandboxPolicy) -> list[str]:
    """``argv`` started by the launcher that forbids subprocesses.

    With an exec allowlist nothing may be executed after the launcher, so only
    a script for an allowed Python interpreter can run: it shares the
    launcher's process. Anything else is refused, not run with less isolation.
    """
    if not policy.allowed_exec_paths:
        return [sys.executable, "-I", "-B", str(LAUNCHER_SCRIPT), "exec", *argv]
    interpreter, *rest = argv
    flags = 0
    while flags < len(rest) and rest[flags] in ("-I", "-B"):
        flags += 1
    allowed = {str(path) for path in policy.executable_paths}
    if (
        interpreter not in allowed
        or os.path.realpath(interpreter) != os.path.realpath(sys.executable)
        or "-I" not in rest[:flags]
        or not rest[flags:]
        or not os.path.isabs(rest[flags])
    ):
        raise SandboxUnavailableError(
            (
                "bwrap: an exec allowlist without subprocesses can only run "
                "`python -I <absolute script path>`",
            )
        )
    return [
        interpreter,
        *rest[:flags],
        str(LAUNCHER_SCRIPT),
        "script",
        *rest[flags:],
    ]


def _is_strict_child(path: Path, parent: Path) -> bool:
    return path != parent and str(path).startswith(f"{str(parent).rstrip('/')}/")


class BwrapBackend:
    """Confine commands with bubblewrap's namespaces, plus seccomp when needed."""

    name = "bwrap"

    def __init__(
        self, *, binary: str | None = None, runner: SandboxRunner = run_probe
    ) -> None:
        self._binary = binary
        self._runner = runner

    async def unavailable_reason(self, policy: SandboxPolicy) -> str | None:
        machine = os.uname().machine
        if not policy.allow_subprocess and not seccomp_launcher.supported(machine):
            return f"no seccomp filter to forbid subprocesses on {machine}"
        if self._command() is None:
            return "`bwrap` not found on PATH"
        if policy.allow_subprocess:
            return await probe_reason(self, policy, self._runner)
        # Starting is not enough here: ask the kernel whether it refuses.
        probe = [sys.executable, "-I", "-B", str(LAUNCHER_SCRIPT), "probe"]
        if policy.allowed_exec_paths:
            probe.append("exec")
        try:
            return await probe_reason(self, policy, self._runner, command=probe)
        except SandboxUnavailableError as exc:
            return "; ".join(exc.reasons)

    async def wrap(self, argv: Sequence[str], policy: SandboxPolicy) -> list[str]:
        command = argv if policy.allow_subprocess else _seccomp_argv(argv, policy)
        return [self._command() or "bwrap", *build_bwrap_args(policy), "--", *command]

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
