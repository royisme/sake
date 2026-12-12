"""Fail-closed OS sandbox: policy, resolver, backends, diagnosis, integration."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from shlex import quote
from types import SimpleNamespace
from typing import Any

import pytest

from sake.agent.tools.types import ToolExecutionError
from sake.capability.sandbox import (
    PROBE_COMMAND,
    SANDBOX_DENIED,
    BwrapBackend,
    ElevationHook,
    ElevationRequest,
    SandboxBackend,
    SandboxDenial,
    SandboxDenialKind,
    SandboxDeniedError,
    SandboxMode,
    SandboxOutcome,
    SandboxPolicy,
    SandboxUnavailableError,
    SeatbeltBackend,
    base,
    build_bwrap_args,
    build_seatbelt_profile,
    bwrap,
    platform_backends,
    resolve_sandbox_backend,
    run_probe,
)
from sake.capability.sandbox.diagnostics import bwrap_denial, seatbelt_denial
from sake.capability.tools import LocalOperations
from sake.capability.tools import local as local_module
from sake.capability.tools.schemas import BashInput

needs_seatbelt = pytest.mark.skipif(
    sys.platform != "darwin", reason="seatbelt (sandbox-exec) is macOS-only"
)


def real(path: Path) -> str:
    return os.path.realpath(path)


@pytest.fixture
def sandbox_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Distinct roots: workspace, extra writable, out-of-bounds, secret, scratch."""
    names = ("workspace", "extra", "outside", "secret", "scratch")
    roots = SimpleNamespace(root=tmp_path, **{name: tmp_path / name for name in names})
    for name in names:
        getattr(roots, name).mkdir()
    (roots.secret / "token").write_text("s3cret", encoding="utf-8")
    # Otherwise the real temp dir makes every tmp_path sibling writable.
    monkeypatch.setenv("TMPDIR", str(roots.scratch))
    return roots


@dataclass
class FakeBackend:
    """Scripted backend: records calls, probes as told, never isolates."""

    name: str = "/usr/bin/env"
    reason: str | None = None
    probes: int = 0
    wrapped: list[list[str]] = field(default_factory=list)

    async def unavailable_reason(self, policy: SandboxPolicy) -> str | None:
        self.probes += 1
        return self.reason

    async def wrap(self, argv: Sequence[str], policy: SandboxPolicy) -> list[str]:
        self.wrapped.append(list(argv))
        return [self.name, *argv]

    async def diagnose(
        self, output: str, *, returncode: int | None, policy: SandboxPolicy
    ) -> SandboxDenial | None:
        return None


def operations(
    dirs: SimpleNamespace,
    *,
    hook: ElevationHook | None = None,
    backend: SandboxBackend | None = None,
    **policy: Any,
) -> LocalOperations:
    sandbox_policy = SandboxPolicy(workspace_root=dirs.workspace, **policy)
    return LocalOperations(
        dirs.workspace,
        sandbox_policy=sandbox_policy,
        sandbox_backend=backend,
        elevation_hook=hook,
    )


async def seatbelt_run(
    policy: SandboxPolicy, command: str
) -> tuple[int | None, SandboxDenial | None]:
    backend = SeatbeltBackend()
    argv = await backend.wrap(["/bin/sh", "-c", command], policy)
    returncode, output = await run_probe(argv)
    return returncode, await backend.diagnose(
        output, returncode=returncode, policy=policy
    )


# --- policy ---------------------------------------------------------------


def test_policy_rejects_relative_paths() -> None:
    with pytest.raises(ValueError, match="must be absolute: relative/ws"):
        SandboxPolicy(workspace_root=Path("relative/ws"))
    with pytest.raises(ValueError, match="must be absolute: rel"):
        SandboxPolicy(workspace_root=Path("/"), writable_roots=(Path("rel"),))


def test_policy_roots_follow_mode_and_resolve_to_real_paths(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    (workspace / "secret").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(workspace, target_is_directory=True)
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=link,
        writable_roots=(tmp_path / "extra", tmp_path / "extra"),
        deny_read_paths=(link / "secret",),
    )

    assert policy.write_roots == (Path(real(workspace)), Path(real(tmp_path / "extra")))
    assert policy.unreadable_roots == (Path(real(workspace / "secret")),)
    assert policy.model_dump(mode="json")["mode"] == "workspace_write"
    assert (
        SandboxPolicy(workspace_root=link, writable_roots=(tmp_path,)).write_roots == ()
    )


@pytest.mark.parametrize(
    ("mode", "isolates"),
    [
        (SandboxMode.READ_ONLY, True),
        (SandboxMode.WORKSPACE_WRITE, True),
        (SandboxMode.DANGER_FULL_ACCESS, False),
        (SandboxMode.OFF, False),
    ],
)
def test_policy_needs_isolation_unless_explicitly_disabled(
    mode: SandboxMode, isolates: bool
) -> None:
    assert (
        SandboxPolicy(mode=mode, workspace_root=Path("/")).needs_isolation is isolates
    )


def test_denial_and_outcome_round_trip_as_json() -> None:
    denial = SandboxDenial(
        backend="seatbelt",
        kind=SandboxDenialKind.WRITE_DENIED,
        message="blocked",
        path="/p",
        returncode=1,
    )
    outcome = SandboxOutcome(
        mode=SandboxMode.READ_ONLY, status="elevated", backend="seatbelt", denial=denial
    )

    assert denial.code == SANDBOX_DENIED
    assert denial.summary == "SANDBOX_DENIED: blocked"
    dumped = outcome.model_dump(mode="json")
    assert dumped["denial"] == {
        "backend": "seatbelt",
        "kind": "write_denied",
        "message": "blocked",
        "code": SANDBOX_DENIED,
        "matched_line": "",
        "path": "/p",
        "returncode": 1,
    }
    assert SandboxOutcome.model_validate(dumped) == outcome
    error = SandboxDeniedError(denial)
    assert (str(error), error.denial) == (denial.summary, denial)


# --- resolver -------------------------------------------------------------


async def test_resolver_skips_isolation_for_unisolated_modes() -> None:
    backend = FakeBackend()

    for mode in (SandboxMode.OFF, SandboxMode.DANGER_FULL_ACCESS):
        policy = SandboxPolicy(mode=mode, workspace_root=Path("/"))
        assert await resolve_sandbox_backend(policy, backends=[backend]) is None

    assert backend.probes == 0


async def test_resolver_fail_closed_raises_when_no_backend_starts() -> None:
    broken = FakeBackend(name="seatbelt", reason="sandbox-exec: sandbox_apply failed")
    missing = FakeBackend(name="bwrap", reason="`bwrap` not found on PATH")

    with pytest.raises(SandboxUnavailableError) as raised:
        await resolve_sandbox_backend(
            SandboxPolicy(workspace_root=Path("/")), backends=[broken, missing]
        )

    error = raised.value
    assert error.reasons == (
        "seatbelt: sandbox-exec: sandbox_apply failed",
        "bwrap: `bwrap` not found on PATH",
    )
    assert error.denial.kind is SandboxDenialKind.BACKEND_UNAVAILABLE
    assert error.denial.backend == "none"
    assert error.denial.summary == str(error)
    assert "one-time human approval" in str(error)


async def test_resolver_fail_open_returns_none_only_when_policy_allows_it() -> None:
    policy = SandboxPolicy(workspace_root=Path("/"), fail_closed=False)

    assert (
        await resolve_sandbox_backend(policy, backends=[FakeBackend(reason="down")])
        is None
    )
    assert await resolve_sandbox_backend(policy, backends=[]) is None


async def test_resolver_returns_first_backend_that_starts() -> None:
    down = FakeBackend(name="down", reason="down")
    up = FakeBackend(name="up")
    late = FakeBackend(name="late")

    chosen = await resolve_sandbox_backend(
        SandboxPolicy(workspace_root=Path("/")), backends=[down, up, late]
    )

    assert chosen is up
    assert (down.probes, up.probes, late.probes) == (1, 1, 0)


def test_platform_backends_match_the_host_platform() -> None:
    (mac,) = platform_backends("darwin")
    (linux,) = platform_backends("linux")

    assert isinstance(mac, SeatbeltBackend)
    assert isinstance(linux, BwrapBackend)
    assert platform_backends("win32") == ()


async def test_run_probe_reports_exit_code_and_combined_output() -> None:
    returncode, output = await run_probe(
        ["/bin/sh", "-c", "echo out; echo err >&2; exit 3"]
    )

    assert (returncode, output) == (3, "out\nerr\n")


async def test_run_probe_kills_a_hung_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "PROBE_TIMEOUT_SECONDS", 0.05)

    returncode, output = await run_probe(["/bin/sleep", "5"])

    assert returncode is None
    assert output == "probe exceeded 0.05s"


# --- seatbelt profile -----------------------------------------------------


def test_seatbelt_profile_opens_only_what_the_policy_names(
    sandbox_dirs: SimpleNamespace,
) -> None:
    secret = sandbox_dirs.root / "secret"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=sandbox_dirs.workspace,
        writable_roots=(sandbox_dirs.extra,),
        deny_read_paths=(secret,),
        allow_network=True,
    )

    profile = build_seatbelt_profile(policy)
    assert "(deny network*)" not in profile
    assert profile.index("(deny file-write*)") < profile.index("(allow file-write*")
    for root in (sandbox_dirs.scratch, sandbox_dirs.workspace, sandbox_dirs.extra):
        assert f'(subpath "{real(root)}")' in profile
    denied = f'(subpath "{real(secret)}")'
    assert profile.count(f"(deny file-read* {denied})") == 1
    assert profile.count(f"(deny file-write* {denied})") == 1

    read_only = build_seatbelt_profile(
        policy.model_copy(
            update={"mode": SandboxMode.READ_ONLY, "allow_network": False}
        )
    )
    assert "(deny network*)" in read_only
    assert f'(subpath "{real(sandbox_dirs.workspace)}")' not in read_only
    assert f'(subpath "{real(sandbox_dirs.scratch)}")' not in read_only
    for device in ("/dev/null", "/dev/fd", "/dev/stdout", "/dev/stderr"):
        assert device in read_only


# --- seatbelt, real isolation --------------------------------------------


@needs_seatbelt
async def test_seatbelt_is_available_on_this_host(
    sandbox_dirs: SimpleNamespace,
) -> None:
    policy = SandboxPolicy(workspace_root=sandbox_dirs.workspace)

    assert await SeatbeltBackend().unavailable_reason(policy) is None
    assert await resolve_sandbox_backend(policy, platform="darwin") is not None


@needs_seatbelt
async def test_seatbelt_read_only_blocks_writing_the_workspace(
    sandbox_dirs: SimpleNamespace,
) -> None:
    target = sandbox_dirs.workspace / "notes.txt"

    returncode, denial = await seatbelt_run(
        SandboxPolicy(workspace_root=sandbox_dirs.workspace),
        f"echo hi > {quote(str(target))}",
    )

    assert returncode == 1
    assert denial is not None
    assert denial.kind is SandboxDenialKind.WRITE_DENIED
    assert denial.path == real(target)
    assert not target.exists()


@needs_seatbelt
async def test_seatbelt_workspace_write_confines_writes_to_its_roots(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        writable_roots=(dirs.extra,),
    )
    escape = dirs.workspace / "escape"
    escape.symlink_to(dirs.outside, target_is_directory=True)

    for allowed in (
        dirs.workspace / "in.txt",
        dirs.extra / "in.txt",
        dirs.scratch / "tmp.txt",
    ):
        returncode, denial = await seatbelt_run(
            policy, f"echo hi > {quote(str(allowed))}"
        )
        assert (returncode, denial) == (0, None)

    for blocked in (dirs.outside / "x.txt", escape / "x.txt"):
        returncode, denial = await seatbelt_run(
            policy, f"echo hi > {quote(str(blocked))}"
        )
        assert denial is not None
        assert denial.kind is SandboxDenialKind.WRITE_DENIED
        assert denial.path == real(dirs.outside / "x.txt")

    assert not (dirs.outside / "x.txt").exists()


@needs_seatbelt
async def test_seatbelt_denied_read_paths_cannot_be_read_or_moved(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    secret = dirs.workspace / "secret"
    secret.mkdir()
    (secret / "token").write_text("s3cret", encoding="utf-8")
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(secret,),
    )
    link = dirs.workspace / "link"
    link.symlink_to(secret, target_is_directory=True)

    for command in (
        f"cat {quote(str(secret / 'token'))}",
        f"cat {quote(str(link / 'token'))}",
        f"mv {quote(str(secret / 'token'))} {quote(str(dirs.workspace / 'leaked'))}",
        f"rm {quote(str(secret / 'token'))}",
    ):
        returncode, denial = await seatbelt_run(policy, command)
        assert returncode not in (0, None), command
        assert denial is not None, command
        assert denial.backend == "seatbelt"

    assert (secret / "token").read_text() == "s3cret"
    assert not (dirs.workspace / "leaked").exists()


@needs_seatbelt
async def test_seatbelt_blocks_network_unless_the_policy_allows_it(
    sandbox_dirs: SimpleNamespace,
) -> None:
    policy = SandboxPolicy(workspace_root=sandbox_dirs.workspace)

    returncode, denial = await seatbelt_run(
        policy, "/usr/bin/curl -sS --max-time 5 http://1.1.1.1/"
    )

    assert returncode not in (0, None)
    assert denial is not None
    assert denial.kind is SandboxDenialKind.NETWORK_DENIED


@needs_seatbelt
async def test_seatbelt_read_only_surfaces_the_temp_dir_refusal_python_masks(
    sandbox_dirs: SimpleNamespace,
) -> None:
    returncode, denial = await seatbelt_run(
        SandboxPolicy(workspace_root=sandbox_dirs.workspace),
        f"{quote(sys.executable)} -c 'import tempfile; tempfile.gettempdir()'",
    )

    assert returncode not in (0, None)
    assert denial is not None
    assert denial.kind is SandboxDenialKind.WRITE_DENIED
    assert denial.path == real(sandbox_dirs.scratch)


@needs_seatbelt
async def test_seatbelt_keeps_device_redirects_and_child_processes_working(
    sandbox_dirs: SimpleNamespace,
) -> None:
    command = (
        "echo to-stdout > /dev/stdout; echo to-stderr > /dev/stderr; "
        "echo piped | /usr/bin/tee /dev/null; /bin/sh -c 'echo nested'"
    )

    returncode, denial = await seatbelt_run(
        SandboxPolicy(workspace_root=sandbox_dirs.workspace), command
    )

    assert (returncode, denial) == (0, None)


@needs_seatbelt
async def test_seatbelt_honours_paths_that_need_sbpl_escaping(tmp_path: Path) -> None:
    workspace = tmp_path / 'we "ird\\ dir'
    workspace.mkdir()
    target = workspace / "f.txt"

    returncode, denial = await seatbelt_run(
        SandboxPolicy(mode=SandboxMode.WORKSPACE_WRITE, workspace_root=workspace),
        f"echo hi > {quote(str(target))}",
    )

    assert (returncode, denial) == (0, None)
    assert target.read_text() == "hi\n"


async def test_seatbelt_reports_a_missing_binary_without_probing() -> None:
    probed: list[list[str]] = []

    async def runner(argv: Sequence[str]) -> tuple[int | None, str]:
        probed.append(list(argv))
        return 0, ""

    backend = SeatbeltBackend(binary="/nonexistent/sandbox-exec", runner=runner)

    reason = await backend.unavailable_reason(SandboxPolicy(workspace_root=Path("/")))

    assert reason == "/nonexistent/sandbox-exec is not executable"
    assert probed == []


# --- bwrap ----------------------------------------------------------------


def test_bwrap_args_mirror_the_policy(sandbox_dirs: SimpleNamespace) -> None:
    dirs = sandbox_dirs
    secret_file = dirs.root / "secret.env"
    secret_file.write_text("KEY=1", encoding="utf-8")
    read_only = SandboxPolicy(
        workspace_root=dirs.workspace,
        deny_read_paths=(dirs.secret, secret_file, dirs.root / "absent"),
    )

    assert build_bwrap_args(read_only) == [
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--unshare-net",
        "--tmpfs",
        real(dirs.secret),
        "--ro-bind",
        "/dev/null",
        real(secret_file),
    ]

    writable = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        writable_roots=(dirs.extra,),
        allow_network=True,
    )
    assert build_bwrap_args(writable) == [
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--bind",
        real(dirs.scratch),
        real(dirs.scratch),
        "--bind",
        "/tmp",
        "/tmp",
        "--bind",
        real(dirs.workspace),
        real(dirs.workspace),
        "--bind",
        real(dirs.extra),
        real(dirs.extra),
    ]


async def test_bwrap_wrap_and_probe_share_the_same_options() -> None:
    probed: list[list[str]] = []

    async def runner(argv: Sequence[str]) -> tuple[int | None, str]:
        probed.append(list(argv))
        return 0, ""

    backend = BwrapBackend(binary="/fake/bwrap", runner=runner)
    policy = SandboxPolicy(workspace_root=Path("/"))

    argv = await backend.wrap(["/bin/sh", "-c", "echo hi"], policy)

    assert argv[0] == "/fake/bwrap"
    assert argv[argv.index("--") + 1 :] == ["/bin/sh", "-c", "echo hi"]
    assert await backend.unavailable_reason(policy) is None
    assert probed == [[*argv[: argv.index("--") + 1], PROBE_COMMAND]]


async def test_bwrap_reports_why_it_cannot_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = SandboxPolicy(workspace_root=Path("/"))

    async def no_namespaces(argv: Sequence[str]) -> tuple[int | None, str]:
        return 1, "bwrap: No permissions to creating new namespace\n"

    reason = await BwrapBackend(
        binary="/fake/bwrap", runner=no_namespaces
    ).unavailable_reason(policy)
    assert "the sandbox backend could not start" in reason
    assert "No permissions to creating new namespace" in reason

    async def odd(argv: Sequence[str]) -> tuple[int | None, str]:
        return 1, "something odd"

    reason = await BwrapBackend(binary="/fake/bwrap", runner=odd).unavailable_reason(
        policy
    )
    assert reason == "probe exited 1: something odd"

    monkeypatch.setattr(bwrap.shutil, "which", lambda _: None)
    assert (
        await BwrapBackend().unavailable_reason(policy) == "`bwrap` not found on PATH"
    )


# --- dialect diagnostics --------------------------------------------------

SEATBELT_CASES = [
    ("{sh}: {outside}/x.txt: Operation not permitted", 1, "write_denied"),
    ("cat: {secret}/token: Operation not permitted", 1, "read_denied"),
    ("cat: {workspace}/link/token: Operation not permitted", 1, "read_denied"),
    (
        "PermissionError: [Errno 1] Operation not permitted: '/outside/p'",
        1,
        "write_denied",
    ),
    ("PermissionError: [Errno 1] Operation not permitted", 1, "permission_denied"),
    (
        "curl: (7) Failed to connect to 1.1.1.1 port 80: Couldn't connect to server",
        7,
        "network_denied",
    ),
    ("cat: /etc/hosts: Permission denied", 1, None),
    ("sandbox-exec: syntax error: expecting ')'", 65, "profile_rejected"),
    ("sandbox-exec: no version specified", 65, "profile_rejected"),
    ("sandbox-exec: sandbox_apply: Operation not permitted", 1, "backend_unavailable"),
    (
        "sandbox-exec: execvp() of '/nope/bin' failed: No such file or directory",
        71,
        None,
    ),
    ("sandbox-exec: execvp() of '/etc/hosts' failed: Permission denied", 71, None),
    ("{sh}: {outside}/x.txt: Operation not permitted", 0, None),
    ("{sh}: {outside}/x.txt: Operation not permitted", None, None),
    ("make: *** [Makefile:3: build] Error 1", 2, None),
    ("", 1, None),
]


@pytest.mark.parametrize(("line", "returncode", "kind"), SEATBELT_CASES)
async def test_seatbelt_dialect_maps_output_to_a_denial_kind(
    sandbox_dirs: SimpleNamespace, line: str, returncode: int | None, kind: str | None
) -> None:
    dirs = sandbox_dirs
    (dirs.workspace / "link").symlink_to(dirs.secret, target_is_directory=True)
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(dirs.secret,),
    )
    output = line.format(
        sh="/bin/sh",
        **{name: getattr(dirs, name) for name in ("outside", "secret", "workspace")},
    )

    denial = await seatbelt_denial(output, returncode=returncode, policy=policy)

    assert (denial.kind if denial else None) == (kind and SandboxDenialKind(kind))
    if kind == "write_denied" and "{outside}" in line:
        assert denial.path == real(dirs.outside / "x.txt")
    if kind == "read_denied":
        assert denial.path == real(dirs.secret / "token")
    if denial is not None:
        assert (denial.backend, denial.returncode, denial.matched_line) == (
            "seatbelt",
            returncode,
            output,
        )


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("bwrap: No permissions to creating new namespace", "backend_unavailable"),
        (
            "bwrap: setting permissions on namespace failed: Operation not permitted",
            "backend_unavailable",
        ),
        (
            "bwrap: Can't find source path /nope: No such file or directory",
            "profile_rejected",
        ),
        ("bwrap: Unknown option --bogus", "profile_rejected"),
        ("bwrap: execvp true: No such file or directory", None),
        ("touch: /srv/x: Read-only file system", "write_denied"),
        ("wget: failed: Network is unreachable.", "network_denied"),
        ("python: [Errno -3] Temporary failure in name resolution", "network_denied"),
        ("my-tool: bwrap: Can't find source path /nope", None),
    ],
)
async def test_bwrap_dialect_maps_output_to_a_denial_kind(
    line: str, kind: str | None
) -> None:
    policy = SandboxPolicy(workspace_root=Path("/"))

    denial = await bwrap_denial(line, returncode=1, policy=policy)

    assert (denial.kind if denial else None) == (kind and SandboxDenialKind(kind))
    if denial is not None:
        assert denial.backend == "bwrap"


async def test_network_failures_are_not_denied_when_the_policy_allows_network() -> None:
    policy = SandboxPolicy(workspace_root=Path("/"), allow_network=True)

    curl = "curl: (7) Failed to connect to 10.0.0.1: Couldn't connect to server"
    assert await seatbelt_denial(curl, returncode=7, policy=policy) is None
    assert (
        await bwrap_denial("wget: Network is unreachable", returncode=4, policy=policy)
        is None
    )


async def test_temp_dir_refusal_is_recognised_behind_the_stdlib_message(
    sandbox_dirs: SimpleNamespace,
) -> None:
    line = (
        "FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp']"
    )
    read_only = SandboxPolicy(workspace_root=sandbox_dirs.workspace)

    for denial in (
        await seatbelt_denial(line, returncode=1, policy=read_only),
        await bwrap_denial(line, returncode=1, policy=read_only),
    ):
        assert denial is not None
        assert (denial.kind, denial.path) == (
            SandboxDenialKind.WRITE_DENIED,
            real(sandbox_dirs.scratch),
        )

    writable = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE, workspace_root=sandbox_dirs.workspace
    )
    assert await seatbelt_denial(line, returncode=1, policy=writable) is None


# --- LocalOperations integration ------------------------------------------


async def test_bash_without_policy_keeps_its_output_shape(tmp_path: Path) -> None:
    output = await LocalOperations(tmp_path).bash(BashInput(cmd="echo hi"))

    assert output.content == "hi\n"
    assert output.metadata["exit_code"] == 0
    assert "sandbox" not in output.metadata


@needs_seatbelt
async def test_bash_under_policy_reports_how_the_command_ran(
    sandbox_dirs: SimpleNamespace,
) -> None:
    command = "echo made > in.txt && cat in.txt"

    sandboxed = await operations(sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE).bash(
        BashInput(cmd=command)
    )
    failed = await operations(sandbox_dirs).bash(BashInput(cmd="exit 3"))

    assert sandboxed.metadata["cmd"] == command
    assert sandboxed.metadata["sandbox"] == {
        "mode": "workspace_write",
        "status": "sandboxed",
        "backend": "seatbelt",
        "denial": None,
    }
    assert failed.metadata["exit_code"] == 3
    assert failed.metadata["sandbox"]["status"] == "sandboxed"
    assert failed.metadata["sandbox"]["denial"] is None


@needs_seatbelt
async def test_bash_read_only_blocks_writing_the_workspace(
    sandbox_dirs: SimpleNamespace,
) -> None:
    target = sandbox_dirs.workspace / "notes.txt"
    ops = operations(sandbox_dirs)

    with pytest.raises(ToolExecutionError) as raised:
        await ops.bash(BashInput(cmd=f"echo hi > {quote(str(target))}"))

    sandbox = raised.value.metadata["sandbox"]
    assert str(raised.value).startswith(
        f"{SANDBOX_DENIED}: the sandbox blocked a write to {real(target)}"
    )
    assert sandbox["status"] == "denied"
    assert sandbox["denial"]["kind"] == "write_denied"
    assert not target.exists()
    assert (
        await ops.bash(
            BashInput(cmd=f"cat {quote(str(sandbox_dirs.secret / 'token'))}")
        )
    ).content == "s3cret"


@needs_seatbelt
async def test_bash_workspace_write_still_blocks_sensitive_reads(
    sandbox_dirs: SimpleNamespace,
) -> None:
    ops = operations(
        sandbox_dirs,
        mode=SandboxMode.WORKSPACE_WRITE,
        deny_read_paths=(sandbox_dirs.secret,),
    )

    with pytest.raises(ToolExecutionError) as raised:
        await ops.bash(
            BashInput(cmd=f"cat {quote(str(sandbox_dirs.secret / 'token'))}")
        )

    assert raised.value.metadata["sandbox"]["denial"]["kind"] == "read_denied"


@needs_seatbelt
async def test_bash_refusal_without_hook_raises_a_structured_error(
    sandbox_dirs: SimpleNamespace,
) -> None:
    target = sandbox_dirs.outside / "x.txt"

    with pytest.raises(ToolExecutionError) as raised:
        await operations(sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE).bash(
            BashInput(cmd=f"echo hi > {quote(str(target))}")
        )

    sandbox = raised.value.metadata["sandbox"]
    assert str(raised.value).startswith(SANDBOX_DENIED)
    assert sandbox["status"] == "denied"
    assert sandbox["backend"] == "seatbelt"
    assert sandbox["denial"]["path"] == real(target)
    assert not target.exists()


@needs_seatbelt
async def test_bash_approved_elevation_runs_once_and_audits_the_refusal(
    sandbox_dirs: SimpleNamespace,
) -> None:
    target = sandbox_dirs.outside / "x.txt"
    command = f"echo elevated > {quote(str(target))}"
    requests: list[ElevationRequest] = []

    async def approve(request: ElevationRequest) -> bool:
        requests.append(request)
        return True

    output = await operations(
        sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE, hook=approve
    ).bash(BashInput(cmd=command))

    assert target.read_text() == "elevated\n"
    assert output.metadata["cmd"] == command
    assert output.metadata["sandbox"]["status"] == "elevated"
    assert output.metadata["sandbox"]["denial"]["kind"] == "write_denied"
    assert [(request.command, request.denial.path) for request in requests] == [
        (command, real(target))
    ]


@needs_seatbelt
async def test_bash_declined_elevation_runs_nothing_unsandboxed(
    sandbox_dirs: SimpleNamespace,
) -> None:
    target = sandbox_dirs.outside / "x.txt"
    asked: list[ElevationRequest] = []

    async def decline(request: ElevationRequest) -> bool:
        asked.append(request)
        return False

    with pytest.raises(ToolExecutionError, match=f"^{SANDBOX_DENIED}"):
        await operations(
            sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE, hook=decline
        ).bash(BashInput(cmd=f"echo no > {quote(str(target))}"))

    assert len(asked) == 1
    assert not target.exists()


@needs_seatbelt
async def test_bash_elevation_is_not_sticky(sandbox_dirs: SimpleNamespace) -> None:
    approvals = 0

    async def approve(request: ElevationRequest) -> bool:
        nonlocal approvals
        approvals += 1
        return True

    ops = operations(sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE, hook=approve)
    for name in ("a.txt", "b.txt"):
        output = await ops.bash(
            BashInput(cmd=f"echo x > {quote(str(sandbox_dirs.outside / name))}")
        )
        assert output.metadata["sandbox"]["status"] == "elevated"

    within = await ops.bash(BashInput(cmd="echo ok > in.txt"))

    assert within.metadata["sandbox"]["status"] == "sandboxed"
    assert approvals == 2


async def test_bash_refuses_to_run_unsandboxed_when_no_backend_starts(
    sandbox_dirs: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = sandbox_dirs.outside / "x.txt"
    command = f"echo leaked > {quote(str(target))}"

    async def unavailable(policy: SandboxPolicy) -> SandboxBackend | None:
        raise SandboxUnavailableError(
            ("seatbelt: /usr/bin/sandbox-exec is not executable",)
        )

    monkeypatch.setattr(local_module, "resolve_sandbox_backend", unavailable)

    with pytest.raises(ToolExecutionError) as raised:
        await operations(sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE).bash(
            BashInput(cmd=command)
        )

    sandbox = raised.value.metadata["sandbox"]
    assert "seatbelt: /usr/bin/sandbox-exec is not executable" in str(raised.value)
    assert sandbox["status"] == "denied"
    assert sandbox["backend"] is None
    assert sandbox["denial"]["kind"] == "backend_unavailable"
    assert not target.exists()


async def test_bash_unavailable_backend_still_allows_an_approved_run(
    sandbox_dirs: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = sandbox_dirs.outside / "x.txt"

    async def unavailable(policy: SandboxPolicy) -> SandboxBackend | None:
        raise SandboxUnavailableError(("seatbelt: not executable",))

    async def approve(request: ElevationRequest) -> bool:
        return request.denial.kind is SandboxDenialKind.BACKEND_UNAVAILABLE

    monkeypatch.setattr(local_module, "resolve_sandbox_backend", unavailable)

    output = await operations(
        sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE, hook=approve
    ).bash(BashInput(cmd=f"echo approved > {quote(str(target))}"))

    assert target.read_text() == "approved\n"
    assert output.metadata["sandbox"]["status"] == "elevated"


async def test_bash_unisolated_modes_run_bare_without_consulting_the_sandbox(
    sandbox_dirs: SimpleNamespace,
) -> None:
    target = sandbox_dirs.outside / "x.txt"

    async def never(request: ElevationRequest) -> bool:
        raise AssertionError("an off policy must never escalate")

    for mode in (SandboxMode.OFF, SandboxMode.DANGER_FULL_ACCESS):
        backend = FakeBackend(name="must-not-run")
        output = await operations(
            sandbox_dirs, mode=mode, backend=backend, hook=never
        ).bash(BashInput(cmd=f"echo bare > {quote(str(target))}"))

        assert output.metadata["sandbox"] == {
            "mode": mode.value,
            "status": "unsandboxed",
            "backend": None,
            "denial": None,
        }
        assert (backend.probes, backend.wrapped) == (0, [])


async def test_bash_uses_an_injected_backend_without_probing_platform_ones(
    sandbox_dirs: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never_resolve(policy: SandboxPolicy) -> SandboxBackend | None:
        raise AssertionError("an injected backend must bypass platform resolution")

    monkeypatch.setattr(local_module, "resolve_sandbox_backend", never_resolve)
    backend = FakeBackend()

    output = await operations(
        sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE, backend=backend
    ).bash(BashInput(cmd="echo hi"))

    assert output.metadata["sandbox"]["backend"] == backend.name
    assert backend.wrapped == [["/bin/sh", "-c", "echo hi"]]


async def test_bash_fail_open_policy_runs_bare_and_says_so(
    sandbox_dirs: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = sandbox_dirs.outside / "x.txt"

    async def no_backend(policy: SandboxPolicy) -> SandboxBackend | None:
        return None

    monkeypatch.setattr(local_module, "resolve_sandbox_backend", no_backend)

    output = await operations(
        sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE, fail_closed=False
    ).bash(BashInput(cmd=f"echo open > {quote(str(target))}"))

    assert target.read_text() == "open\n"
    assert output.metadata["sandbox"] == {
        "mode": "workspace_write",
        "status": "unsandboxed",
        "backend": None,
        "denial": None,
    }


async def test_bash_resolves_the_platform_backend_once_per_operations(
    sandbox_dirs: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend()
    resolved = 0

    async def resolve(policy: SandboxPolicy) -> SandboxBackend | None:
        nonlocal resolved
        resolved += 1
        return backend

    monkeypatch.setattr(local_module, "resolve_sandbox_backend", resolve)
    ops = operations(sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE)

    outputs = [await ops.bash(BashInput(cmd="echo hi")) for _ in range(2)]

    assert resolved == 1
    assert [output.content for output in outputs] == ["hi\n", "hi\n"]
    assert backend.wrapped == [["/bin/sh", "-c", "echo hi"]] * 2
