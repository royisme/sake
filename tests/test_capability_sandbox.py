"""Fail-closed OS sandbox: policy, resolver, backends, diagnosis, integration."""

from __future__ import annotations

import asyncio
import getpass
import os
import subprocess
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
from sake.capability.tools.shell import resolve_shell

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
        self,
        output: str,
        *,
        returncode: int | None,
        policy: SandboxPolicy,
        cwd: Path | None = None,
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


async def seatbelt_exec(policy: SandboxPolicy, *argv: str) -> tuple[int | None, str]:
    backend = SeatbeltBackend()
    return await run_probe(await backend.wrap(list(argv), policy))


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
    assert "(deny file-write-unlink" not in profile
    assert "(deny file-clone (vnode-type DIRECTORY))" in profile
    assert profile.index("(allow file-write*") < profile.index(
        "(deny file-clone (vnode-type DIRECTORY))"
    )
    assert "(deny appleevent-send)" in profile
    assert profile.index("(deny mach-lookup)") < profile.index("(allow mach-lookup")
    assert "com.apple.mDNSResponder" in profile
    assert profile.index("(deny signal)") < profile.index(
        "(allow signal (target same-sandbox))"
    )
    assert "(deny signal (target others))" not in profile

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
    assert "com.apple.mDNSResponder" not in read_only
    assert "com.apple.system.opendirectoryd.libinfo" in read_only


def test_seatbelt_profile_pins_denied_paths_below_a_writable_root(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    nested = dirs.workspace / "pkg" / "secrets"
    direct = dirs.workspace / "token.txt"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(nested, direct, dirs.secret),
    )

    profile = build_seatbelt_profile(policy)

    assert profile.count("(deny file-write-unlink") == 2
    pinned = f'(deny file-write-unlink (literal "{real(nested.parent)}"))'
    assert pinned in profile
    root_pinned = f'(deny file-write-unlink (literal "{real(dirs.workspace)}"))'
    assert root_pinned in profile
    read_only = SandboxPolicy(workspace_root=dirs.workspace, deny_read_paths=(nested,))
    assert "(deny file-write-unlink" not in build_seatbelt_profile(read_only)


def test_seatbelt_denied_rules_follow_the_read_allowlist(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    secret = dirs.workspace / "pkg" / "secrets"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.workspace,),
        deny_read_paths=(secret,),
        allow_subprocess=False,
    )

    profile = build_seatbelt_profile(policy)

    # A later rule wins, so the denied-path rules must come after the
    # read allowlist or it would reopen the denied paths.
    denied = f'(deny file-read* (subpath "{real(secret)}"))'
    assert profile.index(denied) > profile.index("(allow file-read-data")
    assert profile.index("(deny file-write-unlink") > profile.index(
        "(allow file-write*"
    )
    assert "(deny mach-lookup)" in profile
    assert "(deny signal)" in profile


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
async def test_seatbelt_denied_path_cannot_be_relocated_by_moving_an_ancestor(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    pkg = dirs.workspace / "pkg"
    secret = pkg / "secrets"
    secret.mkdir(parents=True)
    (secret / "token").write_text("s3cret", encoding="utf-8")
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(secret,),
    )

    for moved in (
        f"mv {quote(str(pkg))} {quote(str(dirs.workspace / 'moved'))}",
        f"mv {quote(str(pkg))} {quote(str(dirs.scratch / 'pkg'))}",
    ):
        returncode, denial = await seatbelt_run(policy, moved)
        assert returncode not in (0, None), moved
        assert denial is not None, moved
        assert (denial.kind, denial.path) == (SandboxDenialKind.WRITE_DENIED, real(pkg))

    assert not (dirs.workspace / "moved").exists()
    returncode, denial = await seatbelt_run(policy, f"rm -rf {quote(str(pkg))}")
    assert returncode not in (0, None)
    assert denial is not None
    kept = f"mkdir {quote(str(pkg / 'new'))} && echo x > {quote(str(pkg / 'f.txt'))}"
    assert await seatbelt_run(policy, kept) == (0, None)
    assert (secret / "token").read_text() == "s3cret"


@needs_seatbelt
async def test_seatbelt_workspace_root_cannot_be_moved_away_from_denied_paths(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    env_file = dirs.workspace / ".env"
    env_file.write_text("TOP_SECRET", encoding="utf-8")
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(env_file,),
    )
    escaped = dirs.scratch / "pwn"

    returncode, denial = await seatbelt_run(
        policy, f"mv {quote(str(dirs.workspace))} {quote(str(escaped))}"
    )

    assert returncode not in (0, None)
    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.WRITE_DENIED,
        real(dirs.workspace),
    )
    assert not escaped.exists()
    assert (dirs.workspace / ".env").read_text() == "TOP_SECRET"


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
async def test_seatbelt_cannot_launch_apps_or_write_preferences(
    sandbox_dirs: SimpleNamespace,
) -> None:
    def calculator_running() -> bool:
        found = subprocess.run(["pgrep", "-x", "Calculator"], capture_output=True)
        return found.returncode == 0

    if calculator_running():
        pytest.skip("Calculator is already running")
    policy = SandboxPolicy(workspace_root=sandbox_dirs.workspace)
    domain = "com.sake.test.capability-sandbox"
    plist = Path.home() / "Library/Preferences" / f"{domain}.plist"
    plist.unlink(missing_ok=True)
    try:
        launched = await seatbelt_run(
            policy, "/usr/bin/open -g -j /System/Applications/Calculator.app"
        )
        await asyncio.sleep(1)
        assert launched[0] not in (0, None)
        assert not calculator_running()
        written = await seatbelt_run(
            policy, f"/usr/bin/defaults write {domain} key value"
        )
        assert written[0] not in (0, None)
        assert not plist.exists()
    finally:
        plist.unlink(missing_ok=True)
        if calculator_running():
            subprocess.run(["pkill", "-x", "Calculator"], capture_output=True)


@needs_seatbelt
async def test_seatbelt_spares_outside_processes_but_keeps_account_lookups(
    sandbox_dirs: SimpleNamespace,
) -> None:
    policy = SandboxPolicy(workspace_root=sandbox_dirs.workspace)
    victim = await asyncio.create_subprocess_exec("/bin/sleep", "60")
    await asyncio.sleep(0.2)
    try:
        refused = await seatbelt_run(policy, f"/bin/kill -0 {victim.pid}")
        assert refused[0] not in (0, None)
        assert victim.returncode is None
    finally:
        victim.kill()
        await victim.wait()

    probe = (
        "import getpass, os, subprocess; "
        "child = subprocess.Popen(['/bin/sleep', '30'], start_new_session=True); "
        "child.kill(); child.wait(); "
        "print(getpass.getuser(), os.getuid())"
    )

    returncode, output = await seatbelt_exec(policy, sys.executable, "-c", probe)

    assert (returncode, output.strip()) == (0, f"{getpass.getuser()} {os.getuid()}")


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
        "--unshare-pid",
        "--die-with-parent",
        "--unshare-net",
        "--tmpfs",
        real(dirs.secret),
        "--remount-ro",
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
        "--unshare-pid",
        "--die-with-parent",
        "--bind",
        real(dirs.scratch),
        real(dirs.scratch),
        "--bind",
        real(dirs.workspace),
        real(dirs.workspace),
        "--bind",
        real(dirs.extra),
        real(dirs.extra),
        "--bind",
        "/tmp",
        "/tmp",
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
    ("{sh}: {workspace}/owned.txt: Operation not permitted", 1, None),
    (
        "mv: rename {workspace}/g to {outside}/g: Operation not permitted",
        1,
        "write_denied",
    ),
    (
        "rg: failed to open {outside}/y: Permission denied (os error 1)",
        1,
        "write_denied",
    ),
    ("kill: (4242) - Operation not permitted", 1, "permission_denied"),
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
        assert denial.path.startswith(real(dirs.outside))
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
    assert backend.wrapped == [[resolve_shell(), "-c", "echo hi"]]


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
    assert backend.wrapped == [[resolve_shell(), "-c", "echo hi"]] * 2


def test_scratch_root_refuses_a_filesystem_root_tmpdir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TMPDIR", "/")

    assert base.scratch_root() == os.path.realpath("/tmp")


async def test_rename_refusal_is_named_after_its_destination(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE, workspace_root=dirs.workspace
    )
    line = f"mv: rename {dirs.workspace}/g to {dirs.outside}/g: Operation not permitted"

    denial = await seatbelt_denial(line, returncode=1, policy=policy)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.WRITE_DENIED,
        real(dirs.outside / "g"),
    )


async def test_pinned_ancestor_refusal_is_a_write_denial(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    secret = dirs.workspace / "pkg" / "secrets"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(secret,),
    )
    line = (
        f"mv: rename {dirs.workspace}/pkg to {dirs.workspace}/moved: "
        "Operation not permitted"
    )

    denial = await seatbelt_denial(line, returncode=1, policy=policy)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.WRITE_DENIED,
        real(dirs.workspace / "pkg"),
    )


async def test_read_allowlist_refusal_is_a_read_denial(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.extra,),
    )
    line = f"cat: {dirs.outside}/token: Operation not permitted"

    denial = await seatbelt_denial(line, returncode=1, policy=policy)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.READ_DENIED,
        real(dirs.outside / "token"),
    )


async def test_exec_refusal_under_no_subprocess_policy_is_not_swallowed(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    tool = dirs.workspace / "tool"
    tool.write_text("#!/bin/sh\n", encoding="utf-8")
    tool.chmod(0o755)
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_subprocess=False,
        allowed_exec_paths=(Path("/bin/sh"),),
    )
    line = f"/bin/sh: {tool}: Operation not permitted"

    denial = await seatbelt_denial(line, returncode=1, policy=policy)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.PERMISSION_DENIED,
        real(tool),
    )


@needs_seatbelt
async def test_bash_ordinary_permission_failure_never_asks_to_escalate(
    sandbox_dirs: SimpleNamespace,
) -> None:
    asked: list[ElevationRequest] = []

    async def approve(request: ElevationRequest) -> bool:
        asked.append(request)
        return True

    ops = operations(sandbox_dirs, mode=SandboxMode.WORKSPACE_WRITE, hook=approve)
    target = sandbox_dirs.workspace / "owned.txt"
    target.write_text("x", encoding="utf-8")

    output = await ops.bash(
        BashInput(cmd=f"/usr/sbin/chown root:wheel {quote(str(target))}")
    )

    assert output.metadata["exit_code"] not in (0, None)
    assert output.metadata["sandbox"]["status"] == "sandboxed"
    assert asked == []


def _clonefile_probe(source: Path, target: Path) -> str:
    return (
        "import ctypes, errno; "
        "libc = ctypes.CDLL(None, use_errno=True); "
        f"r = libc.clonefile({str(source)!r}.encode(), {str(target)!r}.encode(), 0); "
        "print(r, errno.errorcode.get(ctypes.get_errno()))"
    )


@needs_seatbelt
async def test_seatbelt_clonefile_cannot_bypass_denied_reads(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    env_file = dirs.workspace / ".env"
    env_file.write_text("TOP_SECRET", encoding="utf-8")
    pkg = dirs.workspace / "pkg"
    secrets = pkg / "secrets"
    secrets.mkdir(parents=True)
    (secrets / "token.txt").write_text("s3cret", encoding="utf-8")
    fake_home = dirs.root / "fakehome"
    ssh = fake_home / ".ssh"
    ssh.mkdir(parents=True)
    (ssh / "id_rsa").write_text("KEY", encoding="utf-8")
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(env_file, secrets, ssh),
    )

    for source, target in (
        (dirs.workspace, dirs.scratch / "c2"),
        (pkg, dirs.workspace / "c1"),
        (fake_home, dirs.scratch / "stolen"),
    ):
        returncode, output = await seatbelt_exec(
            policy, sys.executable, "-c", _clonefile_probe(source, target)
        )
        assert returncode == 0, output
        assert output.strip() == "-1 EPERM", (source, target, output)
        assert not target.exists()

    plain = dirs.workspace / "plain.txt"
    copy = dirs.workspace / "copy.txt"
    plain.write_text("plain", encoding="utf-8")
    returncode, denial = await seatbelt_run(
        policy, f"cp {quote(str(plain))} {quote(str(copy))}"
    )
    assert (returncode, denial) == (0, None)
    assert copy.read_text() == "plain"


async def test_read_only_write_refusal_is_not_misreported_as_allowlist_read(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.READ_ONLY,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.extra,),
    )
    line = f"/bin/sh: {dirs.workspace}/out.txt: Operation not permitted"

    denial = await seatbelt_denial(line, returncode=1, policy=policy)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.WRITE_DENIED,
        real(dirs.workspace / "out.txt"),
    )


async def test_write_operations_with_allowlist_are_write_denials(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.workspace,),
    )
    for line, target in (
        (
            f"mv: rename {dirs.workspace}/owned.txt to {dirs.outside}/x: "
            "Operation not permitted",
            dirs.outside / "x",
        ),
        (
            f"touch: {dirs.outside}/x.txt: Operation not permitted",
            dirs.outside / "x.txt",
        ),
    ):
        denial = await seatbelt_denial(line, returncode=1, policy=policy)
        assert denial is not None
        assert (denial.kind, denial.path) == (
            SandboxDenialKind.WRITE_DENIED,
            real(target),
        )


async def test_ordinary_eperm_inside_writable_root_is_not_a_read_denial(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    line = f"chown: {dirs.workspace}/owned.txt: Operation not permitted"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.extra,),
    )

    assert await seatbelt_denial(line, returncode=1, policy=policy) is None

    pinned = policy.model_copy(update={"deny_read_paths": (dirs.workspace / ".env",)})
    move = f"mv: rename {dirs.workspace} to {dirs.scratch}/pwn: Operation not permitted"
    denial = await seatbelt_denial(move, returncode=1, policy=pinned)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.WRITE_DENIED,
        real(dirs.workspace),
    )


async def test_allow_read_files_matches_exact_paths_only(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_files=(dirs.outside,),
    )
    line = f"cat: {dirs.outside}/x.txt: Operation not permitted"

    denial = await seatbelt_denial(line, returncode=1, policy=policy)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.READ_DENIED,
        real(dirs.outside / "x.txt"),
    )
    assert "allow_read_paths" in denial.message


async def test_read_allowlist_exempts_filesystem_root(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.extra,),
    )

    denial = await seatbelt_denial(
        "cat: /: Operation not permitted", returncode=1, policy=policy
    )

    assert denial is not None
    assert denial.kind is SandboxDenialKind.WRITE_DENIED
    assert denial.path == "/"


async def test_read_denied_wording_distinguishes_policy_sources(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    secret = dirs.secret / "token"
    line = f"cat: {dirs.secret}/token: Operation not permitted"
    denied = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(dirs.secret,),
    )
    allowlisted = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.extra,),
    )

    from_deny = await seatbelt_denial(line, returncode=1, policy=denied)
    from_allowlist = await seatbelt_denial(line, returncode=1, policy=allowlisted)

    assert from_deny is not None and from_allowlist is not None
    assert (from_deny.kind, from_deny.path) == (
        SandboxDenialKind.READ_DENIED,
        real(secret),
    )
    assert (from_allowlist.kind, from_allowlist.path) == (
        SandboxDenialKind.READ_DENIED,
        real(secret),
    )
    assert "deny_read_paths" in from_deny.message
    assert "deny_read_paths" not in from_allowlist.message
    assert "allow_read_paths" in from_allowlist.message


async def test_no_subprocess_without_exec_allowlist_ignores_metadata_eperm(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    line = f"chown: {dirs.workspace}/owned.txt: Operation not permitted"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_subprocess=False,
    )

    assert await seatbelt_denial(line, returncode=1, policy=policy) is None


async def test_no_subprocess_with_exec_allowlist_excludes_metadata_tools(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    line = f"chown: {dirs.workspace}/owned.txt: Operation not permitted"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_subprocess=False,
        allowed_exec_paths=(Path("/bin/sh"),),
    )

    assert await seatbelt_denial(line, returncode=1, policy=policy) is None


@needs_seatbelt
async def test_no_subprocess_metadata_eperm_never_asks_to_escalate(
    sandbox_dirs: SimpleNamespace,
) -> None:
    asked: list[ElevationRequest] = []

    async def approve(request: ElevationRequest) -> bool:
        asked.append(request)
        return True

    dirs = sandbox_dirs
    target = dirs.workspace / "owned.txt"
    target.write_text("x", encoding="utf-8")
    ops = operations(
        dirs,
        mode=SandboxMode.WORKSPACE_WRITE,
        allow_subprocess=False,
        hook=approve,
    )

    output = await ops.bash(
        BashInput(cmd=f"exec /usr/sbin/chown root:wheel {quote(str(target))}")
    )

    assert output.metadata["exit_code"] not in (0, None)
    assert output.metadata["sandbox"]["status"] == "sandboxed"
    assert asked == []


@needs_seatbelt
async def test_chown_on_denied_ancestor_never_asks_to_escalate(
    sandbox_dirs: SimpleNamespace,
) -> None:
    asked: list[ElevationRequest] = []

    async def approve(request: ElevationRequest) -> bool:
        asked.append(request)
        return True

    dirs = sandbox_dirs
    env_file = dirs.workspace / ".env"
    env_file.write_text("TOP_SECRET", encoding="utf-8")
    ops = operations(
        dirs,
        mode=SandboxMode.WORKSPACE_WRITE,
        deny_read_paths=(env_file,),
        hook=approve,
    )

    output = await ops.bash(
        BashInput(cmd=f"/usr/sbin/chown root:wheel {quote(str(dirs.workspace))}")
    )

    assert output.metadata["exit_code"] not in (0, None)
    assert output.metadata["sandbox"]["status"] == "sandboxed"
    assert asked == []


async def test_multi_path_eperm_finds_unreadable_path_behind_pinned(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    env_file = dirs.workspace / ".env"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(env_file,),
    )
    line = f"tar: {dirs.workspace}: Cannot open {env_file}: Operation not permitted"

    denial = await seatbelt_denial(line, returncode=1, policy=policy)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.READ_DENIED,
        real(env_file),
    )
    assert "deny_read_paths" in denial.message


@needs_seatbelt
async def test_chown_relative_path_eperm_never_asks_to_escalate(
    sandbox_dirs: SimpleNamespace,
) -> None:
    asked: list[ElevationRequest] = []

    async def approve(request: ElevationRequest) -> bool:
        asked.append(request)
        return True

    dirs = sandbox_dirs
    sub = dirs.workspace / "sub"
    sub.mkdir()
    (sub / "owned.txt").write_text("x", encoding="utf-8")
    ops = operations(dirs, mode=SandboxMode.WORKSPACE_WRITE, hook=approve)

    output = await ops.bash(BashInput(cmd="/usr/sbin/chown root:wheel sub/owned.txt"))

    assert output.metadata["exit_code"] not in (0, None)
    assert output.metadata["sandbox"]["status"] == "sandboxed"
    assert asked == []


async def test_slash_words_do_not_yield_bogus_paths(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
    )
    for line in (
        "git: origin/main: Operation not permitted",
        "tool: http://example.com/x: Operation not permitted",
        "tool: r/w: Operation not permitted",
        "kill: (4242) - Operation not permitted",
        "fork: Operation not permitted",
    ):
        denial = await seatbelt_denial(line, returncode=1, policy=policy)
        assert denial is not None, line
        assert (denial.kind, denial.path) == (
            SandboxDenialKind.PERMISSION_DENIED,
            None,
        ), line


async def test_path_hints_strip_trailing_punctuation(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
    )
    for line in (
        f"tool: failed on ({dirs.outside}/x): Operation not permitted",
        f"tool: failed on {dirs.outside}/x.: Operation not permitted",
    ):
        denial = await seatbelt_denial(line, returncode=1, policy=policy)
        assert denial is not None
        assert (denial.kind, denial.path) == (
            SandboxDenialKind.WRITE_DENIED,
            real(dirs.outside / "x"),
        )


async def test_erofs_prefers_unwritable_destination_path(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
    )
    line = (
        f"mv: cannot move '{dirs.workspace}/g' to '{dirs.outside}/g': "
        "Read-only file system"
    )

    denial = await bwrap_denial(line, returncode=1, policy=policy)

    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.WRITE_DENIED,
        real(dirs.outside / "g"),
    )


def test_bwrap_nested_denied_paths_skip_covered_children(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    parent = dirs.workspace / "a"
    child = parent / "b"
    child.mkdir(parents=True)
    policy = SandboxPolicy(
        workspace_root=dirs.workspace,
        deny_read_paths=(child, parent),
    )

    args = build_bwrap_args(policy)

    assert args.count(real(parent)) == 2
    assert real(child) not in args


@needs_seatbelt
async def test_seatbelt_clonefile_allows_files_but_blocks_directories(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    env_file = dirs.workspace / ".env"
    env_file.write_text("TOP_SECRET", encoding="utf-8")
    source = dirs.workspace / "src.txt"
    source.write_text("payload", encoding="utf-8")
    target = dirs.workspace / "dst.txt"
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(env_file,),
    )

    returncode, output = await seatbelt_exec(
        policy, sys.executable, "-c", _clonefile_probe(source, target)
    )
    assert returncode == 0, output
    assert output.strip() == "0 None", output
    assert target.read_text() == "payload"

    cloned_dir = dirs.workspace / "cloned"
    returncode, output = await seatbelt_exec(
        policy, sys.executable, "-c", _clonefile_probe(dirs.workspace, cloned_dir)
    )
    assert returncode == 0, output
    assert output.strip() == "-1 EPERM", output
    assert not cloned_dir.exists()


@needs_seatbelt
@pytest.mark.parametrize(
    ("command", "cwd_outside"),
    [
        ("mkdir sub/d", True),
        ("touch README.md", True),
        ("cd {outside} && touch sub/new", False),
        ("cd {outside} && mkdir sub/d", False),
        ("cd {outside} && touch README.md", False),
    ],
)
async def test_relative_path_refusals_are_not_dropped(
    sandbox_dirs: SimpleNamespace, command: str, cwd_outside: bool
) -> None:
    dirs = sandbox_dirs
    (dirs.workspace / "README.md").write_text("keep", encoding="utf-8")
    (dirs.outside / "sub").mkdir()
    cmd = command.format(outside=dirs.outside)
    ops = operations(dirs, mode=SandboxMode.WORKSPACE_WRITE)

    with pytest.raises(ToolExecutionError) as raised:
        await ops.bash(
            BashInput(cmd=cmd, cwd=str(dirs.outside) if cwd_outside else None)
        )

    sandbox = raised.value.metadata["sandbox"]
    assert sandbox["status"] == "denied", (cmd, sandbox)
    assert sandbox["denial"] is not None, cmd


@needs_seatbelt
async def test_metadata_relative_refusal_under_cwd_never_asks_to_escalate(
    sandbox_dirs: SimpleNamespace,
) -> None:
    asked: list[ElevationRequest] = []

    async def approve(request: ElevationRequest) -> bool:
        asked.append(request)
        return True

    dirs = sandbox_dirs
    sub = dirs.workspace / "sub"
    sub.mkdir()
    (dirs.workspace / "owned.txt").write_text("o", encoding="utf-8")
    (sub / "x.txt").write_text("x", encoding="utf-8")
    ops = operations(dirs, mode=SandboxMode.WORKSPACE_WRITE, hook=approve)

    for command in (
        "/usr/sbin/chown root:wheel ../owned.txt",
        "/usr/sbin/chown root:wheel x.txt",
    ):
        output = await ops.bash(BashInput(cmd=command, cwd=str(sub)))
        assert output.metadata["exit_code"] not in (0, None), command
        assert output.metadata["sandbox"]["status"] == "sandboxed", command

    assert asked == []


async def test_context_words_inside_paths_do_not_trigger_false_matches(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    for name in ("remove-me", "move-app", "rm"):
        workspace = dirs.root / name
        workspace.mkdir()
        policy = SandboxPolicy(
            mode=SandboxMode.WORKSPACE_WRITE,
            workspace_root=workspace,
            deny_read_paths=(workspace / ".env",),
        )
        line = f"chown: {workspace}: Operation not permitted"
        assert await seatbelt_denial(line, returncode=1, policy=policy) is None, name

    head = dirs.workspace / "head.txt"
    head.write_text("x", encoding="utf-8")
    read_only = SandboxPolicy(
        mode=SandboxMode.READ_ONLY,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.extra,),
    )
    denial = await seatbelt_denial(
        f"/bin/sh: {head}: Operation not permitted", returncode=1, policy=read_only
    )
    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.WRITE_DENIED,
        real(head),
    )

    install_dir = dirs.workspace / "install"
    install_dir.mkdir()
    install_file = install_dir / "x.txt"
    install_file.write_text("x", encoding="utf-8")
    allowlisted = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.extra,),
    )
    denial = await seatbelt_denial(
        f"cat: {install_file}: Operation not permitted",
        returncode=1,
        policy=allowlisted,
    )
    assert denial is not None
    assert (denial.kind, denial.path) == (
        SandboxDenialKind.READ_DENIED,
        real(install_file),
    )


async def test_refused_exec_excludes_write_context_and_non_executable_paths(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    executable = dirs.workspace / "prog"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    directory = dirs.workspace / "dir"
    directory.mkdir()
    data = dirs.workspace / "data.txt"
    data.write_text("data", encoding="utf-8")
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_subprocess=False,
        allowed_exec_paths=(
            Path("/bin/sh"),
            Path("/bin/rm"),
            Path("/usr/bin/touch"),
        ),
    )
    for line in (
        f"rm: {executable}: Operation not permitted",
        f"touch: {directory}: Operation not permitted",
        f"/bin/sh: {data}: Operation not permitted",
        f"/bin/sh: {directory}: Operation not permitted",
    ):
        assert await seatbelt_denial(line, returncode=1, policy=policy) is None, line


@needs_seatbelt
async def test_uchg_failures_under_no_subprocess_never_ask_to_escalate(
    sandbox_dirs: SimpleNamespace,
) -> None:
    asked: list[ElevationRequest] = []

    async def approve(request: ElevationRequest) -> bool:
        asked.append(request)
        return True

    dirs = sandbox_dirs
    executable = dirs.workspace / "prog"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    directory = dirs.workspace / "locked"
    directory.mkdir()
    data = dirs.workspace / "data.txt"
    data.write_text("data", encoding="utf-8")

    def chflags(flag: str, path: Path) -> None:
        subprocess.run(["/usr/bin/chflags", flag, str(path)], check=True)

    paths = (executable, directory, data)
    for path in paths:
        chflags("uchg", path)
    try:
        for command, allowed in (
            (f"exec /bin/rm {quote(str(executable))}", ("/bin/rm",)),
            (f"exec /usr/bin/touch {quote(str(directory))}", ("/usr/bin/touch",)),
            (f"echo hi > {quote(str(data))}", ()),
        ):
            ops = operations(
                dirs,
                mode=SandboxMode.WORKSPACE_WRITE,
                allow_subprocess=False,
                allowed_exec_paths=tuple(
                    Path(path) for path in ("/bin/sh", "/bin/bash", *allowed)
                ),
                hook=approve,
            )
            output = await ops.bash(BashInput(cmd=command))
            assert output.metadata["exit_code"] not in (0, None), command
            assert output.metadata["sandbox"]["status"] == "sandboxed", command
        assert asked == []
    finally:
        for path in paths:
            chflags("nouchg", path)


async def test_backtick_and_unicode_quoted_paths_are_parsed(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    policy = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
    )
    target = dirs.outside / "cache"
    for line in (
        f"uv: failed to copy `{target}`: Operation not permitted",
        f"uv: failed to copy `{target}`.: Operation not permitted",
        f"uv: failed to copy \u2018{target}\u2019: Operation not permitted",
        f"cargo: failed to write \u201c{target}\u201d: Operation not permitted",
        f"cargo: failed to write \u2018{target}\u2019: Operation not permitted",
    ):
        denial = await seatbelt_denial(line, returncode=1, policy=policy)
        assert denial is not None, line
        assert (denial.kind, denial.path) == (
            SandboxDenialKind.WRITE_DENIED,
            real(target),
        ), line

    owned = dirs.workspace / "owned.txt"
    owned.write_text("x", encoding="utf-8")
    assert (
        await seatbelt_denial(
            f"tool: failed on `{owned}`: Operation not permitted",
            returncode=1,
            policy=policy,
        )
        is None
    )


def test_seatbelt_directory_clone_deny_is_emitted_only_when_hiding_paths(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    plain = build_seatbelt_profile(
        SandboxPolicy(mode=SandboxMode.WORKSPACE_WRITE, workspace_root=dirs.workspace)
    )
    assert "(deny file-clone" not in plain

    allow_paths_only = build_seatbelt_profile(
        SandboxPolicy(
            mode=SandboxMode.WORKSPACE_WRITE,
            workspace_root=dirs.workspace,
            allow_read_paths=(dirs.extra,),
        )
    )
    assert "(deny file-clone" not in allow_paths_only

    with_deny = build_seatbelt_profile(
        SandboxPolicy(
            mode=SandboxMode.WORKSPACE_WRITE,
            workspace_root=dirs.workspace,
            deny_read_paths=(dirs.secret,),
        )
    )
    assert "(deny file-clone (vnode-type DIRECTORY))" in with_deny

    with_read_file = build_seatbelt_profile(
        SandboxPolicy(
            mode=SandboxMode.WORKSPACE_WRITE,
            workspace_root=dirs.workspace,
            allow_read_files=(dirs.outside / "note.txt",),
        )
    )
    assert "(deny file-clone (vnode-type DIRECTORY))" in with_read_file


async def test_absolute_tool_prefix_is_preserved_for_context_matching(
    sandbox_dirs: SimpleNamespace,
) -> None:
    dirs = sandbox_dirs
    sub = dirs.workspace / "sub"
    sub.mkdir()
    (sub / "owned.txt").write_text("x", encoding="utf-8")

    plain = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE, workspace_root=dirs.workspace
    )
    assert (
        await seatbelt_denial(
            "/bin/chown: sub/owned.txt: Operation not permitted",
            returncode=1,
            policy=plain,
            cwd=dirs.workspace,
        )
        is None
    )

    allowlist = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        allow_read_paths=(dirs.extra,),
    )
    read_denial = await seatbelt_denial(
        f"/bin/cat: {dirs.outside}/x.txt: Operation not permitted",
        returncode=1,
        policy=allowlist,
    )
    assert read_denial is not None
    assert (read_denial.kind, read_denial.path) == (
        SandboxDenialKind.READ_DENIED,
        real(dirs.outside / "x.txt"),
    )

    pinned = SandboxPolicy(
        mode=SandboxMode.WORKSPACE_WRITE,
        workspace_root=dirs.workspace,
        deny_read_paths=(dirs.workspace / ".env",),
    )
    move_denial = await seatbelt_denial(
        f"/bin/mv: {dirs.workspace}: Operation not permitted",
        returncode=1,
        policy=pinned,
    )
    assert move_denial is not None
    assert (move_denial.kind, move_denial.path) == (
        SandboxDenialKind.WRITE_DENIED,
        real(dirs.workspace),
    )
