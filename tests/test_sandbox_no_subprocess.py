"""Linux ``allow_subprocess=False``: seccomp launcher plus bwrap allowlist."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
import signal
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from sake.capability.codemode.sandbox import build_worker_policy
from sake.capability.sandbox import (
    BwrapBackend,
    SandboxPolicy,
    SandboxUnavailableError,
    build_bwrap_args,
    bwrap,
    run_probe,
)
from sake.capability.sandbox.seccomp_launcher import build_filter, supported

needs_bwrap = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap") is None,
    reason="needs bubblewrap on Linux",
)

_ALLOW = 0x7FFF0000
_EPERM = 0x00050000 | errno.EPERM
_ENOSYS = 0x00050000 | errno.ENOSYS
_THREAD = 0x00010000
_X86, _ARM = 0xC000003E, 0xC00000B7


def _verdict(program: bytes, audit: int, number: int, flags: int = 0) -> int:
    """Interpret the few BPF instructions the filter uses."""
    data = struct.pack("=IIQQ", number, audit, 0, flags)
    code = list(struct.iter_unpack("=HBBI", program))
    at = loaded = 0
    while True:
        operation, on_true, on_false, value = code[at]
        at += 1
        if operation == 0x06:
            return value
        if operation == 0x20:
            (loaded,) = struct.unpack_from("=I", data, value)
            continue
        matched = {
            0x15: loaded == value,
            0x35: loaded >= value,
            0x45: bool(loaded & value),
        }[operation]
        at += on_true if matched else on_false


@pytest.mark.parametrize(
    ("machine", "audit", "clone", "refused", "execs"),
    [
        ("x86_64", _X86, 56, (57, 58, 272, 308), (59, 322)),
        ("aarch64", _ARM, 220, (97, 268), (221, 281)),
    ],
)
def test_filter_refuses_processes_but_not_threads(
    machine: str, audit: int, clone: int, refused: tuple[int, ...], execs: tuple[int]
) -> None:
    forks = build_filter(machine, deny_exec=False)
    locked = build_filter(machine, deny_exec=True)
    for program in (forks, locked):
        assert _verdict(program, audit, clone, signal.SIGCHLD) == _EPERM
        assert _verdict(program, audit, clone, _THREAD) == _ALLOW
        assert _verdict(program, audit, 435) == _ENOSYS
        assert {_verdict(program, audit, nr) for nr in refused} == {_EPERM}
        assert _verdict(program, audit, 0) == _ALLOW
        # A foreign syscall table (32-bit, x32) must not slip past the numbers.
        assert _verdict(program, 0x40000003, 2) == _EPERM
        assert _verdict(program, audit, 0x40000000 | 57) == _EPERM
    assert {_verdict(forks, audit, nr) for nr in execs} == {_ALLOW}
    assert {_verdict(locked, audit, nr) for nr in execs} == {_EPERM}


async def test_unknown_architecture_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not supported("riscv64")
    monkeypatch.setattr(bwrap.seccomp_launcher, "supported", lambda _: False)

    reason = await BwrapBackend(binary="/fake/bwrap").unavailable_reason(
        build_worker_policy(tmp_path)
    )

    assert reason is not None
    assert "seccomp" in reason


async def test_a_filter_that_does_not_hold_fails_closed(tmp_path: Path) -> None:
    async def leaky(argv: Any) -> tuple[int, str]:
        assert argv[-2:] == ["probe", "exec"]
        return 1, "seccomp filter did not stop a fork\n"

    if not supported(os.uname().machine):
        pytest.skip("no filter for this architecture")
    reason = await BwrapBackend(binary="/fake/bwrap", runner=leaky).unavailable_reason(
        build_worker_policy(tmp_path)
    )

    assert reason == "probe exited 1: seccomp filter did not stop a fork"


@pytest.mark.parametrize(
    "argv",
    [
        ["/usr/bin/true"],
        [sys.executable, "/abs/script.py"],
        [sys.executable, "-I", "-c", "pass"],
        [sys.executable, "-I", "relative.py"],
        [sys.executable, "-I"],
    ],
)
async def test_exec_allowlist_refuses_what_it_cannot_lock(
    tmp_path: Path, argv: list[str]
) -> None:
    policy = build_worker_policy(tmp_path)

    with pytest.raises(SandboxUnavailableError, match="exec allowlist"):
        await BwrapBackend(binary="/fake/bwrap").wrap(argv, policy)


def test_read_allowlist_never_binds_the_host_root(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    (real_dir / "sub").mkdir(parents=True)
    (tmp_path / "link").symlink_to("real")
    policy = SandboxPolicy(
        workspace_root=tmp_path,
        allow_read_paths=(tmp_path / "link" / "sub", Path("/dev")),
        deny_read_paths=(tmp_path / "unrelated",),
    )
    (tmp_path / "unrelated").mkdir()

    args = build_bwrap_args(policy)

    root = Path(os.path.realpath(tmp_path))
    binds = [args[i + 1] for i, arg in enumerate(args) if arg == "--ro-bind"]
    assert binds == [str(root / "real" / "sub")]
    at = args.index("--symlink")
    assert args[at + 1 : at + 3] == ["real", str(root / "link")]
    assert args[-2:] == ["--remount-ro", "/"]
    assert str(root / "unrelated") not in args


_ESCAPES = """
import ctypes, json, os, signal, socket, subprocess, sys, threading

results = {}

def attempt(name, action):
    try:
        action()
    except OSError as exc:
        results[name] = exc.errno
    else:
        results[name] = "ESCAPED"

def fork():
    if os.fork() == 0:
        os._exit(0)

def raw_clone3():
    libc = ctypes.CDLL(None, use_errno=True)
    args = (ctypes.c_uint64 * 11)()
    args[4] = signal.SIGCHLD
    pid = libc.syscall(435, ctypes.byref(args), ctypes.sizeof(args))
    if pid == 0:
        os._exit(0)
    if pid < 0:
        raise OSError(ctypes.get_errno(), "clone3")

def unshare():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(0x10000000) != 0:
        raise OSError(ctypes.get_errno(), "unshare")

def write(path):
    with open(path, "w") as handle:
        handle.write("x")

config = json.loads(sys.argv[1])
attempt("fork", fork)
attempt("clone3", raw_clone3)
attempt("unshare", unshare)
attempt("subprocess", lambda: subprocess.run([sys.executable, "-V"]))
attempt("posix_spawn", lambda: os.posix_spawn(sys.executable, ["p", "-V"], {}))
attempt("exec_other", lambda: os.execv("/bin/echo", ["echo", "BAD"]))
attempt("exec_self", lambda: os.execv(sys.executable, ["python", "-V"]))
attempt("read_outside", lambda: open(config["secret"]).read())
attempt("read_passwd", lambda: open("/etc/passwd").read())
attempt("write_root", lambda: write("/new-file"))
attempt("write_tmp", lambda: write("/tmp/new-file"))
attempt("write_script", lambda: write(sys.argv[0]))
attempt("network", lambda: socket.create_connection(("127.0.0.1", config["port"]), 2))

seen = []
thread = threading.Thread(target=seen.append, args=("ran",))
thread.start()
thread.join()
results["thread"] = seen
status = dict(
    line.split(":", 1) for line in open("/proc/self/status").read().splitlines()
)
results["caps"] = int(status["CapEff"], 16) | int(status["CapPrm"], 16)
results["pids"] = [name for name in os.listdir("/proc") if name.isdigit()]
print(json.dumps(results))
"""


@needs_bwrap
async def test_worker_policy_holds_against_real_escape_attempts(
    tmp_path: Path,
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret", encoding="utf-8")
    script = tmp_path / "escapes.py"
    script.write_text(_ESCAPES, encoding="utf-8")
    policy = build_worker_policy(tmp_path)
    policy = policy.model_copy(
        update={"allow_read_files": (*policy.allow_read_files, script)}
    )
    backend = BwrapBackend()
    assert await backend.unavailable_reason(policy) is None

    with socket.create_server(("127.0.0.1", 0)) as server:
        config = {"secret": str(secret), "port": server.getsockname()[1]}
        argv = [sys.executable, "-I", "-B", str(script), json.dumps(config)]
        returncode, output = await run_probe(await backend.wrap(argv, policy))

    assert returncode == 0, output
    results = json.loads(output)
    assert results.pop("thread") == ["ran"]
    assert results.pop("caps") == 0
    # Alone in its PID namespace: not even bwrap's unfiltered init is there.
    assert results.pop("pids") == ["1"]
    assert results.pop("clone3") == errno.ENOSYS
    for name in ("read_outside", "read_passwd"):
        assert results.pop(name) == errno.ENOENT
    assert results.pop("write_tmp") in (errno.ENOENT, errno.EROFS)
    for name in ("write_root", "write_script"):
        assert results.pop(name) == errno.EROFS
    assert results.pop("network") in (errno.ECONNREFUSED, errno.ENETUNREACH)
    assert set(results.values()) == {errno.EPERM}, results


@needs_bwrap
async def test_without_an_exec_allowlist_only_new_processes_are_refused(
    tmp_path: Path,
) -> None:
    policy = SandboxPolicy(workspace_root=tmp_path, allow_subprocess=False)
    backend = BwrapBackend()
    assert await backend.unavailable_reason(policy) is None

    done = await run_probe(await backend.wrap(["/bin/echo", "ran"], policy))
    forked = await run_probe(
        await backend.wrap(["/bin/sh", "-c", "/bin/echo LEAK; :"], policy)
    )

    assert done == (0, "ran\n")
    assert forked[0] != 0
    assert "LEAK" not in forked[1]


@needs_bwrap
async def test_killing_bwrap_takes_the_worker_with_it(tmp_path: Path) -> None:
    marker = f"sake-orphan-{os.getpid()}-{time.monotonic_ns()}"
    script = tmp_path / "sleeper.py"
    script.write_text(
        "import time\nprint('up', flush=True)\ntime.sleep(60)\n", encoding="utf-8"
    )
    policy = build_worker_policy(tmp_path)
    policy = policy.model_copy(
        update={"allow_read_files": (*policy.allow_read_files, script)}
    )
    argv = [sys.executable, "-I", "-B", str(script), marker]
    process = await asyncio.create_subprocess_exec(
        *await BwrapBackend().wrap(argv, policy), stdout=asyncio.subprocess.PIPE
    )
    assert process.stdout is not None
    assert await process.stdout.readline() == b"up\n"
    assert _running(marker)

    process.kill()
    await process.wait()

    deadline = time.monotonic() + 5
    while _running(marker) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert not _running(marker)


def _running(marker: str) -> bool:
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if marker.encode() in entry.read_bytes():
                return True
        except OSError:
            continue
    return False
