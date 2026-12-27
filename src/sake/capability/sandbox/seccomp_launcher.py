"""Run a command after giving up the right to start processes (Linux only).

bubblewrap has no option that forbids subprocesses, so this stdlib-only script
runs as the first program inside its namespaces and installs a seccomp filter
that neither it nor anything it starts can remove:

- ``exec CMD...`` refuses new processes, then executes ``CMD``.
- ``script FILE...`` also refuses every further ``execve``. The filter cannot
  let one last exec through, so ``FILE`` runs inside this same interpreter.
- ``probe [exec]`` is not a launcher: run under one of the modes above, it exits
  0 only when the kernel really refuses a fork (and, with ``exec``, an exec).
"""

import ctypes
import errno
import os
import runpy
import struct
import sys
import threading
from typing import NamedTuple

_PR_SET_SECCOMP = 22
_PR_SET_NO_NEW_PRIVS = 38
_SECCOMP_MODE_FILTER = 2
_RET_ALLOW = 0x7FFF0000
_RET_ERRNO = 0x00050000
_CLONE_THREAD = 0x00010000
# x32 calls share the x86_64 audit arch but use their own numbers.
_X32_SYSCALL_BIT = 0x40000000

_LOAD = 0x20  # BPF_LD | BPF_W | BPF_ABS
_JUMP_EQ = 0x15  # BPF_JMP | BPF_JEQ | BPF_K
_JUMP_GE = 0x35  # BPF_JMP | BPF_JGE | BPF_K
_JUMP_SET = 0x45  # BPF_JMP | BPF_JSET | BPF_K
_RETURN = 0x06  # BPF_RET | BPF_K

# Offsets into struct seccomp_data; both supported arches are little endian.
_NR_OFFSET = 0
_ARCH_OFFSET = 4
_FIRST_ARG_OFFSET = 16


class _Arch(NamedTuple):
    audit: int
    clone: int
    clone3: int
    execs: tuple[int, ...]  # execve, execveat
    # fork and vfork where they exist, then unshare and setns: a new namespace
    # would hand back capabilities the sandbox dropped.
    refused: tuple[int, ...]


_ARCHES = {
    "x86_64": _Arch(0xC000003E, 56, 435, (59, 322), (57, 58, 272, 308)),
    "aarch64": _Arch(0xC00000B7, 220, 435, (221, 281), (97, 268)),
}


def supported(machine: str) -> bool:
    """Whether a filter exists for ``machine`` (an ``os.uname().machine``)."""
    return machine in _ARCHES


def build_filter(machine: str, *, deny_exec: bool) -> bytes:
    """BPF program refusing process creation, and exec too when ``deny_exec``."""
    arch = _ARCHES[machine]
    refuse = _instruction(_RETURN, _RET_ERRNO | errno.EPERM)
    allow = _instruction(_RETURN, _RET_ALLOW)
    program = [
        _instruction(_LOAD, _ARCH_OFFSET),
        _instruction(_JUMP_EQ, arch.audit, on_true=1),
        refuse,
        _instruction(_LOAD, _NR_OFFSET),
        _instruction(_JUMP_GE, _X32_SYSCALL_BIT, on_false=1),
        refuse,
        # clone3 hides its flags behind a pointer a filter cannot follow. "No
        # such call" makes libc fall back to clone, whose flags are readable.
        _instruction(_JUMP_EQ, arch.clone3, on_false=1),
        _instruction(_RETURN, _RET_ERRNO | errno.ENOSYS),
    ]
    for number in (*arch.refused, *(arch.execs if deny_exec else ())):
        program += [_instruction(_JUMP_EQ, number, on_false=1), refuse]
    program += [
        _instruction(_JUMP_EQ, arch.clone, on_true=1),
        allow,
        # Threads stay available: the worker's watchdog and asyncio use them.
        _instruction(_LOAD, _FIRST_ARG_OFFSET),
        _instruction(_JUMP_SET, _CLONE_THREAD, on_true=1),
        refuse,
        allow,
    ]
    return b"".join(program)


def _instruction(
    code: int, value: int, *, on_true: int = 0, on_false: int = 0
) -> bytes:
    return struct.pack("=HBBI", code, on_true, on_false, value)


class _Program(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def install_filter(*, deny_exec: bool) -> None:
    """Apply the filter to this process, irrevocably; ``OSError`` if refused."""
    raw = build_filter(os.uname().machine, deny_exec=deny_exec)
    buffer = ctypes.create_string_buffer(raw, len(raw))
    program = _Program(len(raw) // 8, ctypes.addressof(buffer))
    _prctl(_PR_SET_NO_NEW_PRIVS, 1, 0)
    _prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.addressof(program))


def _prctl(option: int, second: int, third: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    arguments = [ctypes.c_ulong(value) for value in (second, third, 0, 0)]
    if libc.prctl(ctypes.c_int(option), *arguments) != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"prctl({option}): {os.strerror(code)}")


def _probe(*, expect_exec_denied: bool) -> int:
    try:
        child = os.fork()
    except PermissionError:
        pass
    else:
        if child == 0:
            os._exit(0)
        os.waitpid(child, 0)
        print("seccomp filter did not stop a fork")
        return 1
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()
    if expect_exec_denied:
        try:
            # A missing file would fail with ENOENT if the filter let it through.
            os.execv("/nonexistent-sake-probe", ["probe"])
        except PermissionError:
            pass
        except OSError:
            print("seccomp filter did not stop an exec")
            return 1
    return 0


def main(arguments: list[str]) -> int:
    match arguments:
        case ["exec", command, *rest]:
            install_filter(deny_exec=False)
            os.execvp(command, [command, *rest])
        case ["script", script, *rest]:
            install_filter(deny_exec=True)
            sys.argv = [script, *rest]
            runpy.run_path(script, run_name="__main__")
            return 0
        case ["probe", *rest]:
            return _probe(expect_exec_denied=rest == ["exec"])
    print("usage: seccomp_launcher.py exec|script|probe ...", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
