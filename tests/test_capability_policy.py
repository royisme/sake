"""Tests for the harness phase tool policy."""

from pathlib import Path

import pytest

from sake.agent.runtime.types import ToolPolicyRequest
from sake.agent.tools import ToolPermission, ToolSideEffect
from sake.capability.policy import policy_for_phase
from sake.capability.tools import BashInput, WriteInput
from sake.capability.workflow import HarnessPhase


def _bash_request(cmd: str, workspace: Path) -> ToolPolicyRequest:
    return ToolPolicyRequest(
        tool_name="bash",
        permission=ToolPermission.RUN_SHELL,
        side_effect=ToolSideEffect.WRITE,
        arguments=BashInput(cmd=cmd),
        workspace=workspace,
    )


def _write_request(path: str, workspace: Path) -> ToolPolicyRequest:
    return ToolPolicyRequest(
        tool_name="write",
        permission=ToolPermission.WRITE_WORKSPACE,
        side_effect=ToolSideEffect.WRITE,
        arguments=WriteInput(path=path, content="x"),
        workspace=workspace,
    )


@pytest.mark.parametrize("phase", [HarnessPhase.EXECUTION])
@pytest.mark.parametrize(
    ("cmd", "allowed"),
    [
        ("sleep 1 &", False),
        ("sleep 1 & echo done", False),
        ("a && b", True),
        ("ruff check 2>&1", True),
        ("pytest 2>&1 | tail", True),
        ("make &> log", True),
        ("cmd >&2", True),
        ("cmd |& other", True),
        ("cmd <&3", True),
    ],
)
def test_shell_policy_rejects_only_real_backgrounding(
    tmp_path: Path, phase: HarnessPhase, cmd: str, allowed: bool
) -> None:
    policy = policy_for_phase(phase, repo_root=tmp_path)

    decision = policy(_bash_request(cmd, tmp_path))

    assert decision.allowed is allowed


def test_relative_path_normalized_before_protected_check(tmp_path: Path) -> None:
    """`x/../secret.env` must resolve to the protected `secret.env`."""
    (tmp_path / "x").mkdir()
    (tmp_path / "secret.env").write_text("token", encoding="utf-8")
    policy = policy_for_phase(
        HarnessPhase.EXECUTION,
        repo_root=tmp_path,
        protected_paths={Path("secret.env")},
    )

    decision = policy(_write_request("x/../secret.env", tmp_path))

    assert decision.allowed is False
    assert decision.fatal is True


def test_absolute_protected_path_is_denied(tmp_path: Path) -> None:
    policy = policy_for_phase(
        HarnessPhase.EXECUTION,
        repo_root=tmp_path,
        protected_paths={Path("secret.env")},
    )

    decision = policy(_write_request(str(tmp_path / "secret.env"), tmp_path))

    assert decision.allowed is False
    assert decision.fatal is True


def test_absolute_path_outside_repo_is_protected(tmp_path: Path) -> None:
    policy = policy_for_phase(HarnessPhase.EXECUTION, repo_root=tmp_path)

    decision = policy(_write_request(str(tmp_path.parent / "outside.txt"), tmp_path))

    assert decision.allowed is False
    assert decision.fatal is True


def test_unprotected_path_inside_repo_is_allowed(tmp_path: Path) -> None:
    policy = policy_for_phase(
        HarnessPhase.EXECUTION,
        repo_root=tmp_path,
        protected_paths={Path("secret.env")},
    )

    decision = policy(_write_request("src/app.py", tmp_path))

    assert decision.allowed is True


@pytest.mark.parametrize(
    "cmd",
    [
        "rm -fr build",
        "mv a b",
        "cp a b",
        "touch new.txt",
        "mkdir out",
        "tee log.txt",
        "sed -i s/a/b/ file.txt",
        "perl -i -pe s/a/b/ file.txt",
        "echo x > out.txt",
        "echo x >> out.txt",
        "make &> log",
        "git add .",
        "git -C . commit -m x",
        "cd sub && git push",
        "git stash",
        "git branch feature-x",
    ],
)
def test_verification_phase_denies_workspace_writes(tmp_path: Path, cmd: str) -> None:
    """VERIFICATION must stay read-only: no mutation, no file redirection, and no
    git subcommand without a read-only form — in any command segment."""
    policy = policy_for_phase(HarnessPhase.VERIFICATION, repo_root=tmp_path)

    decision = policy(_bash_request(cmd, tmp_path))

    assert decision.allowed is False


@pytest.mark.parametrize(
    "cmd",
    [
        "pytest -q",
        "ruff check 2>&1 | tail -20",
        'python -c "print(1)"',
        "ls -la src",
        "rg --line-number foo src",
        "git status --short",
        "git diff --stat",
        "git log --oneline -3",
        "pytest -q > /dev/null",
        "cmd 2>&1",
        "make &> /dev/null",
        "git branch",
        "sed -n 1,20p file.txt",
    ],
)
def test_verification_phase_allows_read_only_shell(tmp_path: Path, cmd: str) -> None:
    """Ordinary verification commands keep working."""
    policy = policy_for_phase(HarnessPhase.VERIFICATION, repo_root=tmp_path)

    decision = policy(_bash_request(cmd, tmp_path))

    assert decision.allowed is True


@pytest.mark.parametrize(
    "cmd",
    [
        "git commit -m x",
        "git -C . push",
        "cd sub && git push origin main",
        "git stash",
        "git branch -D feature",
        "git branch feature",
        "FOO=1 git reset --hard",
        "env git merge main",
    ],
)
def test_execution_phase_denies_lifecycle_git_in_any_segment(
    tmp_path: Path, cmd: str
) -> None:
    """A lifecycle git command is denied wherever it sits in the command line,
    not only as the leading token."""
    policy = policy_for_phase(HarnessPhase.EXECUTION, repo_root=tmp_path)

    decision = policy(_bash_request(cmd, tmp_path))

    assert decision.allowed is False


@pytest.mark.parametrize(
    "cmd",
    ["rm -fr build", "echo x > out.txt", "git add .", "sed -i s/a/b/ f"],
)
def test_execution_phase_still_allows_writes(tmp_path: Path, cmd: str) -> None:
    """EXECUTION is the phase that writes; only lifecycle git and the dangerous
    snippets stay denied there."""
    policy = policy_for_phase(HarnessPhase.EXECUTION, repo_root=tmp_path)

    decision = policy(_bash_request(cmd, tmp_path))

    assert decision.allowed is True
