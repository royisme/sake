"""Harness phase policy for tool execution."""

import re
import shlex
from pathlib import Path

from sake.agent.runtime.types import ToolPolicyCallback, ToolPolicyRequest
from sake.agent.tools import ToolPermission, ToolSideEffect
from sake.agent.tools.policy import PolicyDecision
from sake.capability.workflow import HarnessPhase

# Git subcommands that move the repository's lifecycle forward. Denied in every
# phase: the harness owns branch/commit/push, never the model.
_LIFECYCLE_GIT_SUBCOMMANDS = frozenset(
    {
        "commit",
        "push",
        "reset",
        "merge",
        "checkout",
        "switch",
        "restore",
        "rebase",
        "cherry-pick",
        "revert",
        "stash",
    }
)
# Git subcommands that only ever write (no read-only form worth allowing).
_MUTATING_GIT_SUBCOMMANDS = frozenset(
    {
        "add",
        "rm",
        "mv",
        "apply",
        "am",
        "clean",
        "gc",
        "prune",
        "worktree",
        "submodule",
        "update-index",
        "notes",
        "update-ref",
        "write-tree",
        "commit-tree",
        "filter-branch",
    }
)
# `git branch`/`git tag` list by default and mutate with a flag or a positional.
_GIT_REF_MUTATING_FLAGS = frozenset(
    {
        "-d",
        "-D",
        "-m",
        "-M",
        "-a",
        "-f",
        "-u",
        "-c",
        "--delete",
        "--move",
        "--force",
        "--copy",
        "--set-upstream-to",
    }
)
# Commands that write to the workspace. Allowed in EXECUTION (that is the point
# of the phase) and denied in VERIFICATION, which must stay read-only.
_MUTATING_COMMANDS = frozenset(
    {
        "rm",
        "mv",
        "cp",
        "touch",
        "mkdir",
        "rmdir",
        "chmod",
        "chown",
        "ln",
        "truncate",
        "dd",
        "tee",
        "install",
        "shred",
        "rsync",
        "patch",
        "ed",
    }
)
# Editors that only write when given an in-place flag.
_INPLACE_EDITORS = frozenset({"sed", "perl"})
_DANGEROUS_SNIPPETS = ("rm -rf", "sudo ", "nohup ")
# Only a lone `&` backgrounds a command. Everything else that contains an
# ampersand is chaining (`&&`, `|&`) or a redirection (`&>`, `>&2`, `2>&1`,
# `<&3`), which are all safe to run in the foreground.
_BACKGROUNDING = re.compile(r"(?<![&|<>])&(?![&>])")
# Command separators: every segment gets its own verb check, so `cd x && git
# push` cannot hide a lifecycle command behind a prefix.
_SEGMENT_SPLIT = re.compile(r"&&|\|\||\|&|\||;|\n")
_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# Prefixes that only wrap another command.
_WRAPPERS = frozenset({"env", "command", "time", "nice", "exec", "builtin"})
# Bare redirection operators whose target is the next token.
_REDIRECT_OPERATORS = frozenset({">", ">>", ">|", "&>", "&>>"})
# Attached form: `>file`, `2>err.log`, `&>log`, `>>file`.
_REDIRECT_TOKEN = re.compile(r"^(?:\d*|&)(?:>{1,2}|>\|)(?P<target>.+)$")
# Redirection targets that do not write a file (fd duplication / discard).
_SAFE_REDIRECT_TARGETS = frozenset({"/dev/null", "&1", "&2", "1", "2", "-"})


def policy_for_phase(
    phase: HarnessPhase,
    *,
    repo_root: Path,
    protected_paths: set[Path] | None = None,
) -> ToolPolicyCallback:
    """Create a runtime policy callback for the given harness phase."""
    protected = {path.as_posix() for path in protected_paths or set()}

    def decide(request: ToolPolicyRequest) -> PolicyDecision:
        if phase == HarnessPhase.PLANNING:
            if request.side_effect == ToolSideEffect.READ:
                return PolicyDecision(allowed=True, reason="planning read allowed")
            return PolicyDecision(
                allowed=False,
                reason="planning phase is read-only",
                fatal=False,
            )
        if phase == HarnessPhase.EXECUTION:
            return _execution_decision(request, repo_root, protected)
        if phase == HarnessPhase.VERIFICATION:
            return _verification_decision(request)
        return PolicyDecision(
            allowed=False,
            reason=f"tools are not allowed during {phase.value}",
            fatal=False,
        )

    return decide


def _execution_decision(
    request: ToolPolicyRequest,
    repo_root: Path,
    protected: set[str],
) -> PolicyDecision:
    if request.permission == ToolPermission.RUN_SHELL:
        return _shell_request_decision(request, read_only=False)
    path = _argument_value(request, "path")
    if path and _is_protected(path, repo_root, protected):
        return PolicyDecision(
            allowed=False,
            reason=f"protected path cannot be modified: {path}",
            fatal=True,
        )
    return PolicyDecision(allowed=True, reason="execution allowed")


def _verification_decision(request: ToolPolicyRequest) -> PolicyDecision:
    if request.side_effect == ToolSideEffect.READ:
        return PolicyDecision(allowed=True, reason="verification read allowed")
    if request.permission == ToolPermission.RUN_SHELL:
        return _shell_request_decision(request, read_only=True)
    return PolicyDecision(
        allowed=False,
        reason="verification allows only read and bounded shell commands",
    )


def _shell_request_decision(
    request: ToolPolicyRequest, *, read_only: bool
) -> PolicyDecision:
    """Deny shell-class tools (``run_code``, ``job_*``) that carry no ``cmd``."""
    cmd = _argument_value(request, "cmd")
    if cmd is None:
        return PolicyDecision(
            allowed=False,
            reason=f"{request.tool_name} has no shell command this phase can inspect",
        )
    return _shell_decision(cmd, read_only=read_only)


def _shell_decision(cmd: str, *, read_only: bool) -> PolicyDecision:
    """Gate one shell command for the current phase.

    Both phases deny dangerous snippets, backgrounding, and git lifecycle
    subcommands — in **every** command segment, so `cd x && git push` and
    `git -C . commit` are caught, not just a leading `git push`. ``read_only``
    (the VERIFICATION phase) additionally denies anything that writes to the
    workspace: mutating commands, in-place editors, git subcommands with no
    read-only form, and redirections to a real file. Configured verification
    commands do not come through here — the harness runs those itself
    (``workflow_verification.run_verification``).
    """
    stripped = cmd.strip()
    if any(snippet in stripped for snippet in _DANGEROUS_SNIPPETS):
        return PolicyDecision(allowed=False, reason="dangerous shell command denied")
    if _BACKGROUNDING.search(stripped):
        return PolicyDecision(allowed=False, reason="backgrounding denied")
    for tokens in _segments(stripped):
        verb, args = _verb_and_args(tokens)
        if verb is None:
            continue
        if verb == "git":
            subcommand, rest = _git_subcommand(args)
            if _git_denied(subcommand, rest, read_only=read_only):
                return PolicyDecision(
                    allowed=False, reason="lifecycle git command denied"
                )
        if not read_only:
            continue
        if verb in _MUTATING_COMMANDS or _edits_in_place(verb, args):
            return PolicyDecision(
                allowed=False, reason="verification phase is read-only"
            )
        if _writes_a_file(tokens):
            return PolicyDecision(
                allowed=False, reason="verification phase is read-only"
            )
    return PolicyDecision(allowed=True, reason="shell command allowed")


def _segments(cmd: str) -> list[list[str]]:
    """Split a command line into per-segment token lists."""
    segments: list[list[str]] = []
    for raw in _SEGMENT_SPLIT.split(cmd):
        piece = raw.strip()
        if not piece:
            continue
        try:
            tokens = shlex.split(piece)
        except ValueError:  # unbalanced quotes — fall back to whitespace
            tokens = piece.split()
        if tokens:
            segments.append(tokens)
    return segments


def _verb_and_args(tokens: list[str]) -> tuple[str | None, list[str]]:
    """Return one segment's command verb (basename) and its arguments."""
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if _ENV_ASSIGNMENT.match(token) or Path(token).name in _WRAPPERS:
            index += 1
            continue
        break
    if index >= len(tokens):
        return None, []
    return Path(tokens[index]).name, tokens[index + 1 :]


def _git_subcommand(args: list[str]) -> tuple[str | None, list[str]]:
    """Return git's subcommand and the arguments after it.

    Global options (``-C <path>``, ``-c k=v``, ``--git-dir=…``) are skipped so
    ``git -C . commit`` is seen as ``commit``.
    """
    index = 0
    while index < len(args):
        token = args[index]
        if token in {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}:
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        return token, args[index + 1 :]
    return None, []


def _git_denied(subcommand: str | None, args: list[str], *, read_only: bool) -> bool:
    """Whether this git invocation is denied for the phase.

    ``args`` are the arguments *after* the subcommand.
    """
    if subcommand is None:
        return False
    if subcommand in _LIFECYCLE_GIT_SUBCOMMANDS:
        return True
    if subcommand in {"branch", "tag"}:
        # Listing (`git branch`, `git branch -r`) is read-only in every phase;
        # a positional or a mutating flag is not.
        return any(
            arg in _GIT_REF_MUTATING_FLAGS or not arg.startswith("-") for arg in args
        )
    return read_only and subcommand in _MUTATING_GIT_SUBCOMMANDS


def _edits_in_place(verb: str, args: list[str]) -> bool:
    """Whether an editor invocation rewrites its input file."""
    if verb not in _INPLACE_EDITORS:
        return False
    return any(arg == "--in-place" or arg.startswith("-i") for arg in args)


def _writes_a_file(tokens: list[str]) -> bool:
    """Whether any redirection in this segment targets a real file."""
    expect_target = False
    for token in tokens:
        if expect_target:
            if not _safe_redirect_target(token):
                return True
            expect_target = False
            continue
        if token in _REDIRECT_OPERATORS:
            expect_target = True
            continue
        match = _REDIRECT_TOKEN.match(token)
        if match and not _safe_redirect_target(match.group("target")):
            return True
    return False


def _safe_redirect_target(target: str) -> bool:
    return target in _SAFE_REDIRECT_TARGETS or target.startswith("&")


def _argument_value(request: ToolPolicyRequest, name: str) -> str | None:
    value = getattr(request.arguments, name, None)
    return str(value) if value is not None else None


def _is_protected(path: str, repo_root: Path, protected: set[str]) -> bool:
    root = repo_root.resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        normalized = candidate.resolve().relative_to(root).as_posix()
    except ValueError:
        # Anything outside the repo root is off-limits during execution.
        return True
    return normalized in protected
