"""Safe git helpers used by the harness."""

import codecs
import subprocess
from pathlib import Path


class GitError(RuntimeError):
    """Raised when a git helper command fails."""


class GitRepo:
    """Small wrapper around non-destructive git operations."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def status_short(self) -> list[str]:
        """Return `git status --short` lines."""
        result = self._git("status", "--short")
        return [line for line in result.stdout.splitlines() if line]

    def current_branch(self) -> str:
        """Return the current branch name, or HEAD for detached checkouts."""
        result = self._git("branch", "--show-current")
        branch = result.stdout.strip()
        return branch or "HEAD"

    def create_or_switch_branch(self, branch: str) -> None:
        """Switch to an existing branch or create a new branch."""
        if self.branch_exists(branch):
            self._git("switch", branch)
        else:
            self._git("switch", "--create", branch)

    def branch_exists(self, branch: str) -> bool:
        """Return whether a local branch exists."""
        result = subprocess.run(
            ["git", "rev-parse", "--verify", f"refs/heads/{branch}"],
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.returncode == 0

    def changed_paths(self) -> set[Path]:
        """Return paths currently reported by short status."""
        return parse_status_paths(self.status_short())

    def stage_paths(self, paths: set[Path]) -> None:
        """Stage explicit paths only."""
        if not paths:
            return
        self._git("add", "--", *(path.as_posix() for path in sorted(paths)))

    def commit(self, message: str) -> str:
        """Create a commit using project hooks and return its SHA."""
        self._git("commit", "-m", message)
        return self.head_sha()

    def push(self, branch: str, remote: str = "origin") -> None:
        """Push a branch without force or deletion."""
        self._git("push", "-u", remote, branch)

    def head_sha(self) -> str:
        """Return HEAD commit SHA."""
        return self._git("rev-parse", "HEAD").stdout.strip()

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            ["git", *args],
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise GitError(result.stderr.strip() or result.stdout.strip())
        return result


def parse_status_paths(lines: list[str]) -> set[Path]:
    """Parse paths from `git status --short` output."""
    paths: set[Path] = set()
    for line in lines:
        raw = line[3:] if len(line) > 3 else line
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1]
        if raw:
            paths.add(Path(_unquote_path(raw.strip())))
    return paths


def _unquote_path(raw: str) -> str:
    """Decode a C-quoted git path, leaving plain paths untouched."""
    if len(raw) < 2 or not (raw.startswith('"') and raw.endswith('"')):
        return raw
    try:
        data, _ = codecs.escape_decode(raw[1:-1].encode("utf-8"))
    except ValueError:
        return raw
    return data.decode("utf-8", "surrogateescape")


def select_task_paths(
    current_status: list[str],
    protected_paths: set[Path],
) -> set[Path]:
    """Select changed paths that are not protected or harness-local artifacts."""
    protected = {path.as_posix() for path in protected_paths}
    selected = set()
    for path in parse_status_paths(current_status):
        normalized = path.as_posix()
        if normalized in protected:
            continue
        if normalized == ".sake" or normalized.startswith(".sake/"):
            continue
        selected.add(path)
    return selected
