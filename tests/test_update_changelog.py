"""update-changelog retry and pending-file behavior with a fake ``agy``."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "update-changelog"
BULLET = "- Add fake feature"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "feature.txt").write_text("base\n", encoding="utf-8")
    header = "# Changelog\n\n## [Unreleased]\n"
    (repo / "changelog.md").write_text(header, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "feature.txt").write_text("base\nchanged\n", encoding="utf-8")
    _git(repo, "add", "feature.txt")
    return repo


def _write_fake_agy(
    bin_dir: Path,
    *,
    fail_times: int,
    output: str = BULLET,
    sleep: float = 0.0,
    record: Path | None = None,
) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    count_file = bin_dir / "count"
    count_file.unlink(missing_ok=True)
    script = bin_dir / "agy"
    body = (
        "#!/bin/sh\n"
        f"count_file={count_file}\n"
        "count=0\n"
        '[ -f "$count_file" ] && count=$(cat "$count_file")\n'
        "count=$((count + 1))\n"
        'echo "$count" > "$count_file"\n'
        f'if [ "$count" -le {fail_times} ]; then\n'
        '  echo "429 Too Many Requests: rate limit exceeded" >&2\n'
        "  exit 1\n"
        "fi\n"
    )
    if record is not None:
        body += f"printf '%s' \"$2\" > {record}.model\n"
        body += f"printf '%s' \"$6\" > {record}.prompt\n"
    if sleep:
        body += f"exec sleep {sleep}\n"
    else:
        body += f"printf '%s\\n' '{output}'\n"
    script.write_text(body, encoding="utf-8")
    script.chmod(0o755)
    return bin_dir


def _run_script(
    repo: Path,
    bin_dir: Path,
    *,
    retries: str = "2",
    timeout: str | None = None,
    source: str = "staged",
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    args = [
        sys.executable,
        str(SCRIPT),
        "--source",
        source,
        "--retries",
        retries,
        "--retry-delay",
        "0",
    ]
    if timeout is not None:
        args.extend(["--timeout", timeout])
    return subprocess.run(
        args,
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _pending_path(repo: Path) -> Path:
    return repo / ".git" / "sake-pending-changelog.json"


def _attempts(bin_dir: Path) -> int:
    return int((bin_dir / "count").read_text(encoding="utf-8").strip())


def test_update_changelog_retries_rate_limit_then_succeeds(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    bin_dir = _write_fake_agy(tmp_path / "bin", fail_times=1)

    result = _run_script(repo, bin_dir)

    assert result.returncode == 0, result.stderr
    assert _attempts(bin_dir) == 2
    assert BULLET in (repo / "changelog.md").read_text(encoding="utf-8")
    assert not _pending_path(repo).exists()


def test_update_changelog_exhausted_retries_write_pending_and_fail(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    bin_dir = _write_fake_agy(tmp_path / "bin", fail_times=99)
    staged_diff = subprocess.run(
        ["git", "diff", "--cached"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    result = _run_script(repo, bin_dir)

    assert result.returncode != 0
    assert _attempts(bin_dir) == 3
    pending = json.loads(_pending_path(repo).read_text(encoding="utf-8"))
    assert pending["branch"] == "main"
    assert pending["diff_hash"] == hashlib.sha256(staged_diff.encode()).hexdigest()
    assert pending["timestamp"]
    assert "429" in pending["reason"]
    assert BULLET not in (repo / "changelog.md").read_text(encoding="utf-8")


def test_update_changelog_success_clears_pending_file(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    bin_dir = _write_fake_agy(tmp_path / "bin", fail_times=99)
    assert _run_script(repo, bin_dir).returncode != 0
    assert _pending_path(repo).exists()

    _write_fake_agy(bin_dir, fail_times=0)
    result = _run_script(repo, bin_dir)

    assert result.returncode == 0, result.stderr
    assert not _pending_path(repo).exists()
    assert BULLET in (repo / "changelog.md").read_text(encoding="utf-8")


def test_update_changelog_stdout_429_bullet_with_exit_zero_succeeds(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    bullet = "- Fix HTTP 429 rate limit retries"
    bin_dir = _write_fake_agy(tmp_path / "bin", fail_times=0, output=bullet)

    result = _run_script(repo, bin_dir)

    assert result.returncode == 0, result.stderr
    assert _attempts(bin_dir) == 1
    assert bullet in (repo / "changelog.md").read_text(encoding="utf-8")
    assert not _pending_path(repo).exists()


def test_update_changelog_timeout_does_not_leak_diff_into_logs_or_pending(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    marker = "DIFF_SECRET_TOKEN_42"
    (repo / "feature.txt").write_text(f"base\nchanged {marker}\n", encoding="utf-8")
    _git(repo, "add", "feature.txt")
    bin_dir = _write_fake_agy(tmp_path / "bin", fail_times=0, sleep=5)

    result = _run_script(repo, bin_dir, retries="0", timeout="0.05s")

    assert result.returncode != 0
    pending_text = _pending_path(repo).read_text(encoding="utf-8")
    pending = json.loads(pending_text)
    assert pending["reason"] == "agy timed out after 0.05s"
    assert marker not in result.stderr
    assert marker not in pending_text


def test_update_changelog_invalid_output_exhausts_retries_writes_pending(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    bin_dir = _write_fake_agy(
        tmp_path / "bin", fail_times=0, output="not a markdown bullet"
    )

    result = _run_script(repo, bin_dir)

    assert result.returncode != 0
    assert _attempts(bin_dir) == 3
    pending = json.loads(_pending_path(repo).read_text(encoding="utf-8"))
    assert "no markdown bullets" in pending["reason"]
    assert BULLET not in (repo / "changelog.md").read_text(encoding="utf-8")


def _make_large_branch(tmp_path: Path) -> Path:
    repo = _make_repo(tmp_path)
    _git(repo, "commit", "-qm", "feat: change feature")
    _git(repo, "checkout", "-q", "-b", "feat/big")
    for index in range(40):
        path = repo / f"module_{index:02d}.py"
        body = "\n".join(f"value_{index}_{line} = {line}" for line in range(120))
        path.write_text(body + "\n", encoding="utf-8")
    (repo / "zz_last_module.py").write_text("LAST_FILE_MARKER = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "feat: add forty modules")
    (repo / "late.txt").write_text("late\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix: late follow-up commit")
    return repo


def test_update_changelog_branch_prompt_covers_late_files_and_commits(
    tmp_path: Path,
) -> None:
    repo = _make_large_branch(tmp_path)
    record = tmp_path / "rec"
    bin_dir = _write_fake_agy(tmp_path / "bin", fail_times=0, record=record)

    result = _run_script(repo, bin_dir, source="branch")

    assert result.returncode == 0, result.stderr
    prompt = record.with_suffix(".prompt").read_text(encoding="utf-8")
    assert len(prompt) < 26_000
    assert "LAST_FILE_MARKER" in prompt
    assert "- feat: add forty modules" in prompt
    assert "- fix: late follow-up commit" in prompt
    assert "zz_last_module.py" in prompt
    assert "Return only 1-8 markdown bullet lines." in prompt


def test_update_changelog_default_model_is_current_agy_name(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    record = tmp_path / "rec"
    bin_dir = _write_fake_agy(tmp_path / "bin", fail_times=0, record=record)

    result = _run_script(repo, bin_dir)

    assert result.returncode == 0, result.stderr
    model = record.with_suffix(".model").read_text(encoding="utf-8")
    assert model == "Gemini Hydrogen (Low)"


def test_update_changelog_bullet_limit_depends_on_source(tmp_path: Path) -> None:
    lines = [f"- Add change number {index}" for index in range(10)]
    output = "\n".join(lines)
    staged_repo = _make_repo(tmp_path / "staged")
    staged_bin = _write_fake_agy(tmp_path / "bin_staged", fail_times=0, output=output)
    assert _run_script(staged_repo, staged_bin).returncode == 0
    staged_text = (staged_repo / "changelog.md").read_text(encoding="utf-8")
    assert sum(line in staged_text for line in lines) == 3

    branch_repo = _make_large_branch(tmp_path / "branch")
    branch_bin = _write_fake_agy(tmp_path / "bin_branch", fail_times=0, output=output)
    assert _run_script(branch_repo, branch_bin, source="branch").returncode == 0
    branch_text = (branch_repo / "changelog.md").read_text(encoding="utf-8")
    assert sum(line in branch_text for line in lines) == 8
