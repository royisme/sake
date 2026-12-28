import asyncio
import os
import shutil
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

_REAL_PROJECTS_DIR: Path | None = None
_BASELINE_PROJECTS_COUNT: int = 0
_SESSION_TMP_DIR: Path | None = None


def _count_dir_entries(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for _ in path.iterdir())


def _check_no_real_home_leak(
    real_projects_dir: Path, baseline_count: int
) -> str | None:
    current_count = _count_dir_entries(real_projects_dir)
    if current_count > baseline_count:
        return (
            f"pytest session leaked entries into {real_projects_dir}: "
            f"{baseline_count} -> {current_count}"
        )
    return None


def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    """Run in-process when only single tests are named; else one worker per CPU.

    Starting workers takes longer than running a few tests.
    """
    if config.args and all("::" in arg for arg in config.args):
        return 0
    return None


def pytest_configure(config: pytest.Config) -> None:
    """Isolate the entire pytest process from the developer's real ~/.sake."""
    global _REAL_PROJECTS_DIR, _BASELINE_PROJECTS_COUNT, _SESSION_TMP_DIR
    del config
    if _SESSION_TMP_DIR is not None:
        return

    real_home = Path.home()
    _REAL_PROJECTS_DIR = real_home / ".sake" / "projects"
    _BASELINE_PROJECTS_COUNT = _count_dir_entries(_REAL_PROJECTS_DIR)

    session_tmp = Path(tempfile.mkdtemp(prefix="sake-pytest-session-"))
    _SESSION_TMP_DIR = session_tmp
    session_home = session_tmp / "home"
    session_sake = session_tmp / "sake-home"
    session_home.mkdir(parents=True, exist_ok=True)
    session_sake.mkdir(parents=True, exist_ok=True)

    os.environ["HOME"] = str(session_home)
    os.environ["SAKE_HOME"] = str(session_sake)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the session if any test leaked entries into the real ~/.sake/projects."""
    global _SESSION_TMP_DIR
    del exitstatus
    try:
        if _REAL_PROJECTS_DIR is not None:
            message = _check_no_real_home_leak(
                _REAL_PROJECTS_DIR, _BASELINE_PROJECTS_COUNT
            )
            if message is not None:
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
                reporter = session.config.pluginmanager.get_plugin("terminalreporter")
                if reporter is not None:
                    reporter.ensure_newline()
                    reporter.write_line(f"ERROR: {message}", red=True, bold=True)
                else:
                    print(f"ERROR: {message}", file=sys.stderr)
    finally:
        if _SESSION_TMP_DIR is not None:
            shutil.rmtree(_SESSION_TMP_DIR, ignore_errors=True)
            _SESSION_TMP_DIR = None


@pytest.fixture(autouse=True)
def _isolate_sake_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep every test isolated from the developer's real ~/.sake."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake-home"))
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)


@pytest.fixture(autouse=True)
def _isolate_global_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep the suite independent of a real ~/.agent/skills on the dev machine.
    # Tests that exercise global skills set this env to a populated dir instead.
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(tmp_path / "agent-skills"))


@pytest.fixture(autouse=True)
def _wait_for_tui_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``SakeApp.run_test()`` hand over only once startup has finished.

    ``SakeApp.on_mount`` is a background worker, so a single ``pilot.pause()``
    can return before it is done when the machine is busy. An app waiting for the
    trust prompt is handed over as is, because the test has to answer it.
    """
    module = sys.modules.get("sake.app.tui.app")
    if module is None:
        return
    run_test = module.SakeApp.run_test

    def starting(app: Any) -> bool:
        if app.trusted is None and app.runtime is None:
            return False
        return any(
            worker.name == "on_mount" and not worker.is_finished
            for worker in app.workers
        )

    @asynccontextmanager
    async def run_started_test(self: Any, *args: Any, **kwargs: Any) -> Any:
        async with run_test(self, *args, **kwargs) as pilot:
            deadline = time.monotonic() + 10
            while starting(self) and time.monotonic() < deadline:
                await asyncio.sleep(0.005)
            yield pilot

    monkeypatch.setattr(module.SakeApp, "run_test", run_started_test)
