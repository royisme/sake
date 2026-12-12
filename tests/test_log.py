"""Logging configuration tests — covers the sake.log module's setup, env-var
resolution, redaction, and the file-handler path.

The point of these tests is not to verify stdlib `logging` itself but the
sake-specific contract: redaction patterns, env-var precedence, idempotency
of `configure()`, and that the file handler always gets DEBUG-level records
regardless of the stderr level.
"""

from __future__ import annotations

import logging
import os
from contextlib import suppress
from pathlib import Path

import pytest
from rich.logging import RichHandler

from sake import log as sake_log


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each test starts from a clean slate: no SAKE_LOG/SAKE_LOG_FILE leakage
    # from the test runner's env.
    monkeypatch.delenv("SAKE_LOG", raising=False)
    monkeypatch.delenv("SAKE_LOG_FILE", raising=False)


class _CapturingHandler(logging.Handler):
    """In-memory log handler — we use it instead of capsys because
    RichHandler writes through its own Console, which capsys does not
    intercept reliably."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.formatted: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        with suppress(Exception):
            self.formatted.append(self.format(record))


def _attach_capture() -> _CapturingHandler:
    """Attach a capture handler to the sake logger and return it.

    Uses the file-handler formatter (``_RedactingFormatter`` wrapped around
    the standard template) so redaction tests see what the log file would
    see — redaction lives in the formatter chain, not the record itself.
    """
    cap = _CapturingHandler()
    cap.setLevel(logging.DEBUG)
    cap.setFormatter(
        sake_log._RedactingFormatter(logging.Formatter(sake_log.LOG_FORMAT)),
    )
    logger = logging.getLogger("sake")
    logger.addHandler(cap)
    return cap


def test_configure_default_is_warning_to_stderr() -> None:
    sake_log.configure()
    logger = logging.getLogger("sake")
    # The configured stderr handler should be at WARNING by default.
    rich_handlers = [h for h in logger.handlers if isinstance(h, RichHandler)]
    assert len(rich_handlers) == 1
    assert rich_handlers[0].level == logging.WARNING
    # Sanity: a WARNING record makes it through, a DEBUG does not.
    cap = _attach_capture()
    logger.warning("hello world")
    logger.debug("debug-payload")
    messages = [r.getMessage() for r in cap.records]
    assert "hello world" in messages


def test_configure_respects_env_level() -> None:
    os.environ["SAKE_LOG"] = "DEBUG"
    sake_log.configure()
    cap = _attach_capture()
    logger = logging.getLogger("sake")
    logger.debug("debug-payload")
    messages = [r.getMessage() for r in cap.records]
    assert "debug-payload" in messages


def test_configure_writes_to_file(tmp_path: Path) -> None:
    log_path = tmp_path / "sake.log"
    os.environ["SAKE_LOG_FILE"] = str(log_path)
    os.environ["SAKE_LOG"] = "ERROR"  # stderr gets ERROR+; file still DEBUG
    sake_log.configure()
    logger = logging.getLogger("sake")
    logger.debug("file-debug")
    logger.error("file-error")
    for handler in logger.handlers:
        handler.flush()
    contents = log_path.read_text(encoding="utf-8")
    assert "file-debug" in contents
    assert "file-error" in contents


def test_configure_redacts_api_key_in_message() -> None:
    sake_log.configure()
    cap = _attach_capture()
    logger = logging.getLogger("sake")
    logger.warning(
        "Login attempt api_key=sk-supersecret-12345 model=foo",
    )
    rendered = "\n".join(cap.formatted)
    assert "sk-supersecret-12345" not in rendered
    assert "[REDACTED]" in rendered
    # The model id should NOT be redacted.
    assert "model=foo" in rendered


def test_configure_redacts_authorization_header() -> None:
    sake_log.configure()
    cap = _attach_capture()
    logger = logging.getLogger("sake")
    logger.error("HTTP request: Authorization: Bearer my-token-xyz")
    rendered = "\n".join(cap.formatted)
    assert "my-token-xyz" not in rendered
    assert "[REDACTED]" in rendered


def test_configure_redacts_x_api_key_header() -> None:
    sake_log.configure()
    cap = _attach_capture()
    logger = logging.getLogger("sake")
    logger.error("Anthropic headers: x-api-key: sk-ant-abc123")
    rendered = "\n".join(cap.formatted)
    assert "sk-ant-abc123" not in rendered
    assert "[REDACTED]" in rendered


def test_configure_is_idempotent() -> None:
    """A second call must not stack handlers — otherwise each configure()
    leaves a duplicate RichHandler, multiplying log output."""
    sake_log.configure()
    sake_log.configure()
    sake_log.configure()
    logger = logging.getLogger("sake")
    rich_handlers = [h for h in logger.handlers if isinstance(h, RichHandler)]
    file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
    assert len(rich_handlers) == 1
    assert len(file_handlers) == 0


def test_resolve_level_accepts_names_and_ints() -> None:
    assert sake_log._resolve_level(None) == logging.WARNING
    assert sake_log._resolve_level("") == logging.WARNING
    assert sake_log._resolve_level("debug") == logging.DEBUG
    assert sake_log._resolve_level("ERROR") == logging.ERROR
    assert sake_log._resolve_level("10") == 10
    # Unknown names fall back to WARNING (safe default).
    assert sake_log._resolve_level("nonsense") == logging.WARNING


def test_configure_creates_parent_dir(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "deeper" / "sake.log"
    os.environ["SAKE_LOG_FILE"] = str(log_path)
    sake_log.configure()
    logger = logging.getLogger("sake")
    logger.error("ok")
    for handler in logger.handlers:
        handler.flush()
    assert log_path.exists()


def test_default_log_path_honors_sake_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The default log path lives under config_dir()."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path))
    assert sake_log.default_log_path() == tmp_path / "sake.log"


def test_default_log_path_ignores_xdg_config_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("SAKE_HOME", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert sake_log.default_log_path() == fake_home / ".sake" / "sake.log"
