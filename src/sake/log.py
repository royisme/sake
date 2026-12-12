"""Centralized stdlib logging configuration for sake.

The codebase has a dozen ``logging.getLogger(__name__)`` call sites but no
:func:`logging.basicConfig` and no :class:`logging.config.dictConfig` anywhere
— so without this module, every log record is silently dropped to
``logging.lastResort`` (stderr at WARNING+). Calling :func:`configure` once at
process start (in ``cli.main``) makes those loggers actually work.

Configuration is driven by two env vars, both optional:

- ``SAKE_LOG`` — level name (``DEBUG``/``INFO``/``WARNING``/...; default
  ``WARNING``). Controls the **stderr** handler.
- ``SAKE_LOG_FILE`` — path to a file. When set, a second handler writes at
  ``DEBUG`` regardless of ``SAKE_LOG``, so the file always has the full
  traceback. The default is :func:`default_log_path` (under
  ``config_dir()``, i.e. ``~/.sake/sake.log``) — set in your shell
  profile to override.

The formatter redacts obvious secrets (``api_key=...``, ``Authorization:``,
``x-api-key:``) so accidentally-logged credentials don't land in the log file.
This is best-effort, not a guarantee — treat the log file as sensitive.

The function is idempotent: handlers added by a prior call are removed first,
so it's safe to call from tests or sub-commands.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from types import TracebackType

from rich.logging import RichHandler

from sake.redact import redact_text

__all__ = ["LOG_FORMAT", "configure"]

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(name)s: %(message)s"


class _RedactingFormatter(logging.Formatter):
    """Wrap any formatter and redact obvious secret tokens in the message."""

    def __init__(self, inner: logging.Formatter) -> None:
        super().__init__()
        self._inner = inner

    def format(self, record: logging.LogRecord) -> str:
        return redact_text(self._inner.format(record))


def _resolve_level(name: str | None) -> int:
    if not name:
        return logging.WARNING
    upper = name.strip().upper()
    if upper.isdigit():
        return int(upper)
    level = logging.getLevelName(upper)
    return level if isinstance(level, int) else logging.WARNING


def default_log_path() -> Path:
    """Default log file path — under :func:`sake.config.config_dir`.

    Lives next to ``auth.json`` / ``settings.json`` so the user has one
    place to look for all of sake's state (``~/.sake/sake.log`` by
    default; honors ``SAKE_HOME`` via :func:`sake.config.config_dir`).
    """
    from sake.config import config_dir

    return config_dir() / "sake.log"


def configure(
    *,
    level: str | int | None = None,
    file: str | os.PathLike[str] | None = None,
) -> logging.Logger:
    """Configure sake's logger tree. Returns the sake root logger.

    Args:
        level: stderr level (overrides ``SAKE_LOG`` env var).
        file: log file path (overrides ``SAKE_LOG_FILE`` env var).
            Pass an empty string to disable file logging even if the env var
            is set.
    """
    env_level = level if level is not None else os.environ.get("SAKE_LOG")
    env_file = file if file is not None else os.environ.get("SAKE_LOG_FILE")

    stderr_level = _resolve_level(env_level if isinstance(env_level, str) else None)
    file_path: Path | None = None
    if env_file:
        path = Path(env_file).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        file_path = path

    sake_logger = logging.getLogger("sake")
    sake_logger.setLevel(logging.DEBUG)  # accept everything; handlers filter
    # ponytail: idempotent — wipe any handlers a previous configure() left
    # behind so test runs and sub-commands don't double-log.
    for handler in list(sake_logger.handlers):
        sake_logger.removeHandler(handler)

    # ponytail: RichHandler gives colored, syntax-highlighted tracebacks in
    # the terminal — easier to read at a glance than the default plain
    # formatter. ``rich_tracebacks=True`` activates rich's TracebackFormatter
    # for exception logging via ``log.exception(...)``.
    stderr_handler = RichHandler(
        rich_tracebacks=True,
        show_path=False,
        show_time=True,
    )
    stderr_handler.setLevel(stderr_level)
    sake_logger.addHandler(stderr_handler)

    if file_path is not None:
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            _RedactingFormatter(logging.Formatter(LOG_FORMAT)),
        )
        sake_logger.addHandler(file_handler)

    sake_logger.propagate = False

    # ponytail: unhandled exceptions (the path that previously killed the
    # TUI when a slash command raised) used to dump a plain traceback to
    # stderr — often truncated by the terminal. Install rich's excepthook
    # so the same full traceback, syntax-highlighted, also lands in the
    # log file via the file handler.
    if file_path is not None:
        from rich.traceback import Traceback

        def _log_unhandled(
            exc_type: type[BaseException],
            exc_value: BaseException,
            exc_tb: TracebackType | None,
        ) -> None:
            tb = Traceback.from_exception(exc_type, exc_value, exc_tb)
            sake_logger.error("Unhandled exception", extra={"highlighter": None})
            # Render the rich traceback through the file handler's chain.
            for handler in sake_logger.handlers:
                if isinstance(handler, logging.FileHandler) and handler.stream:
                    handler.stream.write(str(tb))
                    handler.stream.write("\n")
                    handler.stream.flush()
            # Then let rich's default hook still print to stderr for the
            # in-the-moment notice.
            sys.__excepthook__(exc_type, exc_value, exc_tb)

        sys.excepthook = _log_unhandled

    return sake_logger
