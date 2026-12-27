"""Shell binary resolution shared by local command execution paths."""

from __future__ import annotations

import os

_PREFERRED_BASH = "/bin/bash"
_FALLBACK_SHELL = "/bin/sh"


def resolve_shell() -> str:
    """Resolve the preferred POSIX shell executable."""
    if os.path.isfile(_PREFERRED_BASH) and os.access(_PREFERRED_BASH, os.X_OK):
        return _PREFERRED_BASH
    return _FALLBACK_SHELL
