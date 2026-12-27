"""Runtime ``${credential:<name>}`` resolution and secret scrubbing."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Protocol

CREDENTIAL_REFERENCE = re.compile(r"\$\{credential:([^}]+)\}")
ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
REDACTED = "[REDACTED]"


class CredentialResolutionError(RuntimeError):
    """Raised when a ``${credential:...}`` reference has no configured value."""


class CredentialResolver(Protocol):
    """Resolves a credential by name; values never appear in error messages."""

    def resolve(self, name: str) -> str: ...


class EnvAndMappingCredentialResolver:
    """Resolve from an explicit mapping first, then from environment variables."""

    def __init__(
        self,
        mapping: Mapping[str, str] | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._mapping = dict(mapping or {})
        self._env = os.environ if env is None else env

    def resolve(self, name: str) -> str:
        if name in self._mapping:
            value = self._mapping[name]
        else:
            value = self._env.get(name, "")
        if not value:
            raise CredentialResolutionError(
                f"credential '{name}' is not configured (mapping or env variable)"
            )
        return value


def expand_credentials(
    template: str,
    resolver: CredentialResolver,
) -> tuple[str, list[str]]:
    """Replace every ``${credential:<name>}`` in ``template``.

    Returns the expanded text plus the substituted secret values so callers
    can scrub them from everything the subprocess emits.
    """
    secrets: list[str] = []

    def substitute(match: re.Match[str]) -> str:
        value = resolver.resolve(match.group(1).strip())
        secrets.append(value)
        return value

    return CREDENTIAL_REFERENCE.sub(substitute, template), secrets


def expand_env_vars(
    template: str,
    env: Mapping[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Replace every ``${VAR}`` in ``template`` from ``env`` (default ``os.environ``).

    ``${credential:<name>}`` references never match ``ENV_REFERENCE`` (the
    ``:`` ends the name), so they are left for :func:`expand_credentials`.
    Returns the expanded text plus the substituted values so callers can
    scrub them like other resolved values.
    """
    source = os.environ if env is None else env
    values: list[str] = []

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in source:
            raise CredentialResolutionError(f"environment variable '{name}' is not set")
        value = source[name]
        values.append(value)
        return value

    return ENV_REFERENCE.sub(substitute, template), values


def scrub_resolved_secrets(text: str, resolved_values: Sequence[str]) -> str:
    """Replace every resolved secret value in ``text`` with ``[REDACTED]``."""
    for value in sorted({v for v in resolved_values if v}, key=len, reverse=True):
        text = text.replace(value, REDACTED)
    return text
