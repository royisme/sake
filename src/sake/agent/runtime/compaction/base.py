"""The ``Compactor`` strategy seam.

The harness owns no summary logic: it holds a :class:`Compactor` and calls
:meth:`Compactor.summarize`. Implementations decide *how* a summary is produced
(an LLM call, pure extraction, …). See ``docs/design/compaction-strategies.md``.
"""

from __future__ import annotations

from typing import Protocol

from sake.agent.runtime.tape import TapeEntry


class Compactor(Protocol):
    """Produce a summary string for a slice of tape entries."""

    async def summarize(
        self,
        entries: list[TapeEntry],
        *,
        previous_summary: str | None,
    ) -> str:
        """Summarize ``entries``, optionally extending ``previous_summary``.

        ``previous_summary`` is the body of the most recent ``COMPACTION`` entry,
        passed so an implementation can *preserve-and-extend* rather than
        re-derive from scratch. Implementations should not assume it is set.
        """
        ...


__all__ = ["Compactor"]
