"""Optional memory context provider boundary."""


class StaticMemoryContextProvider:
    """Simple read-only memory context provider for tests and harness wiring."""

    def __init__(self, snippets: list[str]) -> None:
        self.snippets = snippets

    async def for_run(self, run_id: str, objective: str) -> list[str]:
        """Return configured memory snippets."""
        del run_id, objective
        return list(self.snippets)
