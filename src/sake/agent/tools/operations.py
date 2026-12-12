"""Backend operations consumed by core tool factories."""

from typing import Protocol

from pydantic import BaseModel

from sake.agent.tools.types import ToolContext, ToolOutput


class Operations(Protocol):
    """Capability backend behind the core read/write/edit/bash tools."""

    async def read(self, input_data: BaseModel) -> ToolOutput:
        """Read file, directory, or image data."""
        ...

    async def write(self, input_data: BaseModel) -> ToolOutput:
        """Create a file."""
        ...

    async def edit(self, input_data: BaseModel) -> ToolOutput:
        """Edit an existing file."""
        ...

    async def bash(
        self,
        input_data: BaseModel,
        context: ToolContext | None = None,
    ) -> ToolOutput:
        """Run a command."""
        ...
