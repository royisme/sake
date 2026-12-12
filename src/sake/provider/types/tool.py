"""Provider-visible tool specification models.

These describe the JSON schema a provider sees. They intentionally do not carry
an execute callback; execution remains owned by ``agent.tools`` and runtime.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolFunction(BaseModel):
    """OpenAI-shaped function tool metadata."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    """Provider-visible function tool specification."""

    type: Literal["function"] = "function"
    function: ToolFunction

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize to the current OpenAI-compatible provider dict shape."""
        return self.model_dump(mode="json", exclude_none=True)


ToolInput = ToolSpec | dict[str, Any]


def normalize_tool_spec(tool: ToolInput) -> dict[str, Any]:
    """Return an OpenAI-shaped dict for a typed or raw provider tool spec."""
    if isinstance(tool, ToolSpec):
        return tool.to_openai_dict()
    return tool


def normalize_tool_specs(tools: list[ToolInput]) -> list[dict[str, Any]]:
    """Normalize a list of provider-visible tool specs."""
    return [normalize_tool_spec(tool) for tool in tools]
