"""Tool registry and model-visible schema generation."""

from collections.abc import Callable, Collection, Iterable

from sake.agent.tools.types import ToolDefinition


class ToolRegistry:
    """Registry for core and extension tools."""

    def __init__(self, tools: Iterable[ToolDefinition] | None = None) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._model_filter: Callable[[ToolDefinition], bool] | None = None
        for tool in tools or ():
            self.register(tool)

    def set_model_filter(
        self, predicate: Callable[[ToolDefinition], bool] | None
    ) -> None:
        """Set a filter restricting which tools appear in ``model_specs()``."""
        self._model_filter = predicate

    def is_model_visible(self, tool: ToolDefinition) -> bool:
        """Return True when ``tool`` is exposed in ``model_specs()``."""
        return self._model_filter is None or bool(self._model_filter(tool))

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool definition, rejecting duplicate names."""
        if tool.name in self._tools:
            msg = f"tool already registered: {tool.name}"
            raise ValueError(msg)
        self._tools[tool.name] = tool

    def remove(self, name: str) -> bool:
        """Unregister a tool by name; False when it was not registered."""
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> ToolDefinition:
        """Return a registered tool definition by name."""
        try:
            return self._tools[name]
        except KeyError as exc:
            msg = f"unknown tool: {name}"
            raise KeyError(msg) from exc

    def names(self) -> list[str]:
        """Return registered tool names in registration order."""
        return list(self._tools)

    def definitions(self) -> list[ToolDefinition]:
        """Return registered tool definitions in registration order."""
        return list(self._tools.values())

    def allowed(
        self,
        allowed: Collection[str] | Callable[[ToolDefinition], bool],
    ) -> "ToolRegistry":
        """Return a registry view filtered by names or a predicate."""
        if callable(allowed):
            tools = [tool for tool in self._tools.values() if allowed(tool)]
        else:
            tools = [tool for name, tool in self._tools.items() if name in allowed]
        return ToolRegistry(tools)

    def model_specs(self) -> list[dict[str, object]]:
        """Return OpenAI-shaped model-visible tool schemas."""
        return [
            model_spec(tool)
            for tool in self._tools.values()
            if self.is_model_visible(tool)
        ]


def model_spec(tool: ToolDefinition) -> dict[str, object]:
    """Render one tool definition as an OpenAI function tool spec."""
    parameters = tool.input_schema
    if parameters is None:
        parameters = tool.input_model.model_json_schema()
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": parameters,
        },
    }
