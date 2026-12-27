"""Contracts and input models shared by the ``run_code`` runtime and its hosts."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field, field_validator

from sake.agent.tools.types import ToolResult

TOOL_NAME = "run_code"


class PtcToolDispatcher(Protocol):
    async def dispatch(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> ToolResult: ...


class PtcCatalogHandler(Protocol):
    def all_tools(self) -> list[dict[str, Any]]: ...
    def handle_rpc(self, method: str, params: dict[str, Any]) -> Any: ...


class PtcStoreBridge(Protocol):
    def snapshot(self) -> dict[str, Any]: ...
    def validate_updates(
        self, updates: dict[str, Any], current: dict[str, Any]
    ) -> dict[str, Any]: ...


class RunCodeInput(BaseModel):
    """Input for ``run_code``: Python executed inside the isolated worker."""

    code: str
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)


class PtcConfig(BaseModel):
    """Dispatch allowlist and context-injection budgets for ``run_code``."""

    allowed_tools: frozenset[str] = frozenset()
    max_dispatches: int = Field(default=50, ge=1)
    max_inspect_bytes: int = Field(default=16_384, ge=1)
    max_inspect_items: int = Field(default=200, ge=1)
    max_concurrent_reads: int = Field(default=8, ge=1, le=32)
    policy_fingerprint: str = "default"
    reuse_worker: bool = False

    @field_validator("allowed_tools")
    @classmethod
    def _reject_recursion(cls, value: frozenset[str]) -> frozenset[str]:
        if TOOL_NAME in value:
            raise ValueError("run_code must not dispatch itself")
        return value
