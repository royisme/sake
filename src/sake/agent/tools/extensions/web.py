"""Network-labeled URL reading extension."""

import asyncio
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field

from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)

_ALLOWED_SCHEMES = frozenset({"http", "https"})


def read_url_available() -> bool:
    """Return True — stdlib urllib is always present."""
    return True


class ReadUrlInput(BaseModel):
    """Input for the optional `read_url` extension."""

    url: str
    max_bytes: int = Field(default=20_000, gt=0)
    timeout_seconds: float = Field(default=10, gt=0)


async def read_url_tool(input_data: BaseModel) -> ToolOutput:
    """Fetch a URL and return bounded decoded text."""
    data = ReadUrlInput.model_validate(input_data.model_dump())
    _reject_unsupported_scheme(data.url)
    try:
        body, metadata = await asyncio.to_thread(_fetch_url, data)
    except OSError as exc:
        raise ToolExecutionError(str(exc), metadata={"url": data.url}) from exc
    content, truncated = _cap_text(body, data.max_bytes)
    metadata["truncated"] = truncated
    return ToolOutput(content=content, metadata=metadata)


def read_url_definition() -> ToolDefinition:
    """Return the optional read_url tool definition."""
    return ToolDefinition(
        name="read_url",
        description="Fetch a URL with network policy metadata and bounded output.",
        input_model=ReadUrlInput,
        handler=read_url_tool,
        side_effect=ToolSideEffect.NETWORK,
        permission=ToolPermission.NETWORK,
        timeout_seconds=10,
        max_output_bytes=20_000,
    )


def _reject_unsupported_scheme(url: str) -> None:
    scheme = urlparse(url).scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ToolExecutionError(
            f"unsupported URL scheme {scheme or '(none)'!r}: "
            "read_url only fetches http and https URLs",
            metadata={"url": url},
        )


def _fetch_url(data: ReadUrlInput) -> tuple[str, dict[str, object]]:
    request = Request(data.url, headers={"User-Agent": "sake-agent/0.1"})
    with urlopen(request, timeout=data.timeout_seconds) as response:
        raw = response.read(data.max_bytes + 1)
        charset = response.headers.get_content_charset() or "utf-8"
        return (
            raw.decode(charset, errors="replace"),
            {
                "url": data.url,
                "status": getattr(response, "status", None),
                "content_type": response.headers.get("content-type"),
            },
        )


def _cap_text(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    return encoded[:max_bytes].decode("utf-8", errors="ignore"), True
