"""Web tools: search the web, and read one page as text."""

import asyncio
import codecs
import json
import os
import re
import zlib
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from sake import __version__
from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
    ToolTimeoutError,
)
from sake.agent.tools.extensions.html_text import html_to_text

SEARCH_URL = "https://api.tavily.com/search"
SEARCH_KEY_ENV = "TAVILY_API_KEY"

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_USER_AGENT = f"sake-agent/{__version__}"
_ACCEPT = "text/markdown, text/html;q=0.9, text/plain;q=0.8, */*;q=0.5"
_SEARCH_TIMEOUT_SECONDS = 30.0
_MAX_DOWNLOAD_BYTES = 5_000_000
_MAX_PAGE_BYTES = 50_000
_MAX_SNIPPET_CHARS = 1_500
_MAX_HEADER_URL_CHARS = 2_000
_MAX_TITLE_CHARS = 300
_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_TEXT_TYPES = frozenset(
    {
        "application/json",
        "application/xml",
        "application/javascript",
        "application/yaml",
        "application/x-yaml",
        "application/toml",
    }
)
_META_CHARSET = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?\s*([\w-]+)", re.IGNORECASE)


class WebSearchInput(BaseModel):
    """Input for the `web_search` tool."""

    query: str = Field(min_length=1, max_length=400)
    max_results: int = Field(default=5, ge=1, le=10)
    time_range: Literal["day", "week", "month", "year"] | None = Field(
        default=None, description="Only results published this recently."
    )
    include_domains: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Only results from these domains, e.g. ['docs.python.org'].",
    )


class ReadUrlInput(BaseModel):
    """Input for the `read_url` tool."""

    url: str
    offset: int = Field(
        default=0, ge=0, description="Character to start at, to continue a long page."
    )
    # At least one UTF-8 character must fit, or continuing would never advance.
    max_bytes: int = Field(default=20_000, ge=4, le=_MAX_PAGE_BYTES)
    timeout_seconds: float = Field(default=20, gt=0, le=120)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": _USER_AGENT}, follow_redirects=True, timeout=None
    )


async def web_search_tool(input_data: BaseModel) -> ToolOutput:
    """Search the web through Tavily, with or without an API key."""
    data = WebSearchInput.model_validate(input_data.model_dump())
    key = os.environ.get(SEARCH_KEY_ENV, "").strip()
    if not (key.isascii() and key.isprintable()):
        # The HTTP layer would quote such a key in its error message.
        raise ToolExecutionError(f"${SEARCH_KEY_ENV} contains invalid characters")
    headers = (
        {"Authorization": f"Bearer {key}"}
        if key
        else {"X-Tavily-Access-Mode": "keyless"}
    )
    payload: dict[str, Any] = {
        "query": data.query,
        "max_results": data.max_results,
        "include_published_date": True,
    }
    if data.time_range is not None:
        payload["time_range"] = data.time_range
    if data.include_domains:
        payload["include_domains"] = data.include_domains
    try:
        async with asyncio.timeout(_SEARCH_TIMEOUT_SECONDS), _client() as client:
            response = await client.post(SEARCH_URL, headers=headers, json=payload)
    except TimeoutError as exc:
        raise ToolTimeoutError("web_search timed out") from exc
    except httpx.HTTPError as exc:
        raise ToolExecutionError(
            f"could not reach the search service: {_describe(exc)}"
        ) from exc
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    results = body.get("results") if isinstance(body, dict) else None
    if response.is_error or not isinstance(results, list):
        raise _search_error(response, body, has_key=bool(key))
    if not results:
        # The keyless service explains a reached limit in words, not in a status.
        notes = [
            value.strip()
            for name, value in body.items()
            if name not in {"query", "request_id"}
            and isinstance(value, str)
            and value.strip()
        ]
        return ToolOutput(
            content="\n".join(["No results.", *notes]), metadata={"results": 0}
        )
    return ToolOutput(
        content="\n\n".join(
            _format_result(index, item)
            for index, item in enumerate(results, start=1)
            if isinstance(item, dict)
        ),
        metadata={"results": len(results)},
    )


async def read_url_tool(input_data: BaseModel) -> ToolOutput:
    """Fetch a URL and return one bounded slice of its text."""
    data = ReadUrlInput.model_validate(input_data.model_dump())
    _reject_unsupported_scheme(data.url)
    try:
        async with asyncio.timeout(data.timeout_seconds):
            response, raw, cut = await _download(data.url)
            final_url = str(response.url)
            content_type = response.headers.get("content-type", "")
            metadata: dict[str, Any] = {
                "url": final_url,
                "status": response.status_code,
                "content_type": content_type or None,
            }
            # Parsing a large page takes seconds; keep the UI responsive.
            title, text = await asyncio.to_thread(
                _page_text, response, raw, final_url, metadata
            )
    except TimeoutError as exc:
        raise ToolTimeoutError(
            "read_url timed out", metadata={"url": data.url}
        ) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise ToolExecutionError(_describe(exc), metadata={"url": data.url}) from exc

    if response.is_error:
        excerpt = " ".join(text.split())[:300]
        message = f"HTTP {response.status_code} from {final_url}"
        raise ToolExecutionError(
            f"{message}: {excerpt}" if excerpt else message, metadata=metadata
        )
    if data.offset and data.offset >= len(text):
        raise ToolExecutionError(
            f"offset {data.offset} is past the end of the page ({len(text)} chars)",
            metadata=metadata,
        )
    chunk, truncated = _cap_text(text[data.offset :], data.max_bytes)
    metadata["truncated"] = truncated or cut
    header = f"URL: {final_url[:_MAX_HEADER_URL_CHARS]}\n"
    if title:
        header += f"Title: {title[:_MAX_TITLE_CHARS]}\n"
    notes = []
    if not text:
        notes.append("[No readable text; the page may need JavaScript.]")
    if truncated:
        notes.append(
            f"[{len(text)} chars in total; call again with "
            f"offset={data.offset + len(chunk)} to continue.]"
        )
    elif cut:
        notes.append(f"[Page cut off after {_MAX_DOWNLOAD_BYTES} bytes.]")
    return ToolOutput(
        content="\n\n".join(part for part in (header.rstrip(), chunk, *notes) if part),
        metadata=metadata,
    )


def web_search_definition() -> ToolDefinition:
    """Return the web_search tool definition."""
    return ToolDefinition(
        name="web_search",
        description=(
            "Search the web and return titles, URLs and excerpts. Use it when asked "
            "to look something up, and for anything that may have changed since "
            "your training (versions, APIs, prices, news) instead of answering from "
            "memory. Then open the best hits with read_url, and cite the URLs you "
            "used. The query goes to an outside service: keep secrets and private "
            "code out of it."
        ),
        input_model=WebSearchInput,
        handler=web_search_tool,
        side_effect=ToolSideEffect.NETWORK,
        permission=ToolPermission.NETWORK,
        timeout_seconds=_SEARCH_TIMEOUT_SECONDS + 5,
        max_output_bytes=_MAX_PAGE_BYTES,
    )


def read_url_definition() -> ToolDefinition:
    """Return the read_url tool definition."""
    return ToolDefinition(
        name="read_url",
        description=(
            "Fetch an http(s) URL and return its readable text, with links. Long "
            "pages come in parts: continue with the offset given at the end. Does "
            "not run JavaScript or read PDFs."
        ),
        input_model=ReadUrlInput,
        handler=read_url_tool,
        side_effect=ToolSideEffect.NETWORK,
        permission=ToolPermission.NETWORK,
        timeout_seconds=20,
        # Room for the URL, title and continuation note around a full page.
        max_output_bytes=_MAX_PAGE_BYTES + 5_000,
    )


def read_url_available() -> bool:
    """Return True: reading a URL needs no optional dependency."""
    return True


def _format_result(index: int, item: dict[str, Any]) -> str:
    title = " ".join(str(item.get("title") or "Untitled").split())
    lines = [f"{index}. {title}", f"   {item.get('url') or ''}"]
    if published := item.get("published_date"):
        lines.append(f"   Published: {published}")
    snippet = " ".join(str(item.get("content") or "").split())
    if len(snippet) > _MAX_SNIPPET_CHARS:
        snippet = snippet[:_MAX_SNIPPET_CHARS] + "…"
    if snippet:
        lines.append(f"   {snippet}")
    return "\n".join(lines)


def _search_error(
    response: httpx.Response, body: Any, *, has_key: bool
) -> ToolExecutionError:
    detail = body.get("detail", body) if isinstance(body, dict) else response.text
    # Seen as {"detail": {"error": "…"}} and {"error": {"message": "…"}}.
    for name in ("error", "message"):
        if isinstance(detail, dict):
            detail = detail.get(name) or detail
    if not isinstance(detail, str):
        detail = json.dumps(detail, ensure_ascii=False)
    message = f"web search failed (HTTP {response.status_code})"
    if detail := " ".join(detail.split())[:500]:
        message += f": {detail}"
    if wait := response.headers.get("retry-after"):
        message += f" Retry after {wait} s."
    if response.status_code in {401, 403} and has_key:
        message += f" Check ${SEARCH_KEY_ENV}."
    elif response.status_code in {401, 403, 429, 432} and not has_key:
        message += (
            f" Search is running without a key, which is rate limited; a free "
            f"Tavily key in ${SEARCH_KEY_ENV} raises the limit."
        )
    return ToolExecutionError(message, metadata={"status": response.status_code})


def _reject_unsupported_scheme(url: str) -> None:
    try:
        scheme = urlparse(url).scheme.lower()
    except ValueError as exc:
        raise ToolExecutionError(f"invalid URL: {exc}", metadata={"url": url}) from exc
    if scheme not in _ALLOWED_SCHEMES:
        raise ToolExecutionError(
            f"unsupported URL scheme {scheme or '(none)'!r}: "
            "read_url only fetches http and https URLs",
            metadata={"url": url},
        )


async def _download(url: str) -> tuple[httpx.Response, bytes, bool]:
    """Return the response, its body, and whether the body was cut short."""
    headers = {"Accept": _ACCEPT, "Accept-Encoding": "identity"}
    async with (
        _client() as client,
        client.stream("GET", url, headers=headers) as response,
    ):
        raw = bytearray()
        async for piece in response.aiter_raw():
            raw += piece
            if len(raw) > _MAX_DOWNLOAD_BYTES:
                break
    body = _decompress(bytes(raw), response.headers.get("content-encoding", ""))
    cut = len(raw) > _MAX_DOWNLOAD_BYTES or len(body) > _MAX_DOWNLOAD_BYTES
    return response, body[:_MAX_DOWNLOAD_BYTES], cut


def _decompress(raw: bytes, encoding: str) -> bytes:
    """Undo compression a server applied unasked, never past the download cap."""
    encoding = encoding.strip().lower()
    if encoding in {"", "identity"}:
        return raw
    if encoding not in {"gzip", "x-gzip", "deflate"}:
        raise ToolExecutionError(f"read_url cannot decode {encoding} content")
    try:
        # 32 + MAX_WBITS detects a gzip or a zlib header.
        decoder = zlib.decompressobj(32 + zlib.MAX_WBITS)
        return decoder.decompress(raw, _MAX_DOWNLOAD_BYTES + 1)
    except zlib.error as exc:
        raise ToolExecutionError(f"the page is badly compressed: {exc}") from exc


def _page_text(
    response: httpx.Response, raw: bytes, url: str, metadata: dict[str, Any]
) -> tuple[str, str]:
    kind = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if not kind:
        kind = "text/html" if raw.lstrip()[:1] == b"<" else "text/plain"
    is_text = (
        kind.startswith("text/")
        or kind in _HTML_TYPES | _TEXT_TYPES
        or kind.endswith(("+json", "+xml"))
    )
    if not is_text:
        if response.is_error:
            return "", ""
        raise ToolExecutionError(
            f"read_url cannot read {kind} content", metadata=metadata
        )
    is_html = kind in _HTML_TYPES
    text = raw.decode(_charset(response, raw, is_html=is_html), errors="replace")
    return html_to_text(text, url) if is_html else ("", text)


def _charset(response: httpx.Response, raw: bytes, *, is_html: bool) -> str:
    """Pick the declared charset; many older pages name it only in a meta tag."""
    declared = response.charset_encoding
    if declared is None and is_html and (match := _META_CHARSET.search(raw[:4096])):
        declared = match.group(1).decode("ascii", errors="ignore")
    try:
        return codecs.lookup(declared or "utf-8").name
    except LookupError:
        return "utf-8"


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _cap_text(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    return encoded[:max_bytes].decode("utf-8", errors="ignore"), True
