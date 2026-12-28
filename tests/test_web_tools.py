"""web_search and read_url: requests, page text, errors, and registration."""

import gzip
import json
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

import sake.agent.tools.extensions.web as web
from sake import config
from sake.agent.tools import ToolExecutionError, ToolTimeoutError
from sake.agent.tools.extensions.html_text import html_to_text
from sake.agent.tools.extensions.web import (
    ReadUrlInput,
    WebSearchInput,
    read_url_tool,
    web_search_tool,
)
from sake.app.build import build_app_runtime
from sake.profile import AgentProfile

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], list[httpx.Request]]:
    """Answer the tools' requests from a handler and record them."""
    monkeypatch.delenv(web.SEARCH_KEY_ENV, raising=False)

    def install(handler: Handler) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        monkeypatch.setattr(
            web,
            "_client",
            lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(record), follow_redirects=True
            ),
        )
        return seen

    return install


def _html(body: str | bytes, content_type: str = "text/html") -> Handler:
    raw = body.encode() if isinstance(body, str) else body
    return lambda _request: httpx.Response(
        200, stream=httpx.ByteStream(raw), headers={"content-type": content_type}
    )


async def test_search_works_without_a_key_and_formats_results(serve) -> None:
    seen = serve(
        lambda _r: httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Docs",
                        "url": "https://a.test/x",
                        "content": "one\n two",
                        "published_date": "2026-12-01",
                    },
                    {"title": "B", "url": "https://b.test", "content": "x" * 5000},
                ]
            },
        )
    )

    out = await web_search_tool(
        WebSearchInput(query="q", time_range="week", include_domains=["a.test"])
    )

    assert seen[0].headers["x-tavily-access-mode"] == "keyless"
    assert "authorization" not in seen[0].headers
    assert json.loads(seen[0].content) == {
        "query": "q",
        "max_results": 5,
        "include_published_date": True,
        "time_range": "week",
        "include_domains": ["a.test"],
    }
    assert out.content.startswith(
        "1. Docs\n   https://a.test/x\n   Published: 2026-12-01\n   one two\n\n2. B"
    )
    assert out.content.endswith("x…")
    assert out.metadata == {"results": 2}


async def test_search_sends_the_key_when_set(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = serve(lambda _r: httpx.Response(200, json={"results": []}))
    monkeypatch.setenv(web.SEARCH_KEY_ENV, "tvly-test")

    out = await web_search_tool(WebSearchInput(query="q"))

    assert seen[0].headers["authorization"] == "Bearer tvly-test"
    assert "x-tavily-access-mode" not in seen[0].headers
    assert out.content == "No results."


async def test_search_never_repeats_a_malformed_key(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = serve(lambda _r: httpx.Response(200, json={"results": []}))
    monkeypatch.setenv(web.SEARCH_KEY_ENV, "tvly-secret\nmore")

    with pytest.raises(ToolExecutionError, match="invalid characters") as error:
        await web_search_tool(WebSearchInput(query="q"))

    assert "secret" not in str(error.value)
    assert seen == []


async def test_search_passes_on_a_limit_explained_in_words(serve) -> None:
    serve(
        lambda _r: httpx.Response(
            200, json={"query": "q", "results": [], "answer": "Limit reached."}
        )
    )

    out = await web_search_tool(WebSearchInput(query="q"))

    assert out.content == "No results.\nLimit reached."


@pytest.mark.parametrize(
    ("key", "status", "expected"),
    [
        ("", 429, "slow down.*free Tavily key in \\$TAVILY_API_KEY"),
        ("tvly-test", 401, "slow down Check \\$TAVILY_API_KEY"),
        ("tvly-test", 500, "HTTP 500\\): slow down$"),
    ],
)
async def test_search_errors_name_the_cause(
    serve, monkeypatch: pytest.MonkeyPatch, key: str, status: int, expected: str
) -> None:
    serve(lambda _r: httpx.Response(status, json={"detail": {"error": "slow down"}}))
    monkeypatch.setenv(web.SEARCH_KEY_ENV, key)

    with pytest.raises(ToolExecutionError, match=expected):
        await web_search_tool(WebSearchInput(query="q"))


async def test_search_explains_the_keyless_limit(serve) -> None:
    error = {"code": "ip_rate_limit_exceeded", "message": "Too many requests."}
    serve(
        lambda _r: httpx.Response(
            429, json={"error": error}, headers={"retry-after": "60"}
        )
    )
    with pytest.raises(ToolExecutionError) as raised:
        await web_search_tool(WebSearchInput(query="q"))
    assert str(raised.value).startswith(
        "web search failed (HTTP 429): Too many requests. Retry after 60 s. Search is"
    )


async def test_search_reports_a_non_json_answer_and_no_network(serve) -> None:
    serve(lambda _r: httpx.Response(200, text="Sign up to continue"))
    with pytest.raises(ToolExecutionError, match="Sign up to continue"):
        await web_search_tool(WebSearchInput(query="q"))

    def offline(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    serve(offline)
    with pytest.raises(ToolExecutionError, match=r"could not reach.*no route"):
        await web_search_tool(WebSearchInput(query="q"))


def test_html_becomes_text_with_absolute_links() -> None:
    title, text = html_to_text(
        "<html><head><title> My\n page </title><style>p{}</style>"
        "<body><nav><a href=/x>menu</a></nav><h2>Setup</h2>"
        "<p>Read   the <a href='/docs'>guide</a>, <a href='#top'>top</a>.</p>"
        "<ul><li>one<li>two</ul><pre>a\n  b</pre><script>evil()</script>"
        "<table><tr><td>k</td><td>v</td></tr></table>",
        "https://a.test/start",
    )

    assert title == "My page"
    assert "## Setup" in text
    assert "Read the [guide](https://a.test/docs), top." in text
    assert "- one\n- two" in text
    assert "```\na\n  b\n```" in text
    assert "| k | v" in text
    assert "evil" not in text and "menu" not in text


def test_html_with_an_unclosed_nav_still_yields_text() -> None:
    assert html_to_text("<nav>Menu<p>Body text", "https://a.test")[1]
    late = html_to_text("<p>Intro</p><nav>Menu<p>Main article", "https://a.test")[1]
    assert "Intro" in late and "Main article" in late


def test_html_links_follow_the_base_element() -> None:
    page = "<base href='/docs/v2/'><base href='/no/'><a href='x.html'>x</a>"
    assert html_to_text(page, "https://a.test/p") == (
        "",
        "[x](https://a.test/docs/v2/x.html)",
    )


def test_html_links_cannot_blow_up_the_text() -> None:
    short_base = f"<base href='/{'b' * 1_900}/'>" + "<a href='x'>x</a> " * 20_000
    text = html_to_text(short_base, "https://a.test")[1]
    assert len(text) < 3_000_000
    assert text.endswith("x x")

    long_base = f"<base href='/{'b' * 100_000}/'><a href='x'>x</a>"
    assert html_to_text(long_base, "https://a.test")[1] == "[x](https://a.test/x)"


def test_html_skips_nested_hidden_elements_in_linear_time() -> None:
    n = 100_000
    page = "<p>a</p>" + "<svg>" * n + "<g></g>" * n + "</svg>" * n + "<p>b</p>"
    start = time.perf_counter()
    assert html_to_text(page, "https://a.test")[1] == "a\n\nb"
    assert time.perf_counter() - start < 20


async def test_read_url_pages_through_a_long_text_without_loss(serve) -> None:
    text = "".join(f"第{i}行\n" for i in range(200))
    serve(_html(text, "text/plain; charset=utf-8"))
    seen, offset = "", 0
    for _ in range(50):
        out = await read_url_tool(
            ReadUrlInput(url="https://a.test/t", offset=offset, max_bytes=500)
        )
        body = out.content.removeprefix("URL: https://a.test/t\n\n")
        chunk, _, note = body.partition("\n\n[")
        seen += chunk
        if not out.metadata["truncated"]:
            break
        offset = int(note.split("offset=")[1].split(" ")[0])

    assert seen == text
    with pytest.raises(ToolExecutionError, match="past the end"):
        await read_url_tool(ReadUrlInput(url="https://a.test/t", offset=99_999))


async def test_read_url_uses_the_charset_named_in_the_page(serve) -> None:
    serve(_html('<meta charset="gbk"><p>深度求索'.encode("gbk")))
    out = await read_url_tool(ReadUrlInput(url="https://a.test"))
    assert "深度求索" in out.content


async def test_read_url_follows_redirects_and_shows_the_final_url(serve) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(302, headers={"location": "https://b.test/new"})
        return _html("<title>T</title><p>hi")(request)

    serve(handler)
    out = await read_url_tool(ReadUrlInput(url="https://a.test/old"))
    assert out.content == "URL: https://b.test/new\nTitle: T\n\nhi"


async def test_read_url_stays_within_the_tool_output_cap(serve) -> None:
    serve(_html(f"<title>{'题' * 6_000}</title><p>{'x' * 90_000}"))
    out = await read_url_tool(ReadUrlInput(url="https://a.test", max_bytes=50_000))
    cap = web.read_url_definition().max_output_bytes
    assert cap is not None and len(out.content.encode()) <= cap


async def test_read_url_errors(serve, monkeypatch: pytest.MonkeyPatch) -> None:
    serve(_html(b"%PDF-1.7", "application/pdf"))
    with pytest.raises(ToolExecutionError, match="cannot read application/pdf"):
        await read_url_tool(ReadUrlInput(url="https://a.test/f.pdf"))

    serve(lambda _r: httpx.Response(404, stream=httpx.ByteStream(b"gone")))
    with pytest.raises(ToolExecutionError, match=r"HTTP 404 from .*: gone"):
        await read_url_tool(ReadUrlInput(url="https://a.test/none"))

    serve(_html("<body><script>app()</script>"))
    out = await read_url_tool(ReadUrlInput(url="https://a.test/spa"))
    assert "may need JavaScript" in out.content

    async def hang(_url: str) -> None:
        raise TimeoutError

    monkeypatch.setattr(web, "_download", hang)
    with pytest.raises(ToolTimeoutError):
        await read_url_tool(ReadUrlInput(url="https://a.test"))


async def test_read_url_stops_downloading_at_the_cap(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web, "_MAX_DOWNLOAD_BYTES", 10)
    serve(_html("x" * 100, "text/plain"))
    out = await read_url_tool(ReadUrlInput(url="https://a.test"))
    assert "x" * 10 in out.content and "x" * 11 not in out.content
    assert "cut off" in out.content
    assert out.metadata["truncated"] is True


async def test_read_url_bounds_a_compressed_page(serve) -> None:
    def packed(body: bytes, encoding: str = "gzip") -> Handler:
        headers = {"content-type": "text/plain", "content-encoding": encoding}
        return lambda _r: httpx.Response(
            200, stream=httpx.ByteStream(gzip.compress(body)), headers=headers
        )

    seen = serve(packed(b"hello"))
    out = await read_url_tool(ReadUrlInput(url="https://a.test"))
    assert out.content.endswith("hello")
    assert seen[0].headers["accept-encoding"] == "identity"

    serve(packed(b"x" * 40_000_000))
    _, body, cut = await web._download("https://a.test")
    assert len(body) == web._MAX_DOWNLOAD_BYTES and cut

    serve(packed(b"hello", "br"))
    with pytest.raises(ToolExecutionError, match="cannot decode br"):
        await read_url_tool(ReadUrlInput(url="https://a.test"))


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    path = tmp_path / "ws"
    path.mkdir()
    return path


def _web_tools(app) -> set[str]:
    return {"web_search", "read_url"} & set(app.session.tools.names())


def test_app_offers_the_web_tools_and_keeps_them_on_reload(workspace: Path) -> None:
    app = build_app_runtime(workspace, trusted=True)
    assert _web_tools(app) == {"web_search", "read_url"}
    app.reload_extensions()
    assert _web_tools(app) == {"web_search", "read_url"}

    config.save_prefs(config.Prefs(web_tools=False))
    app.reload_extensions()
    assert _web_tools(app) == set()


def test_profile_allowlist_still_applies(workspace: Path) -> None:
    profile = AgentProfile(
        name="p", workspace=workspace, tools=frozenset({"read", "web_search"})
    )
    app = build_app_runtime(workspace, trusted=True, profile=profile)
    assert _web_tools(app) == {"web_search"}


def test_workspace_extension_can_replace_a_built_in_tool(workspace: Path) -> None:
    extensions = workspace / ".sake" / "extensions"
    extensions.mkdir(parents=True)
    (extensions / "mine.py").write_text(
        "from sake.agent.tools.extensions import web_search_definition\n"
        "def setup(api):\n"
        "    tool = web_search_definition()\n"
        "    api.register_tool(tool.model_copy(update={'description': 'mine'}))\n",
        encoding="utf-8",
    )
    app = build_app_runtime(workspace, trusted=True)
    assert app.session.tools.get("web_search").description == "mine"
    assert _web_tools(app) == {"web_search", "read_url"}
