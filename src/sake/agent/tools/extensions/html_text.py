"""Turn an HTML page into compact Markdown-like text for the model."""

import re
from contextlib import suppress
from html.parser import HTMLParser
from urllib.parse import urljoin

_HIDDEN = frozenset({"script", "style", "noscript", "template", "svg", "iframe"})
_PAGE_CHROME = frozenset({"nav", "footer"})
_HEADINGS = {f"h{level}": "#" * level + " " for level in range(1, 7)}
_BLOCKS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "dd",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figure",
        "form",
        "header",
        "main",
        "ol",
        "p",
        "section",
        "table",
        "tr",
        "ul",
    }
)
# Short links against a long <base> could otherwise grow a page a thousandfold.
_MAX_URL_CHARS = 2_000
_MAX_LINK_CHARS_TOTAL = 2_000_000
_SPACES = re.compile(r"[ \t\r\n\f\v\u00a0]+")
_BLANK_LINES = re.compile(r"\n(?:[ \t]*\n){2,}")


class _TextExtractor(HTMLParser):
    def __init__(self, base_url: str, skipped: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.parts: list[str] = []
        self._base_url = base_url
        self._skipped = skipped
        self._has_base = False
        self._link_chars_left = _MAX_LINK_CHARS_TOTAL
        # The outermost skipped element, and how deeply it nests in itself.
        self.skipping: str | None = None
        self._skip_depth = 0
        self._pre_depth = 0
        self._in_title = False
        self._link: tuple[str, int] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.skipping is not None:
            self._skip_depth += tag == self.skipping
            return
        if tag in self._skipped:
            self.skipping, self._skip_depth = tag, 1
        elif tag == "base":
            self._set_base(dict(attrs).get("href"))
        elif tag == "title":
            # An inline SVG may carry its own <title>; the page's comes first.
            self._in_title = not self.title
        elif tag == "pre":
            self._pre_depth += 1
            self.parts.append("\n\n```\n")
        elif tag in _HEADINGS:
            self.parts.append(f"\n\n{_HEADINGS[tag]}")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag == "br":
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")
        elif tag in _BLOCKS:
            self.parts.append("\n" if tag in {"tr", "div"} else "\n\n")
        elif tag == "a":
            self._close_link()
            href = (dict(attrs).get("href") or "").strip()
            if href and not href.startswith("#"):
                self._link = (href, len(self.parts))

    def handle_endtag(self, tag: str) -> None:
        if self.skipping is not None:
            self._skip_depth -= tag == self.skipping
            if not self._skip_depth:
                self.skipping = None
            return
        if tag == "title":
            self._in_title = False
        elif tag == "pre" and self._pre_depth:
            self._pre_depth -= 1
            self.parts.append("\n```\n\n")
        elif tag == "a":
            self._close_link()
        elif tag in _HEADINGS or tag in _BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skipping is not None:
            return
        if self._in_title:
            self.title += data
        elif self._pre_depth:
            self.parts.append(data)
        else:
            self.parts.append(_SPACES.sub(" ", data))

    def _set_base(self, href: str | None) -> None:
        if href and len(href) <= _MAX_URL_CHARS and not self._has_base:
            self._has_base = True
            with suppress(ValueError):
                self._base_url = urljoin(self._base_url, href.strip())

    def _close_link(self) -> None:
        if self._link is None:
            return
        href, start = self._link
        self._link = None
        label = _SPACES.sub(" ", "".join(self.parts[start:])).strip()
        if len(href) > _MAX_URL_CHARS or self._link_chars_left <= 0:
            return
        try:
            target = urljoin(self._base_url, href)
        except ValueError:
            return
        if label and target.startswith(("http://", "https://")):
            self.parts[start:] = [f"[{label}]({target})"]
            self._link_chars_left -= len(target)


def _extract(
    markup: str, base_url: str, skipped: frozenset[str]
) -> tuple[str, str, str | None]:
    parser = _TextExtractor(base_url, skipped)
    parser.feed(markup)
    parser.close()
    lines = [line.rstrip() for line in "".join(parser.parts).split("\n")]
    text = _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()
    return " ".join(parser.title.split()), text, parser.skipping


def html_to_text(markup: str, base_url: str) -> tuple[str, str]:
    """Return ``(title, text)``, with links made absolute against ``base_url``."""
    title, text, unclosed = _extract(markup, base_url, _HIDDEN | _PAGE_CHROME)
    if not text or unclosed in _PAGE_CHROME:
        # An unclosed <nav> would otherwise swallow the rest of the page.
        title, text, _ = _extract(markup, base_url, _HIDDEN)
    return title, text
