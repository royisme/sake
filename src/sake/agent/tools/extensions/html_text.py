"""Turn an HTML page into compact Markdown-like text for the model."""

import re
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
_SPACES = re.compile(r"[ \t\r\n\f\v\u00a0]+")
_BLANK_LINES = re.compile(r"\n(?:[ \t]*\n){2,}")


class _TextExtractor(HTMLParser):
    def __init__(self, base_url: str, skipped: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.parts: list[str] = []
        self._base_url = base_url
        self._skipped = skipped
        self._skip_stack: list[str] = []
        self._pre_depth = 0
        self._in_title = False
        self._link: tuple[str, int] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._skipped:
            self._skip_stack.append(tag)
        if self._skip_stack:
            return
        if tag == "title":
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
        if self._skip_stack:
            if tag in self._skip_stack:
                while self._skip_stack.pop() != tag:
                    pass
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
        if self._skip_stack:
            return
        if self._in_title:
            self.title += data
        elif self._pre_depth:
            self.parts.append(data)
        else:
            self.parts.append(_SPACES.sub(" ", data))

    def _close_link(self) -> None:
        if self._link is None:
            return
        href, start = self._link
        self._link = None
        label = _SPACES.sub(" ", "".join(self.parts[start:])).strip()
        try:
            target = urljoin(self._base_url, href)
        except ValueError:
            return
        if label and target.startswith(("http://", "https://")):
            self.parts[start:] = [f"[{label}]({target})"]


def _extract(markup: str, base_url: str, skipped: frozenset[str]) -> tuple[str, str]:
    parser = _TextExtractor(base_url, skipped)
    parser.feed(markup)
    parser.close()
    lines = [line.rstrip() for line in "".join(parser.parts).split("\n")]
    text = _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()
    return " ".join(parser.title.split()), text


def html_to_text(markup: str, base_url: str) -> tuple[str, str]:
    """Return ``(title, text)``, with links made absolute against ``base_url``."""
    title, text = _extract(markup, base_url, _HIDDEN | _PAGE_CHROME)
    if not text:
        # An unclosed <nav> would otherwise swallow the whole page.
        title, text = _extract(markup, base_url, _HIDDEN)
    return title, text
