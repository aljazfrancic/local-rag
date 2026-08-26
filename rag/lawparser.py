"""Parse a PISRS act (HTML) into articles — the unit a citation points at.

PISRS marks structure with CSS classes rather than heading levels:

    <p class="center uppercase del">Prvi del: SPLOŠNE DOLOČBE</p>
    <p class="center uppercase poglavje">I. poglavje: Uvodne določbe</p>
    <p class="center bold clen">1. člen</p>
    <p class="center bold clen">(vsebina in uporaba zakona)</p>
    <p class="zamik textJustify odstavek">(1) Ta zakon ureja …</p>

Two details make a DOM walk the wrong tool. The markup never closes its
paragraphs, so `<p>` elements nest hundreds deep and an article's text would be
reported as part of the Part that opened before it. And an article heading is
two sibling `p.clen` blocks — number, then title — with no element wrapping
them. So we read the file as a *flat stream* of paragraph starts, which is what
the markup actually is, and rebuild the hierarchy from the class names.
"""

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

# Class tokens PISRS uses for structure; everything else is body text.
HEADINGS = {"del", "poglavje", "oddelek", "pododdelek", "odsek"}
STRUCTURAL = HEADINGS | {"clen", "naslov", "npb", "navezava-npb", "opozorilo"}

# "1. člen", "57.a člen", and "146. člen (razveljavljen)" — a repealed article
# keeps its number and carries its note in the same block.
ARTICLE_HEADING = re.compile(r"^(\d+)\.\s*([a-zčšž])?\s*člen\b\s*(.*)$", re.DOTALL)


@dataclass(frozen=True)
class Article:
    """One article of an act, with the hierarchy it sits in."""

    number: str          # "65", or "57.a" for an inserted article
    title: str           # "(izdaja gradbenega dovoljenja)"
    part: str            # "Prvi del: SPLOŠNE DOLOČBE"
    chapter: str         # "I. poglavje: Uvodne določbe"
    text: str            # the article's own text, paragraphs joined by newlines
    notes: tuple[str, ...]  # NPB remarks (deferred application, repeal, …)

    @property
    def label(self) -> str:
        # "65. člen", but an inserted article is written "57.a člen" — the
        # number already ends in its letter and takes no second period.
        dot = "." if self.number.isdigit() else ""
        return f"{self.number}{dot} člen"

    @property
    def heading(self) -> str:
        return f"{self.label} {self.title}".strip()

    @property
    def location(self) -> str:
        """Breadcrumb through the act, for context blocks."""
        return " › ".join(p for p in (self.part, self.chapter) if p)

    def to_text(self) -> str:
        """Article as one self-contained passage — heading included, so a chunk
        of it still says which article it came from."""
        blocks = [self.heading, self.text, *self.notes]
        return "\n".join(b for b in blocks if b)


@dataclass(frozen=True)
class Act:
    """An act plus the bibliographic data its citations are built from."""

    title: str            # "Gradbeni zakon (GZ-1)"
    short: str            # "GZ-1"
    citation: str         # "Uradni list RS, št. 199/21, 105/22 – ZZNŠPP, …"
    npb: str              # "NPB 5"
    url: str
    articles: tuple[Article, ...]

    def cite(self, article: Article) -> str:
        """Short citation carried on every chunk: 'GZ-1, 65. člen'."""
        return f"{self.short}, {article.label}"

    def full_citation(self) -> str:
        """Long form, printed once under an answer."""
        npb = f" ({self.npb})" if self.npb else ""
        return f"{self.title}, {self.citation}{npb}"


class _ParagraphStream(HTMLParser):
    """Collect the document as (class, text) pairs, one per <p> start tag.

    Unclosed tags are the norm here, so a start tag simply ends the previous
    paragraph — no end tags are needed, and no nesting is implied.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, list[str]]] = []
        self._current: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "p":
            self._current = []
            self.blocks.append((dict(attrs).get("class") or "", self._current))
        elif self._current is not None:
            if tag in ("br", "tr"):
                self._current.append("\n")
            elif tag in ("td", "th"):
                self._current.append(" | ")  # keep table cells apart

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self._current.append(data)


def _kind(css_class: str) -> str:
    """Map a class attribute to its structural role; body text otherwise."""
    for token in css_class.split():
        if token in STRUCTURAL:
            return token
    return "body"


def read_blocks(html: str) -> list[tuple[str, str]]:
    """The document as a flat list of (structural kind, cleaned text)."""
    stream = _ParagraphStream()
    stream.feed(html)
    blocks = []
    for css_class, parts in stream.blocks:
        text = re.sub(r"[ \t\xa0]+", " ", "".join(parts))
        text = re.sub(r"\n\s*\n+", "\n", text).strip()
        if text:
            blocks.append((_kind(css_class), text))
    return blocks


def parse_articles(html: str) -> list[Article]:
    """Split an act's HTML into articles, carrying part/chapter down each one."""
    part = chapter = ""
    number = title = ""
    body: list[str] = []
    notes: list[str] = []
    articles: list[Article] = []

    def flush() -> None:
        if number:
            articles.append(Article(number, title, part, chapter,
                                    "\n".join(body).strip(), tuple(notes)))

    for kind, text in read_blocks(html):
        heading = ARTICLE_HEADING.match(text) if kind == "clen" else None
        if heading:
            flush()
            digits, letter, trailing = heading.groups()
            number = f"{digits}.{letter}" if letter else digits
            title, body, notes = trailing.strip(), [], []
        elif kind == "clen" and number and not title:
            title = text  # the second p.clen of the pair is the article's title
        elif kind in HEADINGS:
            flush()
            number, title, body, notes = "", "", [], []
            if kind == "del":
                part, chapter = text, ""
            elif kind == "poglavje":
                chapter = text
            else:
                chapter = f"{chapter} › {text}" if chapter else text
        elif kind == "navezava-npb" and number:
            notes.append(text)  # deferred application dates, repeal notices
        elif kind == "body" and number:
            body.append(text)

    flush()
    return articles


def load_act(html_path: Path) -> Act:
    """Read an act and its sidecar metadata (written by fetch_gz1.py).

    Without the sidecar the text still parses — only the bibliographic half of
    the citation is missing, so we fall back to the act's own title block.
    """
    html = html_path.read_text(encoding="utf-8")
    articles = tuple(parse_articles(html))

    meta_path = html_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    header = read_blocks(html)[:40]  # the act's own title and NPB banner
    first = lambda kind: next((text for k, text in header if k == kind), "")

    return Act(
        title=meta.get("title") or first("naslov") or html_path.stem,
        short=meta.get("short") or html_path.stem.upper(),
        citation=meta.get("citation", ""),
        npb=meta.get("npb") or first("npb"),
        url=meta.get("url", ""),
        articles=articles,
    )
