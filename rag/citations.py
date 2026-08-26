"""Article citations: format them, and check the model actually made them.

The prompt asks for a citation after every claim. Asking is not enforcing —
a small model will occasionally answer bare, or cite an article it never saw.
So every answer is checked against the articles that were really retrieved:

  * cited        — article referenced in the answer *and* present in the context
  * unsupported  — referenced but never retrieved: a fabricated citation
  * uncited      — a substantive answer that cites nothing at all

Both failures are reported under the answer instead of being silently dressed
up as sources. That is the whole point of a citation-bound RAG: you can see
when the citation contract was broken.
"""

import re
from dataclasses import dataclass

# "65. člen", "65. členom", "57.a člen", "prvi odstavek 65. člena" — Slovenian
# inflects the noun, so match the stem and let the ending run. A number is
# required: a bare cross-reference ("v skladu s prejšnjim členom") points
# somewhere, but it is not a citation anyone can check.
ARTICLE_REFERENCE = re.compile(r"\b(\d+(?:\.\s*[a-zčšž])?)\.?\s*člen\w*", re.IGNORECASE)

_WHITESPACE = re.compile(r"\s+")


def find_references(text: str) -> list[str]:
    """Article numbers cited in a piece of text, in order, deduplicated."""
    found: list[str] = []
    for match in ARTICLE_REFERENCE.finditer(text):
        number = _WHITESPACE.sub("", match.group(1)).rstrip(".").lower()
        if number not in found:
            found.append(number)
    return found


@dataclass(frozen=True)
class CitationCheck:
    """Verdict on one answer's citations."""

    cited: list[str]        # article numbers backed by the retrieved context
    unsupported: list[str]  # article numbers cited but never retrieved
    refused: bool           # the model said the answer is not in the act

    @property
    def uncited(self) -> bool:
        """A real answer that cites no article — the contract's other failure."""
        return not self.refused and not self.cited

    @property
    def ok(self) -> bool:
        return self.refused or (bool(self.cited) and not self.unsupported)


def check(answer: str, retrieved: list[str], refusal: str) -> CitationCheck:
    """Compare the answer's citations against what retrieval actually returned."""
    available = {n.lower() for n in retrieved}
    cited, unsupported = [], []
    for number in find_references(answer):
        (cited if number in available else unsupported).append(number)
    return CitationCheck(cited, unsupported, refusal in answer)


def sources_line(act_title: str, hits: list[dict], verdict: CitationCheck) -> str:
    """The line under an answer: which articles back it, and what went wrong.

    Retrieval always returns the k nearest articles — proximity is not
    relevance — so when nothing was cited we name them as *inspected*, never as
    sources for a claim they did not support.
    """
    if verdict.cited:
        backing = {n.lower() for n in verdict.cited}
        labels = _labels(h for h in hits if h["clen"].lower() in backing)
        line = f"Viri: {', '.join(labels)} — {act_title}"
    else:
        head = ("Pregledani členi (odgovora ni v njih):" if verdict.refused
                else "Pregledani členi (odgovor jih ne navaja):")
        line = f"{head} {', '.join(_labels(hits))} — {act_title}"

    if verdict.unsupported:
        missing = ", ".join(f"{n}. člen" for n in verdict.unsupported)
        line += f"\n⚠ Navedeno, a ni med najdenimi členi: {missing}"
    return line


def _labels(hits) -> list[str]:
    """Unique article labels in numeric order: 9., 10., 57., 57.a."""
    return sorted({h["label"] for h in hits}, key=_sort_key)


def _sort_key(label: str) -> tuple[int, str]:
    match = re.match(r"(\d+)(.*)", label)
    return (int(match.group(1)), match.group(2)) if match else (0, label)
