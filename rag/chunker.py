"""Recursive character splitter — the fallback for articles too long to embed whole.

Articles are the chunks here (see ingest.py); this runs only on the minority
that exceed the embedding window, GZ-1's 14 000-character definitions article
being the extreme case. No dependencies — this is the whole trick.
"""

SEPARATORS = ["\n\n", "\n", ". ", " "]


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into ~chunk_size character chunks with ~overlap overlap.

    Tries separators from coarsest (paragraph) to finest (word): the text is
    split on the first separator that occurs, oversized pieces are recursively
    re-split with the remaining separators, and the resulting pieces are packed
    greedily into chunks, carrying a tail of the previous chunk as overlap.
    """
    pieces = _split(text, SEPARATORS)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current)
            current = current[-overlap:] if overlap else ""
        current += piece
    if current.strip():
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def _split(text: str, separators: list[str]) -> list[str]:
    """Split on the first separator present; recurse into oversized pieces."""
    if not separators:
        return [text]
    sep, rest = separators[0], separators[1:]
    if sep not in text:
        return _split(text, rest)
    pieces = []
    for part in text.split(sep):
        part += sep  # keep the separator so chunks rejoin naturally
        pieces.extend(_split(part, rest) if len(part) > 1000 else [part])
    return pieces
