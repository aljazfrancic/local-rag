"""Index an act into the local vector store, one article at a time.

The unit of retrieval here is the *article*, not an arbitrary window of
characters: an article is what a citation points at, and it is the smallest
piece of an act that is meant to be read on its own. Splitting on articles
instead of on a character count is what makes "(65. člen)" a checkable claim
rather than a guess about which part of a scroll a sentence came from.

Long articles (GZ-1's definitions run 14 000 characters) still have to be split
to fit the embedding window; each piece keeps the article heading and the
citation, so a chunk never loses its reference.

Usage: python ingest.py docs/
"""

import argparse
import hashlib
import time
from pathlib import Path

from rich.console import Console

from rag.chunker import chunk_text
from rag.embedder import embed_texts
from rag.lawparser import Act, Article, load_act
from rag.store import add_chunks, mark_ready, rebuild_collection

console = Console()

# Articles longer than this are split; below it an article is one chunk, which
# is the case for roughly half of GZ-1 (76 of its 160 articles).
MAX_ARTICLE_CHARS = 1200
OVERLAP = 150


def article_chunks(act: Act, article: Article) -> list[tuple[str, dict]]:
    """One article as (text, metadata) pairs, ready to embed.

    A split article repeats its heading on every piece: the embedding of a
    fragment then still carries what the fragment is about, and a retrieved
    fragment still shows the reader which article they are looking at.
    """
    body = article.to_text()
    pieces = ([body] if len(body) <= MAX_ARTICLE_CHARS
              else chunk_text(body, chunk_size=MAX_ARTICLE_CHARS, overlap=OVERLAP))

    total = len(pieces)
    chunks = []
    for index, piece in enumerate(pieces):
        # Every piece after the first opens mid-article; re-attach the heading
        # so the chunk still states which article it belongs to.
        text = piece if piece.startswith(article.heading) else f"{article.heading}\n{piece}"
        chunks.append((text, {
            "act": act.short,
            "act_title": act.title,
            "citation": act.cite(article),      # "GZ-1, 65. člen"
            "clen": article.number,             # "65", "57.a"
            "label": article.label,             # "65. člen"
            "title": article.title,             # "(pridobivanje mnenj)"
            "location": article.location,       # part › chapter
            "part": index,                      # which piece of a split article
            "parts": total,
        }))
    return chunks


def ingest_act(collection, path: Path) -> tuple[Act, int]:
    """Parse, embed and store one act. Returns the act and its chunk count."""
    act = load_act(path)
    if not act.articles:
        console.print(f"[yellow]warning:[/] no articles parsed from {path}, skipping")
        return act, 0

    chunks = [c for article in act.articles for c in article_chunks(act, article)]
    texts = [text for text, _ in chunks]
    metadatas = [meta for _, meta in chunks]
    ids = [hashlib.sha256(f"{act.short}:{m['clen']}:{m['part']}".encode()).hexdigest()[:16]
           for m in metadatas]

    add_chunks(collection, ids=ids, texts=texts,
               embeddings=embed_texts(texts), metadatas=metadatas)

    split = sum(1 for m in metadatas if m["parts"] > 1 and m["part"] == 0)
    console.print(f"indexed [bold]{act.title}[/] ({act.npb}) → "
                  f"{len(act.articles)} členov, {len(chunks)} chunks "
                  f"({split} dolgih členov razdeljenih)")
    return act, len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index PISRS acts (HTML) into ChromaDB, one chunk per article.")
    parser.add_argument("folder", type=Path, help="folder with .html acts")
    args = parser.parse_args()

    start = time.time()
    collection = rebuild_collection()  # drop & recreate every run
    acts = total = 0

    for path in sorted(args.folder.rglob("*.html")):
        _, count = ingest_act(collection, path)
        acts += bool(count)
        total += count

    if not acts:
        console.print(f"[red]nothing indexed[/] — no .html act in {args.folder}. "
                      "Run [bold]python fetch_gz1.py[/] first.")
        return

    mark_ready()  # readers may open the database from here on
    console.print(f"\n[green]done:[/] {acts} predpis(ov), {total} chunks, "
                  f"{time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
