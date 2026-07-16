"""Ingest documents into the local vector store.

Usage: python ingest.py docs/ [--reset]
"""

import argparse
import hashlib
import time
from pathlib import Path

from pypdf import PdfReader
from rich.console import Console

from rag.chunker import chunk_text
from rag.embedder import embed_texts
from rag.store import add_chunks, rebuild_collection

console = Console()


def read_file(path: Path) -> str:
    """Extract text from .md/.txt/.pdf. Returns '' if nothing extractable."""
    if path.suffix == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Index .md/.txt/.pdf files into ChromaDB.")
    parser.add_argument("folder", type=Path, help="folder with documents")
    parser.add_argument("--reset", action="store_true",
                        help="rebuild the collection (this always happens; flag kept for clarity)")
    args = parser.parse_args()

    start = time.time()
    collection = rebuild_collection()  # drop & recreate every run — simplest correct thing
    files_indexed = 0
    total_chunks = 0

    for path in sorted(args.folder.rglob("*")):
        if path.suffix not in {".md", ".txt", ".pdf"}:
            continue
        text = read_file(path)
        if not text.strip():
            console.print(f"[yellow]warning:[/] no extractable text in {path}, skipping")
            continue
        chunks = chunk_text(text)
        embeddings = embed_texts(chunks)
        add_chunks(
            collection,
            ids=[hashlib.sha256(f"{path.name}:{i}".encode()).hexdigest()[:16]
                 for i in range(len(chunks))],
            texts=chunks,
            embeddings=embeddings,
            metadatas=[{"source": path.name, "chunk": i} for i in range(len(chunks))],
        )
        console.print(f"indexed [bold]{path.name}[/] → {len(chunks)} chunks")
        files_indexed += 1
        total_chunks += len(chunks)

    console.print(f"\n[green]done:[/] {files_indexed} files, {total_chunks} chunks, "
                  f"{time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
