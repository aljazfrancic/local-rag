"""ChromaDB wrapper: one persistent collection, cosine space, our own embeddings.

Chroma never sees raw text without a vector — we always pass embeddings
explicitly so its English-centric default embedder is never used.

Every chunk carries the citation of the article it came from, so retrieval
returns not just text but the reference an answer has to cite.
"""

from pathlib import Path

import chromadb

DB_PATH = "chroma_db"
COLLECTION = "predpisi"

# Embedded Chroma is single-process: a reader that opens the database while
# ingest.py is dropping and recreating the collection ends up holding a handle
# to segments that no longer exist on disk. This marker is the handshake — it
# is cleared the moment a rebuild starts and written only once the index is
# complete, so a reader (server.py) can tell "not ready yet" from "broken".
READY_MARKER = ".ready"


def _client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=DB_PATH)


def _marker() -> Path:
    return Path(DB_PATH) / READY_MARKER


def is_ready() -> bool:
    """True when a completed index is safe to open."""
    return _marker().exists()


def mark_ready() -> None:
    """Called by ingest.py once every chunk is written."""
    _marker().touch()


def rebuild_collection() -> chromadb.Collection:
    """Drop and recreate the collection (full re-ingest, simplest correct thing)."""
    client = _client()  # creates DB_PATH if this is the first run
    _marker().unlink(missing_ok=True)  # readers: stay out until we are done
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass  # first run: nothing to delete
    return client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def get_collection() -> chromadb.Collection:
    """Open the existing collection for querying."""
    return _client().get_collection(COLLECTION)


def add_chunks(
    collection: chromadb.Collection,
    ids: list[str],
    texts: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
) -> None:
    """Store pre-embedded chunks."""
    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


def query(
    collection: chromadb.Collection,
    embedding: list[float],
    top_k: int = 4,
    act: str | None = None,
    clen: str | None = None,
) -> list[dict]:
    """Return the top_k nearest chunks, each with its article citation.

    `act` restricts the search to one act and `clen` to a single article —
    the miniature version of the access-control filtering a multi-tenant
    deployment would do on the same metadata.
    """
    filters = [{k: v} for k, v in (("act", act), ("clen", clen)) if v]
    where = filters[0] if len(filters) == 1 else {"$and": filters} if filters else None

    res = collection.query(query_embeddings=[embedding], n_results=top_k, where=where)
    return [
        {**meta, "text": doc, "distance": dist}
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def articles_in(collection: chromadb.Collection) -> int:
    """How many distinct articles are indexed — printed at chat startup."""
    metas = collection.get(include=["metadatas"])["metadatas"]
    return len({(m["act"], m["clen"]) for m in metas})
