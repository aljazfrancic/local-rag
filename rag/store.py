"""ChromaDB wrapper: one persistent collection, cosine space, our own embeddings.

Chroma never sees raw text without a vector — we always pass embeddings
explicitly so its English-centric default embedder is never used.
"""

import chromadb

DB_PATH = "chroma_db"
COLLECTION = "docs"


def _client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=DB_PATH)


def rebuild_collection() -> chromadb.Collection:
    """Drop and recreate the collection (full re-ingest, simplest correct thing)."""
    client = _client()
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
    source: str | None = None,
) -> list[dict]:
    """Return top_k hits as dicts: text, source, chunk, distance.

    `source` optionally restricts the search to a single file (metadata filter).
    """
    res = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        where={"source": source} if source else None,
    )
    return [
        {"text": doc, "source": meta["source"], "chunk": meta["chunk"], "distance": dist}
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
