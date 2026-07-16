"""Ollama embedding wrapper with batching.

Embeddings run with num_gpu=0 so bge-m3 stays on the CPU and the chat model
keeps the 3 GB of VRAM to itself — no model swapping between turns.
"""

import ollama

EMBED_MODEL = "bge-m3"
BATCH_SIZE = 16


def embed_texts(texts: list[str], batch_size: int = BATCH_SIZE) -> list[list[float]]:
    """Embed a list of texts in batches. Returns one vector per text."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        r = ollama.embed(model=EMBED_MODEL, input=batch, options={"num_gpu": 0})
        vectors.extend(r["embeddings"])
    return vectors


def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([text])[0]
