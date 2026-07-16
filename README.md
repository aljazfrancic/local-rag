# Local RAG — Ollama + ChromaDB, no frameworks

A complete Retrieval-Augmented Generation pipeline that runs **entirely on your own
machine**: documents are chunked, embedded, and stored locally, questions are answered by
a local LLM, and no byte of your data ever leaves the laptop. The demo corpus is a set of
internal documents of a fictional Slovenian company — multilingual retrieval over a
non-English corpus is part of the point.

There is **no LangChain, LlamaIndex, or Haystack** here. Every step — recursive chunking,
batched embedding, vector search, prompt assembly, streaming generation — is a small,
readable function you can point at. The whole pipeline is ~300 lines of Python, built to
show *how RAG actually works* rather than how to configure a framework.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["ingest.py"]
        A[docs/ *.md *.txt *.pdf] --> B[chunker.py<br/>recursive split 1000/150]
        B --> C[embedder.py<br/>bge-m3 via Ollama, CPU]
        C --> D[(ChromaDB<br/>cosine space)]
    end
    subgraph Query["chat.py"]
        Q[question] --> E[embed query<br/>bge-m3, CPU]
        E --> D
        D -->|top-k chunks| P[prompt with numbered<br/>context blocks]
        P --> L[gemma3:4b via Ollama, GPU]
        L --> S[streamed answer + Viri: sources]
    end
```

## Quickstart

```bash
# 1. Ollama + models
curl -fsSL https://ollama.com/install.sh | sh
ollama pull bge-m3        # multilingual embeddings, ~1.2 GB
ollama pull gemma3:4b     # default chat model, reliable Slovenian
ollama pull llama3.2:3b   # optional: faster low-VRAM alternative for English docs

# 2. Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Index the sample docs and chat
python ingest.py docs/
python chat.py                 # options: --model, --top-k, --show-chunks, --source
```

Try: `Koliko dni letnega dopusta imam?` — or ask in English; retrieval works across
languages.

> **Demoing on low VRAM?** Ollama unloads idle models after ~5 minutes, so the first
> question after a pause pays a cold-start reload (tens of seconds on 3 GB cards).
> Start the server with `OLLAMA_KEEP_ALIVE=1h ollama serve` and fire one warm-up
> query before the audience arrives.

## Design decisions

- **`bge-m3` for embeddings** — English-centric embedders (like Chroma's default
  all-MiniLM) encode Slovenian poorly; bge-m3 is multilingual by design.
- **Own embeddings on both `add` and `query`** — Chroma's built-in embedder is never
  used, so the same multilingual model is guaranteed on both sides of the search.
- **Cosine space** (`hnsw:space: cosine`) — the standard metric for sentence embeddings;
  Chroma's default is L2.
- **Chunks of ~1000 chars with ~150 overlap** — big enough to hold a whole policy rule,
  overlap so facts on a boundary survive in at least one chunk.
- **No frameworks** — every pipeline step is explicit and debuggable; the abstraction
  layers of LangChain & co. hide exactly the parts this repo wants to show.
- **`num_gpu=0` for embeddings** — bge-m3 runs on CPU so the chat model stays resident
  in the 3 GB of VRAM; otherwise Ollama swaps models on every turn.
- **Drop-and-rebuild ingest** — re-indexing from scratch each run is the simplest thing
  that is always correct for a corpus this size; no stale-chunk bookkeeping.
- **Context blocks in document order, not similarity order** — a block that starts
  mid-list derails small models; re-sorting retrieved chunks by (source, chunk) fixed
  truncated answers empirically.
- **Explicit language hint** — small models won't infer the answer language from the
  question when all context is Slovenian; a ten-line stopword vote appends "answer in
  English" when the question looks English.
- **`gemma3:4b` as default chat model** — originally `llama3.2:3b` (fastest, fits fully
  in 3 GB VRAM), but it misanswered Slovenian questions even with perfect retrieval;
  the default was flipped after evaluation. llama remains a `--model` option for
  English corpora.
- **Refusal-aware source label** — retrieval always returns the top-k nearest chunks,
  proximity is not relevance; when the model refuses, sources print as "inspected, no
  answer found" instead of implying they backed an answer. Grounding lives in the
  generation layer here (visible with `--show-chunks`); production would add a
  similarity threshold at the retrieval layer too.

## Sample data

The three documents in `docs/` (leave policy, IT instructions, customer-support FAQ) are
fictional and deliberately **written in Slovenian**: the demo shows that a multilingual
embedding model retrieves the right Slovenian chunks even for English questions.

## Production path

What changes when this pattern grows up, one line each:

- **Vector store:** Qdrant or pgvector instead of embedded Chroma (concurrency, backups).
- **Retrieval:** hybrid search — BM25 + vector with reciprocal-rank fusion — topped by a
  cross-encoder reranker.
- **Security:** access-control metadata on chunks, filtered at query time per user
  (see the `--source` flag for the miniature version of this idea).
- **Serving:** vLLM (or another batching server) instead of Ollama for throughput.
- **Quality:** RAGAS-style evaluation of faithfulness and answer relevance in CI.
- **Ingestion:** incremental upserts with content hashes instead of drop-and-rebuild.

## Tests

The chunker has unit tests (the only pure-logic component): `pip install pytest && pytest`.

## License

[MIT](LICENSE)
