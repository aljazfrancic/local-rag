# GZ-1 RAG — vprašanja o Gradbenem zakonu z obveznim citatom člena

A Retrieval-Augmented Generation pipeline over a **public Slovenian legal source**:
the Gradbeni zakon (GZ-1), fetched from [PISRS](https://pisrs.si/pregledPredpisa?id=ZAKO8244),
split **into its articles**, and indexed so that every answer names the article it
came from — and gets **checked** for it afterwards.

It runs **entirely on your own machine**. Ollama serves the models, ChromaDB holds the
vectors, no byte of a question leaves the laptop. There is **no LangChain, LlamaIndex
or Haystack**: source acquisition, article parsing, embedding, vector search, prompt
assembly, streaming generation and citation verification are each a small, readable
function you can point at.

> **Ni pravni nasvet.** The indexed text is PISRS's *neuradno prečiščeno besedilo* —
> officially "zgolj informativni delovni pripomoček". For anything binding, read the
> Uradni list. The point of this repo is the pipeline, not legal advice.

## Why articles

The generic RAG demo chops documents into 1 000-character windows and cites the
*file* an answer came from. For a statute that is useless: "vir: gz-1.html" tells a
reader nothing they can check. An **article** is the unit a citation points at, the
unit a lawyer quotes, and the smallest piece of an act meant to be read alone.

So the article is the chunk. `65. člen` is a claim you can verify in ten seconds —
and one this pipeline verifies for you.

```mermaid
flowchart TD
    subgraph Fetch["fetch_gz1.py — once per amendment"]
        P[PISRS API] -->|HTML of newest NPB| H[docs/gz-1.html<br/>+ .meta.json citation]
    end
    subgraph Ingest["ingest.py"]
        H --> L[lawparser.py<br/>flat p-stream → 160 articles]
        L --> C[1 chunk per article<br/>long ones split, heading kept]
        C --> E[embedder.py<br/>bge-m3 via Ollama, CPU]
    end
    E --> D[(ChromaDB<br/>cosine · citation in metadata)]
    subgraph Query["chat.py / server.py — every question"]
        Q[question] --> QE[embed query] --> D
        D -->|top-k articles| PR[prompt: blocks headed<br/>by their citation]
        PR --> M[gemma3:4b via Ollama, GPU]
        M --> G[citations.py<br/>verify every N. člen]
        G --> S[answer + verified Viri:]
    end
    W[Open WebUI] -->|OpenAI API| Q
```

## The citation guard

Asking a model to cite is not the same as making it cite. Every answer is checked
against the articles that were **actually retrieved**:

| what happened | what you see |
|---|---|
| cited an article that was retrieved | `Viri: 59. člen — Gradbeni zakon (GZ-1)` |
| cited an article that was **never retrieved** | `⚠ Navedeno, a ni med najdenimi členi: 4. člen` |
| answered but cited nothing | `Pregledani členi (odgovor jih ne navaja): …` |
| refused — not in the act | `Pregledani členi (odgovora ni v njih): …` |

That middle row is not hypothetical. Asked about the validity of a building permit,
`gemma3:4b` correctly quoted three sentences from article 59 and then attributed the
fourth to "(4. člen)" — an article it had never been shown. The guard catches it and
says so, instead of printing a tidy source line over a fabricated reference.

## Quickstart — one container with Open WebUI

Everything — Ollama, the RAG pipeline, and [Open WebUI](https://github.com/open-webui/open-webui)
**v0.11.1** as a browser chat — runs from a single image:

```bash
docker build -t gz1-rag .
docker run -d --name gz1-rag -p 3000:8080 \
  -v ollama:/root/.ollama \
  -v open-webui:/app/backend/data \
  gz1-rag
# Docker containers can't see the host GPU unless you grant it: on NVIDIA
# hardware add --gpus=all (needs the NVIDIA Container Toolkit installed on the
# host). Without the flag the container is CPU-only — works, just slower.
```

Open <http://localhost:3000>; it answers within about half a minute of `docker run`.
The container starts Ollama, pulls the models on first run (~4 GB, one-time — the
`ollama` volume keeps them across restarts), and serves Open WebUI with a single
model, **local-rag**: every message goes through the full retrieve → prompt →
generate → verify pipeline.

Indexing `docs/` runs in the background and takes about five minutes on CPU (well
under one with `--gpus=all`). Ask something before it finishes and the model replies
*"Predpis se še indeksira"* — it starts answering for real the moment the index is
complete, with no restart. Blocking the UI on the ingest instead would leave port
3000 refusing connections for five minutes, which looks exactly like a crashed
container.

The act is committed to `docs/`, so the build and the boot need no network. Pass
`-e REFRESH_SOURCES=1` to pull the current consolidated text from PISRS at startup —
worth doing after an amendment is published. Other knobs: `-e CHAT_MODEL=llama3.2:3b`,
`-e TOP_K=8`. Authentication is off by default (local single-user demo); remove
`WEBUI_AUTH=false` from the [Dockerfile](Dockerfile) before exposing it beyond localhost.

## Quickstart — bare metal

```bash
# 1. Ollama + models
curl -fsSL https://ollama.com/install.sh | sh
ollama pull bge-m3        # multilingual embeddings, ~1.2 GB
ollama pull gemma3:4b     # default chat model, reliable Slovenian

# 2. Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Fetch the act, index it, ask
python fetch_gz1.py            # docs/gz-1.html + docs/gz-1.meta.json  (~2 s)
python ingest.py docs/         # 160 členov → 332 chunks  (~4.5 min on CPU)
python chat.py                 # --model, --top-k, --show-chunks, --act, --clen
```

The OpenAI-compatible API also runs bare-metal (`uvicorn server:app --port 8000`) if
you want to point an existing Open WebUI or any OpenAI client at the pipeline.

> **Demoing on low VRAM?** Ollama unloads idle models after ~5 minutes, so the first
> question after a pause pays a cold-start reload (tens of seconds on 3 GB cards).
> Start the server with `OLLAMA_KEEP_ALIVE=1h ollama serve` and fire one warm-up
> query before the audience arrives.

## Questions to try

Real answers from this pipeline, `gemma3:4b`, `--top-k 5`. Every citation below was
verified against what retrieval actually returned.

**1. `Kdo so udeleženci pri graditvi objektov?`**
> Udeleženci pri graditvi objektov so investitor, projektant, nadzornik in izvajalec. (12. člen)
> — *Viri: 12. člen*

The crispest possible demo: a one-sentence answer, one article, exactly right.

**2. `Koliko časa velja gradbeno dovoljenje?`**
> Gradbeno dovoljenje preneha veljati, če investitor ne začne z gradnjo v **petih letih**
> od njegove pravnomočnosti … (59. člen)
> — *Viri: 59. člen*

A number with legal consequences, traced to the article that sets it.

**3. `V kakšnem roku mora mnenjedajalec podati mnenje?`**
> Mnenjedajalec mora mnenje podati v 30 dneh od prejema zahteve (43. člen, odstavek 5).
> Rok se lahko podaljša na zahtevo investitorja (43. člen, odstavek 5).
> — *Viri: 43. člen*

Retrieval returned four articles carrying three different deadlines: 15 days for
projektni pogoji (42. člen), 5 + 15 days for the poziv in article 47, 30 days for a
mnenje (43. člen), 30 days again in the integral procedure (65. člen). "30 days"
alone would be an answer you could not act on — the citation is what tells you which
step of which procedure you are standing in.

**4. `Kdaj moram vložiti zahtevo za izdajo uporabnega dovoljenja?`**
> … najpozneje v 30 dneh po prejemu obvestila izvajalca ali nadzornika, da je gradnja
> končana (80. člen).
> — *Viri: 80. člen*

A deadline that starts on an event, not a date — the kind of detail keyword search
misses and a summary flattens.

**5. `Kaj odredi inšpektor, če gre za nelegalen objekt?`**
> … pristojni inšpektor odredi, da se gradnja takoj ustavi in da se zgrajeni objekt …
> odstrani na stroške inšpekcijskega zavezanca … (93. člen)
> — *Viri: 93. člen*

Reaches the far end of the act — Sedmi del, inšpekcijski nadzor — where none of the
earlier questions landed.

**6. `How long is a building permit valid?`** — ask in English
> A building permit is valid for five years if … construction has not commenced within
> five years from its validity date (59. člen).
> — *Viri: 59. člen*

The corpus is entirely Slovenian; `bge-m3` retrieves article 59 from an English
question, and the answer comes back in English with the citation left in its original
form — a citation is a reference, not a phrase to translate.

**7. `Koliko dni letnega dopusta mi pripada?`** — the refusal
> V zakonu nisem našel odgovora.
> — *Pregledani členi (odgovora ni v njih): 43. člen, 62. člen, 76. člen, 142. člen, 158. člen*

Annual leave is in the ZDR-1, not the GZ-1. Retrieval still returns five articles —
proximity is not relevance — so the pipeline names them as *inspected*, never as
sources for an answer they did not give.

Also worth a try: `python chat.py --clen 59` pins retrieval to one article,
`--show-chunks` prints the retrieved articles with their cosine distances.

## Design decisions

- **HTML, not PDF or Word** — PISRS offers all three. Only the HTML carries the
  structure as markup (`<p class="clen">`, `class="del"`, `class="poglavje"`), so
  articles are *recovered* rather than guessed from PDF line breaks.
- **Newest NPB, not the original text** — the *neuradno prečiščeno besedilo* has every
  amendment merged in. Citing the 2021 original would quote provisions that no longer
  apply — the act has been consolidated five times since (this is NPB 5).
- **A flat paragraph stream, not a DOM walk** — PISRS never closes its `<p>` tags, so a
  DOM parser nests them hundreds deep and reports an article's text as content of the
  Part that opened before it. Reading the file as a flat stream of paragraph *starts*
  is what the markup actually is. An article heading is also two sibling `p.clen`
  blocks — number, then title — with nothing wrapping them, so there is no element to
  walk into even in principle.
- **One chunk per article** — an article is the citation unit. Half of GZ-1's
  articles fit in one chunk; the 84 too long to embed whole get split, and each
  piece repeats the article heading so a fragment never loses its reference.
- **Citation printed on the context block** — each block is headed `GZ-1, 65. člen
  (pridobivanje mnenj)`, so the model copies a label it can see instead of
  reconstructing an article number out of the body text.
- **Verify, don't trust** — [rag/citations.py](rag/citations.py) re-reads every
  `N. člen` in the answer and compares it against the retrieved set. The prompt states
  the contract; this enforces it.
- **Context blocks in article order** — a block that opens mid-enumeration derails
  small models; sorting by article number also reads the way an act reads.
- **`bge-m3` for embeddings** — English-centric embedders (like Chroma's default
  all-MiniLM) encode Slovenian poorly; bge-m3 is multilingual by design, which is what
  makes question 6 work.
- **Own embeddings on both `add` and `query`** — Chroma's built-in embedder is never
  used, so the same multilingual model is guaranteed on both sides of the search.
- **Cosine space** (`hnsw:space: cosine`) — the standard metric for sentence
  embeddings; Chroma's default is L2.
- **`num_gpu=0` for embeddings** — bge-m3 runs on CPU so the chat model keeps the 3 GB
  of VRAM to itself; otherwise Ollama swaps models on every turn.
- **Drop-and-rebuild ingest** — re-indexing from scratch is the simplest thing that is
  always correct for one act; no stale-chunk bookkeeping.
- **A readiness marker between ingest and API** — embedded Chroma is single-process,
  and the container now indexes in the background while the API is already serving.
  A reader that opens the database mid-rebuild holds segments the writer has already
  deleted and fails with `hnsw segment reader: Nothing found on disk`. `ingest.py`
  clears the marker when it starts and writes it when it finishes; `server.py` waits
  for it rather than retrying blindly.
- **Explicit language hint** — small models won't infer the answer language when all
  context is Slovenian; a ten-line stopword vote appends "answer in English", while
  explicitly keeping citations in the form `(65. člen)` so the guard still recognises
  them.
- **`gemma3:4b` as default chat model** — `llama3.2:3b` is faster and fits fully in
  3 GB VRAM, but misanswers Slovenian even with perfect retrieval. It remains a
  `--model` option.
- **Open WebUI talks to the pipeline, not to Ollama** — pointing the UI straight at
  Ollama would bypass retrieval entirely; `server.py` presents the whole pipeline as a
  single OpenAI-compatible model, so the browser chat and the terminal REPL are
  guaranteed to give the same answers, citation guard included.
- **Open WebUI pinned to an exact version** — the `:ollama` tag floats, so two builds
  a month apart can ship different UIs. [Dockerfile](Dockerfile) pins
  `v0.11.1-ollama` and gets bumped deliberately.

## The source

[docs/gz-1.html](docs/gz-1.html) is the Gradbeni zakon (GZ-1) as served by PISRS,
consolidated text NPB 5 — *Uradni list RS, št. 199/21, 105/22 – ZZNŠPP, 133/23,
85/24 – ZAID-A, 47/25 – odl. US in 75/25*. It parses into **160 articles**: 1 through
158, plus the inserted 57.a and 59.a. Article 146 is among them but empty — the
Constitutional Court struck it down, and it stays in the index carrying its repeal
note rather than vanishing, so a question that lands on it gets told so.

[fetch_gz1.py](fetch_gz1.py) calls the JSON endpoints the PISRS front-end uses itself.
They are not a documented public API, so it is the one file that breaks if PISRS
changes them — `docs/` stays valid meanwhile, because it is committed. Point it at
another act with `--id`, taking the id from that act's `pregledPredpisa?id=…` URL.

## Production path

What changes when this pattern grows up, one line each:

- **Vector store:** Qdrant or pgvector instead of embedded Chroma (concurrency, backups).
- **Retrieval:** hybrid search — BM25 + vector with reciprocal-rank fusion — topped by a
  cross-encoder reranker; article numbers in particular are exact-match terms that BM25
  handles and embeddings blur.
- **Grounding:** a similarity threshold at the retrieval layer, so an out-of-scope
  question returns nothing instead of the five nearest articles.
- **Citations:** span-level attribution (which *paragraph* of the article), and
  refusing to emit an answer at all when the guard fails, rather than flagging it.
- **Corpus:** the acts GZ-1 leans on — ZUreP-3, ZAID, ZUP — with cross-references
  between them resolved at ingest.
- **Freshness:** watch PISRS for a new NPB and re-index on publication.
- **Serving:** vLLM (or another batching server) instead of Ollama for throughput.
- **Quality:** a fixed question set with expected articles, scored in CI — citation
  precision is measurable in a way answer quality is not.

## Tests

```bash
pip install pytest && pytest        # 31 tests, no models needed
```

[tests/test_lawparser.py](tests/test_lawparser.py) runs against PISRS-shaped markup
with the unclosed tags reproduced faithfully — handling those *is* the parser's job.
[tests/test_citations.py](tests/test_citations.py) covers the guard: inflected
references (`57.a člena`), fabricated citations, uncited answers, refusals.
[tests/test_chunker.py](tests/test_chunker.py) covers the splitter used on over-long
articles, and [tests/test_store_readiness.py](tests/test_store_readiness.py) pins the
marker protocol that keeps readers out of a rebuild.

## License

[MIT](LICENSE) — code only. The text of the GZ-1 is a public legal act of the Republic
of Slovenia, retrieved from PISRS.
