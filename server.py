"""OpenAI-compatible API over the RAG pipeline, for Open WebUI.

Exposes exactly what Open WebUI needs from an "OpenAI" backend:
GET /v1/models and POST /v1/chat/completions (streaming and not).
Retrieval runs on the last user message only — the pipeline is
single-turn by design, same as chat.py.

The citation check runs here too: the browser chat and the terminal REPL show
the same verified sources line, because they run the same code.

Usage: uvicorn server:app --port 8000
"""

import json
import os
import time
import uuid

import ollama
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from rag.citations import check, sources_line
from rag.embedder import embed_query
from rag.prompts import REFUSAL, SYSTEM_PROMPT, build_user_prompt
from rag.store import get_collection, is_ready, query

CHAT_MODEL = os.environ.get("CHAT_MODEL", "gemma3:4b")
TOP_K = int(os.environ.get("TOP_K", "5"))
ACT = os.environ.get("ACT") or None  # restrict to one act, if several are indexed
MODEL_ID = "local-rag"

# Ingest runs in the background at container start, so the first questions can
# arrive while the collection is still being rebuilt. Say so, rather than
# failing with a stack trace or answering out of an empty index.
INDEXING = ("Predpis se še indeksira — poskusi čez minuto.\n\n"
            "*The act is still being indexed — try again in a minute.*")

app = FastAPI(title=MODEL_ID)

_collection = None


def _get_collection():
    """The collection, or None while indexing is still in flight.

    Embedded Chroma is single-process, so opening the database *during* a
    rebuild leaves this process holding segments that ingest.py has already
    deleted. We wait for the readiness marker instead of retrying blindly, and
    only cache the handle once the index is complete — which is how the API
    starts answering on its own, with no restart, when indexing finishes.
    """
    global _collection
    if _collection is not None:
        return _collection
    if not is_ready():
        return None
    try:
        _collection = get_collection()
    except Exception:
        return None
    return _collection


@app.get("/v1/models")
def models() -> dict:
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}],
    }


def _last_user_message(messages: list[dict]) -> str:
    """Extract the newest user message; content may be a string or an
    OpenAI-style list of {"type": "text", ...} parts."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content
    return ""


def _sources_block(hits: list[dict], answer_text: str) -> str:
    """Verified citations, rendered as an italic footer for the chat bubble."""
    verdict = check(answer_text, [h["clen"] for h in hits], REFUSAL)
    line = sources_line(hits[0]["act_title"], hits, verdict)
    return "\n\n" + "\n".join(f"*{part}*" for part in line.split("\n"))


def _sse(content: str | None = None, finish: str | None = None) -> str:
    """One OpenAI chat.completion.chunk as a server-sent event."""
    chunk = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{
            "index": 0,
            "delta": {"content": content} if content is not None else {},
            "finish_reason": finish,
        }],
    }
    return "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    question = _last_user_message(body.get("messages", []))

    collection = _get_collection()
    if collection is None:
        return _reply(body, INDEXING)

    hits = query(collection, embed_query(question), top_k=TOP_K, act=ACT)
    if not hits:
        return _reply(body, INDEXING)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, hits)},
    ]
    options = {"num_ctx": 8192, "temperature": 0}

    if body.get("stream", False):
        def generate():
            answer_text = ""
            for part in ollama.chat(model=CHAT_MODEL, messages=messages,
                                    stream=True, options=options):
                token = part["message"]["content"]
                answer_text += token
                yield _sse(token)
            yield _sse(_sources_block(hits, answer_text))
            yield _sse(finish="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    r = ollama.chat(model=CHAT_MODEL, messages=messages, stream=False, options=options)
    answer_text = r["message"]["content"]
    return _reply(body, answer_text + _sources_block(hits, answer_text))


def _reply(body: dict, content: str):
    """A non-streaming completion, or a single-chunk stream if one was asked for."""
    if body.get("stream", False):
        def generate():
            yield _sse(content)
            yield _sse(finish="stop")
            yield "data: [DONE]\n\n"
        return StreamingResponse(generate(), media_type="text/event-stream")

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
    }
