"""OpenAI-compatible API over the RAG pipeline, for Open WebUI.

Exposes exactly what Open WebUI needs from an "OpenAI" backend:
GET /v1/models and POST /v1/chat/completions (streaming and not).
Retrieval runs on the last user message only — the pipeline is
single-turn by design, same as chat.py.

Usage: uvicorn server:app --port 8000
"""

import json
import os
import time
import uuid

import ollama
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from rag.embedder import embed_query
from rag.prompts import REFUSAL, SYSTEM_PROMPT, build_user_prompt
from rag.store import get_collection, query

CHAT_MODEL = os.environ.get("CHAT_MODEL", "gemma3:4b")
TOP_K = int(os.environ.get("TOP_K", "4"))
MODEL_ID = "local-rag"

app = FastAPI(title=MODEL_ID)

_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        _collection = get_collection()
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


def _sources_line(hits: list[dict], answer_text: str) -> str:
    # Same refusal-aware labeling as chat.py: proximity is not relevance.
    sources = sorted({h["source"] for h in hits})
    label = "Pregledani viri (odgovora ni v njih):" if REFUSAL in answer_text else "Viri:"
    return f"\n\n*{label} {', '.join(sources)}*"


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

    hits = query(_get_collection(), embed_query(question), top_k=TOP_K)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, hits)},
    ]
    options = {"num_ctx": 4096, "temperature": 0}

    if body.get("stream", False):
        def generate():
            answer_text = ""
            for part in ollama.chat(model=CHAT_MODEL, messages=messages,
                                    stream=True, options=options):
                token = part["message"]["content"]
                answer_text += token
                yield _sse(token)
            yield _sse(_sources_line(hits, answer_text))
            yield _sse(finish="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    r = ollama.chat(model=CHAT_MODEL, messages=messages, stream=False, options=options)
    answer_text = r["message"]["content"]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant",
                        "content": answer_text + _sources_line(hits, answer_text)},
            "finish_reason": "stop",
        }],
    }
