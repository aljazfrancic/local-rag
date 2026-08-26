#!/usr/bin/env bash
# Single-container startup: Ollama → models → ingest → RAG API → Open WebUI.
set -e

export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
ollama serve &

echo "waiting for ollama..."
until ollama ls >/dev/null 2>&1; do sleep 1; done

# Pull only what's missing so restarts with a mounted /root/.ollama work offline.
for model in bge-m3 "${CHAT_MODEL:-gemma3:4b}"; do
    ollama show "$model" >/dev/null 2>&1 || ollama pull "$model"
done

cd /app/rag

# The committed copy of the act is what gets indexed, so a boot needs no
# network. Set REFRESH_SOURCES=1 to pull the current consolidated text from
# PISRS first — worth doing after an amendment is published.
if [ "${REFRESH_SOURCES:-0}" = "1" ]; then
    python fetch_gz1.py --out docs/ || echo "warning: PISRS refresh failed, using committed copy"
fi

# Indexing runs in the background: on CPU it takes minutes for an act the size
# of GZ-1, and blocking on it would leave port 3000 dead — which looks like a
# crashed container rather than a busy one. The API answers "still indexing"
# until the collection is populated.
python ingest.py docs/ &   # drop-and-rebuild on every start, same as the CLI flow

# RAG API on localhost only — Open WebUI reaches it inside the container.
uvicorn server:app --host 127.0.0.1 --port 8000 &

cd /app/backend
exec bash start.sh
