# Everything in one image: the base bundles Ollama + Open WebUI, this layer
# adds the RAG pipeline and an OpenAI-compatible API (server.py) in front of it.
#
# Pinned rather than tracking the floating `:ollama` tag: a demo that changes
# its own UI between builds is a demo that breaks on stage. Bump deliberately.
FROM ghcr.io/open-webui/open-webui:v0.11.1-ollama

WORKDIR /app/rag
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag/ rag/
# The act is committed, so the image builds and boots without reaching PISRS;
# fetch_gz1.py rides along to refresh it (REFRESH_SOURCES=1 at run time).
COPY docs/ docs/
COPY ingest.py server.py fetch_gz1.py entrypoint.sh ./

# Open WebUI sees exactly one model: the RAG API. Raw Ollama models are hidden,
# auth is off (local single-user demo), the background "tasks" (title/tag
# generation) are disabled so they don't trigger pointless RAG queries, and the
# Arena evaluation pseudo-model and direct/external connections are off.
# ENABLE_PERSISTENT_CONFIG=false keeps this ENV block authoritative on every
# boot instead of Open WebUI freezing first-boot values into its database.
ENV OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
    OPENAI_API_KEY=local-rag \
    ENABLE_OLLAMA_API=false \
    USE_OLLAMA_DOCKER=false \
    WEBUI_AUTH=false \
    ENABLE_PERSISTENT_CONFIG=false \
    ENABLE_TITLE_GENERATION=false \
    ENABLE_TAGS_GENERATION=false \
    ENABLE_FOLLOW_UP_GENERATION=false \
    ENABLE_EVALUATION_ARENA_MODELS=false \
    ENABLE_DIRECT_CONNECTIONS=false \
    USER_PERMISSIONS_CHAT_MULTIPLE_MODELS=false

EXPOSE 8080
ENTRYPOINT ["bash", "/app/rag/entrypoint.sh"]
