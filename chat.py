"""Interactive RAG chat over the ingested documents.

Usage: python chat.py [--model gemma3:4b] [--top-k 4] [--show-chunks] [--source FILE]
"""

import argparse

import ollama
from rich.console import Console
from rich.panel import Panel

from rag.embedder import embed_query
from rag.prompts import REFUSAL, SYSTEM_PROMPT, build_user_prompt
from rag.store import get_collection, query

console = Console()


def answer(question: str, collection, args: argparse.Namespace) -> None:
    """One RAG turn: embed → retrieve → prompt → stream answer → cite sources."""
    hits = query(collection, embed_query(question), top_k=args.top_k, source=args.source)

    if args.show_chunks:
        for i, h in enumerate(hits, 1):
            console.print(Panel(h["text"], title=f"[{i}] {h['source']} · chunk {h['chunk']} "
                                                 f"· distance {h['distance']:.3f}"))

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, hits)},
    ]
    answer_text = ""
    for part in ollama.chat(model=args.model, messages=messages, stream=True,
                            options={"num_ctx": 4096, "temperature": 0}):
        answer_text += part["message"]["content"]
        print(part["message"]["content"], end="", flush=True)
    print()

    # Retrieval always returns the top-k nearest chunks — proximity, not relevance.
    # When the model refuses, an unqualified "Viri:" would imply the answer came
    # from those files; label them as inspected-but-unhelpful instead.
    sources = sorted({h["source"] for h in hits})
    label = "Pregledani viri (odgovora ni v njih):" if REFUSAL in answer_text else "Viri:"
    console.print(f"[dim]{label} {', '.join(sources)}[/]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your local documents (single-turn RAG).")
    parser.add_argument("--model", default="gemma3:4b", help="Ollama chat model")
    parser.add_argument("--top-k", type=int, default=4, help="number of chunks to retrieve")
    parser.add_argument("--show-chunks", action="store_true",
                        help="print retrieved chunks and cosine distances before answering")
    parser.add_argument("--source", help="restrict retrieval to a single source file")
    args = parser.parse_args()

    collection = get_collection()
    console.print("[bold]Local RAG chat[/] — vprašaj karkoli o dokumentih (Ctrl+D za izhod)\n")
    while True:
        try:
            question = console.input("[bold cyan]> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nadijo!")
            break
        if question:
            answer(question, collection, args)


if __name__ == "__main__":
    main()
