"""Interactive RAG chat over an indexed act, with enforced article citations.

Usage: python chat.py [--model gemma3:4b] [--top-k 5] [--show-chunks]
                      [--act GZ-1] [--clen 65]
"""

import argparse

import ollama
from rich.console import Console
from rich.panel import Panel

from rag.citations import check, sources_line
from rag.embedder import embed_query
from rag.prompts import REFUSAL, SYSTEM_PROMPT, build_user_prompt
from rag.store import articles_in, get_collection, is_ready, query

console = Console()


def answer(question: str, collection, args: argparse.Namespace) -> None:
    """One RAG turn: embed → retrieve articles → prompt → stream → verify citations."""
    hits = query(collection, embed_query(question), top_k=args.top_k,
                 act=args.act, clen=args.clen)
    if not hits:
        console.print("[yellow]ni zadetkov[/] — je indeks zgrajen? (python ingest.py docs/)")
        return

    if args.show_chunks:
        for i, hit in enumerate(sorted(hits, key=lambda h: h["distance"]), 1):
            console.print(Panel(hit["text"],
                                title=f"[{i}] {hit['citation']} {hit['title']} "
                                      f"· distance {hit['distance']:.3f}"))

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, hits)},
    ]
    answer_text = ""
    for part in ollama.chat(model=args.model, messages=messages, stream=True,
                            options={"num_ctx": 8192, "temperature": 0}):
        answer_text += part["message"]["content"]
        print(part["message"]["content"], end="", flush=True)
    print()

    # The prompt asks for a citation on every claim; this is where we find out
    # whether it got one, and whether the cited article was ever retrieved.
    verdict = check(answer_text, [h["clen"] for h in hits], REFUSAL)
    style = "dim" if verdict.ok else "yellow"
    console.print(f"[{style}]{sources_line(hits[0]['act_title'], hits, verdict)}[/]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vprašanja o predpisu z obveznim citatom člena (enokrožni RAG).")
    parser.add_argument("--model", default="gemma3:4b", help="Ollama chat model")
    parser.add_argument("--top-k", type=int, default=5, help="number of articles to retrieve")
    parser.add_argument("--show-chunks", action="store_true",
                        help="print retrieved articles and cosine distances before answering")
    parser.add_argument("--act", help="restrict retrieval to one act (e.g. GZ-1)")
    parser.add_argument("--clen", help="restrict retrieval to a single article (e.g. 65)")
    args = parser.parse_args()

    # is_ready() guards against opening the database mid-rebuild, which
    # embedded Chroma cannot survive (see rag/store.py).
    indexed = 0
    if is_ready():
        try:
            collection = get_collection()
            indexed = articles_in(collection)
        except Exception:
            indexed = 0
    if not indexed:
        console.print("[red]Indeks je prazen.[/] Zaženi najprej "
                      "[bold]python fetch_gz1.py[/] in [bold]python ingest.py docs/[/].")
        return

    console.print(f"[bold]Local RAG[/] — {indexed} členov v indeksu. "
                  "Vprašaj karkoli o predpisu (Ctrl+D za izhod)\n")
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
