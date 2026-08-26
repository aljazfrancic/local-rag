"""Prompt assembly for citation-bound answers over an act.

Every context block is headed by the citation the answer is expected to reuse
verbatim, so the model copies a label it can see rather than reconstructing an
article number from the body text. Whether it complied is checked afterwards in
rag/citations.py — the prompt states the contract, it does not enforce it.
"""

SYSTEM_PROMPT = """Si pravni asistent za slovenske predpise. Odgovarjaš IZKLJUČNO na podlagi
priloženih členov, ki so v kontekstu oštevilčeni in opremljeni s citatom.

PRAVILA:
1. Za vsako trditev navedi člen v oklepaju, npr. "(65. člen)". Trditev brez
   navedbe člena ni dovoljena.
2. Navajaj samo številke členov, ki so v priloženem kontekstu. Členov, ki jih
   v kontekstu ni, ne omenjaj.
3. Če odgovora v priloženih členih ni, odgovori točno: "V zakonu nisem našel
   odgovora." in ne navajaj nobenega člena. Ne ugibaj in ne sklepaj po analogiji.
4. Povzemi, kar člen določa; ne dodajaj pravnih nasvetov ali razlag iz drugih virov.
5. Odgovori v jeziku, v katerem je zastavljeno vprašanje."""

# No trailing period: matched as a substring, since models like to append one
# (or a whole extra sentence) after the phrase.
REFUSAL = "V zakonu nisem našel odgovora"


_EN_HINTS = {"the", "is", "are", "how", "what", "who", "when", "where", "why",
             "do", "does", "can", "for", "a", "an", "my", "i", "must", "long",
             "which", "need", "article"}
_SI_HINTS = {"je", "so", "kako", "kaj", "kdo", "kdaj", "kje", "zakaj", "koliko",
             "ali", "za", "v", "na", "si", "imam", "lahko", "kateri", "moj",
             "mora", "treba", "člen", "člena", "dovoljenje"}


def _looks_english(question: str) -> bool:
    """Cheap stopword vote: small local models won't infer the answer language
    from the question alone when the whole context is Slovenian, so we tell
    them explicitly."""
    words = set(question.lower().replace("?", " ").split())
    return len(words & _EN_HINTS) > len(words & _SI_HINTS)


def build_user_prompt(question: str, hits: list[dict]) -> str:
    """Assemble the user message: cited context blocks, then the question.

    Blocks are ordered by article number rather than by similarity — an act
    reads in its own order, and a block that opens mid-enumeration derails
    small models. The `[n]` index is only a handle for the reader; the citation
    the model must copy is the article label next to it.
    """
    hits = sorted(hits, key=_article_order)
    blocks = []
    for i, hit in enumerate(hits, 1):
        header = f"[{i}] {hit['citation']} {hit['title']}".rstrip()
        blocks.append(f"{header}\n{hit['location']}\n{hit['text']}")

    # The citation form stays Slovenian even in an English answer: "65. člen"
    # is the label printed on the block, and the one citations.py looks for.
    lang_note = ("\n(Vprašanje je v angleščini — odgovori v angleščini, člene pa "
                 "navajaj v izvirni obliki, npr. \"(65. člen)\". The question is in "
                 "English — answer in English, but keep article citations as "
                 "\"(65. člen)\".)"
                 if _looks_english(question) else "")
    return ("Priloženi členi:\n\n" + "\n\n".join(blocks) +
            f"\n\nVprašanje: {question}{lang_note}")


def _article_order(hit: dict) -> tuple[int, str, int]:
    """Numeric article order, then chunk order inside a long article."""
    number = hit["clen"]
    digits = "".join(c for c in number.split(".")[0] if c.isdigit())
    return (int(digits or 0), number, hit.get("part", 0))
