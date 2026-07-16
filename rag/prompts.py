"""System prompt for grounded question answering (Slovenian by design)."""

SYSTEM_PROMPT = """Si asistent za vprašanja o internih dokumentih. Odgovarjaj IZKLJUČNO na podlagi
priloženega konteksta. Če odgovora v kontekstu ni, reci: "V dokumentih nisem našel
odgovora." Ne ugibaj. Pri trditvah navedi vir v obliki [n]. Odgovori v jeziku, v
katerem je zastavljeno vprašanje."""

# No trailing period: matched as a substring, since models like to append one
# (or a whole extra sentence) after the phrase.
REFUSAL = "V dokumentih nisem našel odgovora"


_EN_HINTS = {"the", "is", "are", "how", "what", "who", "when", "where", "why",
             "do", "does", "can", "for", "a", "an", "my", "i"}
_SI_HINTS = {"je", "so", "kako", "kaj", "kdo", "kdaj", "kje", "zakaj", "koliko",
             "ali", "za", "v", "na", "si", "imam", "lahko", "kateri", "moj"}


def _looks_english(question: str) -> bool:
    """Cheap stopword vote: small local models won't infer the answer language
    from the question alone when the whole context is Slovenian, so we tell
    them explicitly."""
    words = set(question.lower().replace("?", " ").split())
    return len(words & _EN_HINTS) > len(words & _SI_HINTS)


def build_user_prompt(question: str, hits: list[dict]) -> str:
    """Assemble the user message: numbered context blocks, then the question.

    Blocks are ordered by (source, chunk) — document order reads coherently,
    similarity order can start a block mid-list and derail small models.
    """
    hits = sorted(hits, key=lambda h: (h["source"], h["chunk"]))
    blocks = [
        f"[{i}] ({h['source']}, chunk {h['chunk']})\n{h['text']}"
        for i, h in enumerate(hits, 1)
    ]
    context = "\n\n".join(blocks)
    lang_note = ("\n(Vprašanje je v angleščini — odgovori v angleščini. "
                 "The question is in English — answer in English.)"
                 if _looks_english(question) else "")
    return f"Kontekst:\n{context}\n\nVprašanje: {question}{lang_note}"
