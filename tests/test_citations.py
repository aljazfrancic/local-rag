"""Citation-guard tests: pip install pytest && pytest"""

from rag.citations import check, find_references, sources_line

REFUSAL = "V zakonu nisem našel odgovora"

HITS = [
    {"clen": "65", "label": "65. člen", "act_title": "Gradbeni zakon (GZ-1)"},
    {"clen": "9", "label": "9. člen", "act_title": "Gradbeni zakon (GZ-1)"},
    {"clen": "57.a", "label": "57.a člen", "act_title": "Gradbeni zakon (GZ-1)"},
]
RETRIEVED = [h["clen"] for h in HITS]


def test_finds_plain_reference():
    assert find_references("Rok je 30 dni (65. člen).") == ["65"]


def test_finds_inflected_and_inserted_forms():
    text = "Po 65. členu in prvem odstavku 57.a člena, glej tudi 9. člen."
    assert find_references(text) == ["65", "57.a", "9"]


def test_deduplicates_and_keeps_order():
    assert find_references("9. člen ... 65. člen ... 9. člen") == ["9", "65"]


def test_reference_without_a_number_is_not_a_citation():
    # "v skladu s prejšnjim členom" points somewhere, but not at a citation.
    assert find_references("v skladu s prejšnjim členom") == []


def test_answer_citing_a_retrieved_article_passes():
    verdict = check("Rok je 30 dni (65. člen).", RETRIEVED, REFUSAL)
    assert verdict.cited == ["65"] and verdict.ok
    assert not verdict.unsupported and not verdict.uncited


def test_fabricated_citation_is_flagged():
    verdict = check("Velja 30 dni (200. člen).", RETRIEVED, REFUSAL)
    assert verdict.unsupported == ["200"] and not verdict.ok
    assert "⚠" in sources_line("GZ-1", HITS, verdict)


def test_uncited_answer_is_flagged():
    verdict = check("Rok je 30 dni.", RETRIEVED, REFUSAL)
    assert verdict.uncited and not verdict.ok
    assert "odgovor jih ne navaja" in sources_line("GZ-1", HITS, verdict)


def test_refusal_needs_no_citation():
    verdict = check(f"{REFUSAL}.", RETRIEVED, REFUSAL)
    assert verdict.refused and verdict.ok and not verdict.uncited
    assert "odgovora ni v njih" in sources_line("GZ-1", HITS, verdict)


def test_sources_line_lists_only_the_cited_articles():
    verdict = check("Glej 65. člen.", RETRIEVED, REFUSAL)
    line = sources_line("Gradbeni zakon (GZ-1)", HITS, verdict)
    assert line == "Viri: 65. člen — Gradbeni zakon (GZ-1)"


def test_inspected_articles_are_sorted_numerically():
    verdict = check("Brez citata.", RETRIEVED, REFUSAL)
    line = sources_line("GZ-1", HITS, verdict)
    assert "9. člen, 57. člen" not in line          # 57.a is not 57
    assert line.index("9. člen") < line.index("57.a člen") < line.index("65. člen")
