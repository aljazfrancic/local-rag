"""Parser tests against PISRS-shaped markup: pip install pytest && pytest"""

from rag.lawparser import Act, Article, parse_articles, read_blocks

# PISRS never closes its paragraphs — the fixture reproduces that faithfully,
# because handling it is the parser's whole job.
ACT_HTML = """<html><body><div class="mainText">
<p class="gray textJustify opozorilo">Opozorilo: neuradno prečiščeno besedilo.
<p class="center bold uppercase naslov">GRADBENI ZAKON (GZ-1)
<p class="center bold npb">(neuradno prečiščeno besedilo št. 5)
<p class="center uppercase del">Prvi del: SPLOŠNE DOLOČBE
<p class="center uppercase poglavje">I. poglavje: Uvodne določbe
<p class="center bold clen">1. člen
<p class="center bold clen">(vsebina in uporaba zakona)
<p class="zamik textJustify odstavek">(1) Ta zakon ureja pogoje za graditev.
<p class="zamik textJustify odstavek">(2) Dolo&#269;be se ne uporabljajo za X.
<p class=" alinea_za_odstavkom">- v rudni&#353;kem prostoru,
<p class="center bold clen">2. člen
<p class="center bold clen">(namen)
<p class="zamik textJustify odstavek">(1) Namen je za&#353;&#269;ita javnega interesa.
<p class="center uppercase del">Drugi del: POSTOPKOVNE DOLOČBE
<p class="center bold clen">57.a člen
<p class="center bold clen">(prednostna obravnava)
<p class="zamik textJustify odstavek">(1) Upravni organi obravnavajo prednostno.
<p class="navezava-npb">Opomba: uporablja se od 15. 10. 2028.
<p class="center bold clen">146. člen

 (razveljavljen)
<p class="navezava-npb">Datum začetka razveljavitve: 27.06.2025
</div></body></html>"""


def articles():
    return {a.number: a for a in parse_articles(ACT_HTML)}


def test_every_article_is_found():
    assert list(articles()) == ["1", "2", "57.a", "146"]


def test_body_stops_at_the_next_article():
    first = articles()["1"]
    assert "Ta zakon ureja" in first.text
    assert "Namen je" not in first.text  # article 2 must not leak in


def test_unclosed_paragraphs_do_not_nest():
    # A DOM walk would report article 1's text as content of "Prvi del".
    parts = [text for kind, text in read_blocks(ACT_HTML) if kind == "del"]
    assert parts == ["Prvi del: SPLOŠNE DOLOČBE", "Drugi del: POSTOPKOVNE DOLOČBE"]


def test_title_is_the_second_clen_block():
    assert articles()["2"].title == "(namen)"


def test_hierarchy_carries_down_to_each_article():
    first, later = articles()["1"], articles()["57.a"]
    assert first.location == "Prvi del: SPLOŠNE DOLOČBE › I. poglavje: Uvodne določbe"
    # a new Part clears the chapter of the previous one
    assert later.location == "Drugi del: POSTOPKOVNE DOLOČBE"


def test_inserted_article_keeps_its_letter_and_takes_no_second_period():
    assert articles()["57.a"].label == "57.a člen"
    assert articles()["1"].label == "1. člen"


def test_repealed_article_survives_with_its_note():
    repealed = articles()["146"]
    assert repealed.title == "(razveljavljen)"
    assert repealed.text == ""
    assert "razveljavitve" in repealed.notes[0]


def test_npb_notes_attach_to_the_article_they_follow():
    assert articles()["57.a"].notes == ("Opomba: uporablja se od 15. 10. 2028.",)
    assert articles()["2"].notes == ()


def test_entities_are_decoded():
    assert "Določbe" in articles()["1"].text


def test_chunk_text_keeps_the_article_self_describing():
    article = articles()["1"]
    assert article.to_text().startswith("1. člen (vsebina in uporaba zakona)")


def test_citation_is_short_form():
    act = Act("Gradbeni zakon (GZ-1)", "GZ-1", "Uradni list RS, št. 199/21",
              "NPB 5", "", ())
    assert act.cite(articles()["1"]) == "GZ-1, 1. člen"
    assert act.full_citation() == ("Gradbeni zakon (GZ-1), "
                                   "Uradni list RS, št. 199/21 (NPB 5)")


def test_empty_document_yields_no_articles():
    assert parse_articles("<html><body></body></html>") == []
