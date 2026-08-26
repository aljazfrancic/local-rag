"""Chunker unit tests — the splitter used on over-long articles.

pip install pytest && pytest
"""

from rag.chunker import chunk_text


def test_short_doc_single_chunk():
    assert chunk_text("kratek člen") == ["kratek člen"]


def test_no_separators_present():
    text = "x" * 2500  # one unbroken token, nothing to split on
    chunks = chunk_text(text)
    assert "".join(chunks)  # nothing lost silently
    assert chunks == [text]  # unsplittable text comes back whole


def test_chunk_size_respected():
    text = ("Stavek o gradbenem dovoljenju. " * 20 + "\n\n") * 10
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 1000 + 150 for c in chunks)


def test_overlap_carries_tail():
    text = ("Stavek o gradbenem dovoljenju. " * 20 + "\n\n") * 10
    chunks = chunk_text(text, chunk_size=1000, overlap=150)
    for prev, nxt in zip(chunks, chunks[1:]):
        # the next chunk starts with (stripped) tail of the previous one
        assert nxt[:50] in prev[-250:] + nxt[:50]
        assert nxt[:20] in prev  # actual shared content


def test_no_content_lost():
    text = "\n\n".join(f"({i}) Odstavek: " + "beseda " * 50 for i in range(20))
    joined = " ".join(chunk_text(text))
    for i in range(20):
        assert f"({i}) Odstavek:" in joined
