"""The reader/writer handshake around a rebuild: pip install pytest && pytest

Embedded Chroma is single-process. If a reader opens the database while
ingest.py is dropping and recreating the collection, it ends up holding
segments that no longer exist and fails with an opaque internal error. These
tests pin the marker protocol that keeps readers out of that window.
"""

import pytest

from rag import store


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "chroma_db"))
    return tmp_path


def test_not_ready_before_any_ingest(db):
    assert not store.is_ready()


def test_rebuild_clears_readiness(db):
    store.rebuild_collection()
    store.mark_ready()
    assert store.is_ready()

    store.rebuild_collection()  # a second ingest starts
    assert not store.is_ready()  # readers must stay out again


def test_ready_only_after_the_ingest_completes(db):
    store.rebuild_collection()
    assert not store.is_ready()  # collection exists but holds no chunks
    store.mark_ready()
    assert store.is_ready()


def test_marker_lives_inside_the_database_directory(db):
    store.rebuild_collection()
    store.mark_ready()
    assert (db / "chroma_db" / store.READY_MARKER).exists()
