from pathlib import Path

from rsi_service.config import Settings
from rsi_service.storage import Storage
from rsi_service.vector_index import SQLiteVectorIndex, build_vector_index
from rsi_service.vector_store import HashingEmbedder


def test_build_sqlite_vector_index(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "db.sqlite", vector_backend="sqlite")
    storage = Storage(settings.db_path)
    storage.create_schema()

    index = build_vector_index(settings, storage)
    assert isinstance(index, SQLiteVectorIndex)


def test_sqlite_vector_index_roundtrip(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "db.sqlite", vector_backend="sqlite")
    storage = Storage(settings.db_path)
    storage.create_schema()
    embedder = HashingEmbedder(dim=128)
    index = build_vector_index(settings, storage)

    rows = [
        {
            "id": "vec_a",
            "source_type": "block",
            "source_id": "b1",
            "page": 1,
            "text": "Passenger earnings were 70000 crore.",
            "metadata": {"kind": "text"},
            "embedding": embedder.encode("Passenger earnings were 70000 crore."),
        },
        {
            "id": "vec_b",
            "source_type": "block",
            "source_id": "b2",
            "page": 2,
            "text": "Track length grew by 12 km.",
            "metadata": {"kind": "text"},
            "embedding": embedder.encode("Track length grew by 12 km."),
        },
    ]
    index.upsert("doc_x", rows)
    hits = index.search("doc_x", embedder.encode("passenger earnings"), limit=1)
    assert hits
    assert hits[0]["id"] == "vec_a"
