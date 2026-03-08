from pathlib import Path

from rsi_service.storage import Storage
from rsi_service.vector_store import HashingEmbedder


def test_vector_chunk_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "vec.db"
    storage = Storage(db_path)
    storage.create_schema()
    embedder = HashingEmbedder(dim=128)

    storage.replace_vector_chunks(
        "doc_1",
        [
            {
                "id": "vec_1",
                "source_type": "block",
                "source_id": "b1",
                "page": 1,
                "text": "Passenger earnings in 2023-24 were high.",
                "metadata": {"kind": "text"},
                "embedding": embedder.encode("Passenger earnings in 2023-24 were high."),
            },
            {
                "id": "vec_2",
                "source_type": "block",
                "source_id": "b2",
                "page": 1,
                "text": "Track length increased by 12 km.",
                "metadata": {"kind": "text"},
                "embedding": embedder.encode("Track length increased by 12 km."),
            },
        ],
    )

    hits = storage.search_vector_chunks("doc_1", embedder.encode("passenger earnings"), limit=1)
    assert len(hits) == 1
    assert hits[0]["id"] == "vec_1"

    stats = storage.get_document_stats("doc_1")
    assert stats["vector_chunks"] == 2
