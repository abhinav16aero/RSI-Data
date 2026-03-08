from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .config import Settings
from .storage import Storage


class VectorIndex(Protocol):
    def upsert(self, document_id: str, records: list[dict]) -> None:
        ...

    def search(self, document_id: str, query_embedding: list[float], limit: int) -> list[dict]:
        ...

    def delete(self, document_id: str) -> None:
        ...


class SQLiteVectorIndex:
    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    def upsert(self, document_id: str, records: list[dict]) -> None:
        self.storage.replace_vector_chunks(document_id, records)

    def search(self, document_id: str, query_embedding: list[float], limit: int) -> list[dict]:
        return self.storage.search_vector_chunks(document_id=document_id, query_embedding=query_embedding, limit=limit)

    def delete(self, document_id: str) -> None:
        self.storage.replace_vector_chunks(document_id=document_id, chunks=[])


class ChromaVectorIndex:
    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        try:
            import chromadb
        except Exception as exc:  # pragma: no cover - optional runtime dependency
            raise RuntimeError("chroma backend requires `chromadb` package") from exc

        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, document_id: str, records: list[dict]) -> None:
        self.delete(document_id)
        if not records:
            return

        ids: list[str] = []
        docs: list[str] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict] = []

        for record in records:
            ids.append(record["id"])
            docs.append(record.get("text", ""))
            embeddings.append(record.get("embedding", []))
            metadata = dict(record.get("metadata") or {})
            metadata.update(
                {
                    "document_id": document_id,
                    "source_type": record.get("source_type"),
                    "source_id": record.get("source_id"),
                    "page": record.get("page"),
                }
            )
            metadatas.append(_normalize_metadata(metadata))

        self.collection.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)

    def search(self, document_id: str, query_embedding: list[float], limit: int) -> list[dict]:
        result = self.collection.query(
            query_embeddings=[query_embedding],
            where={"document_id": document_id},
            n_results=limit,
            include=["distances", "documents", "metadatas"],
        )

        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]

        hits: list[dict] = []
        for idx, hit_id in enumerate(ids):
            metadata = metadatas[idx] if idx < len(metadatas) else {}
            doc = documents[idx] if idx < len(documents) else ""
            distance = float(distances[idx]) if idx < len(distances) else 1.0
            score = max(0.0, 1.0 - distance)
            hits.append(
                {
                    "id": hit_id,
                    "source_type": metadata.get("source_type"),
                    "source_id": metadata.get("source_id"),
                    "page": metadata.get("page"),
                    "text": doc,
                    "metadata": metadata,
                    "vector_score": score,
                }
            )
        return hits

    def delete(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})


def build_vector_index(settings: Settings, storage: Storage) -> VectorIndex:
    backend = (settings.vector_backend or "sqlite").strip().lower()
    if backend == "sqlite":
        return SQLiteVectorIndex(storage)
    if backend == "chroma":
        try:
            return ChromaVectorIndex(settings.chroma_dir, settings.chroma_collection)
        except Exception as exc:
            print(f"[warn] vector backend `chroma` unavailable; falling back to sqlite. reason={exc}")
            return SQLiteVectorIndex(storage)
    raise ValueError(f"Unsupported vector backend: {settings.vector_backend}")


def _normalize_metadata(metadata: dict) -> dict:
    out: dict = {}
    for key, value in metadata.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            out[key] = value
            continue
        out[key] = json.dumps(value, ensure_ascii=True)
    return out


__all__ = ["VectorIndex", "SQLiteVectorIndex", "ChromaVectorIndex", "build_vector_index"]
