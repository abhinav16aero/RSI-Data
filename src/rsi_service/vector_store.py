from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

from .domain import DocumentParse
from .normalization import clean_text


@dataclass(slots=True)
class VectorRecord:
    id: str
    source_type: str
    source_id: str
    page: int | None
    text: str
    metadata: dict
    embedding: list[float]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source_type": self.source_type,
            "source_id": self.source_id,
            "page": self.page,
            "text": self.text,
            "metadata": self.metadata,
            "embedding": self.embedding,
        }


class HashingEmbedder:
    def __init__(self, dim: int = 384) -> None:
        self.dim = max(64, dim)

    def encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = self._tokens(text)
        if not tokens:
            return vec

        for idx, tok in enumerate(tokens):
            term = tok
            if idx + 1 < len(tokens):
                term = f"{tok}_{tokens[idx + 1]}"
                self._accumulate(vec, term, weight=0.8)
            self._accumulate(vec, tok, weight=1.0)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 0.0:
            return vec
        return [v / norm for v in vec]

    def encode_many(self, texts: list[str]) -> list[list[float]]:
        return [self.encode(text) for text in texts]

    def _accumulate(self, vec: list[float], term: str, weight: float) -> None:
        digest = int(hashlib.sha1(term.encode("utf-8")).hexdigest(), 16)
        index = digest % self.dim
        sign = -1.0 if ((digest >> 7) & 1) else 1.0
        vec[index] += sign * weight

    def _tokens(self, text: str) -> list[str]:
        return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 1]


def build_vector_records(
    parse: DocumentParse,
    embedder: HashingEmbedder,
    max_chunk_chars: int = 700,
) -> list[dict]:
    records: list[VectorRecord] = []

    for block in parse.blocks:
        if block.block_type == "artifact":
            continue
        for chunk_idx, chunk_text in enumerate(_chunk_text(block.text, max_chunk_chars=max_chunk_chars)):
            if not _is_informative_text(chunk_text):
                continue
            records.append(
                _make_record(
                    parse.document_id,
                    source_type="block",
                    source_id=f"{block.id}:{chunk_idx}",
                    page=block.page,
                    text=chunk_text,
                    metadata={"block_type": block.block_type, "column_id": block.column_id},
                    embedder=embedder,
                )
            )

    for item in parse.table_key_values:
        text = (
            f"Table value. Title: {item.table_title or ''}. "
            f"Row: {item.row_key}. Column: {item.col_key}. "
            f"Value: {item.value_raw}. Unit: {item.unit or ''}. Period: {item.period or ''}."
        )
        records.append(
            _make_record(
                parse.document_id,
                source_type="table_kv",
                source_id=item.id,
                page=item.page,
                text=text,
                metadata={
                    "table_id": item.table_id,
                    "cell_id": item.cell_id,
                    "row_idx": item.row_idx,
                    "col_idx": item.col_idx,
                },
                embedder=embedder,
            )
        )

    for fact in parse.facts:
        text = (
            f"Fact. Metric: {fact.metric}. Value: {fact.value_raw}. "
            f"Unit: {fact.unit or ''}. Period: {fact.period or ''}."
        )
        records.append(
            _make_record(
                parse.document_id,
                source_type="fact",
                source_id=fact.id,
                page=fact.page,
                text=text,
                metadata={
                    "table_id": fact.table_id,
                    "cell_id": fact.cell_id,
                    "dimensions": fact.dimensions,
                },
                embedder=embedder,
            )
        )

    return [item.to_dict() for item in records]


def _make_record(
    document_id: str,
    source_type: str,
    source_id: str,
    page: int | None,
    text: str,
    metadata: dict,
    embedder: HashingEmbedder,
) -> VectorRecord:
    clean = clean_text(text)
    rec_id = _record_id(document_id, source_type, source_id, clean)
    return VectorRecord(
        id=rec_id,
        source_type=source_type,
        source_id=source_id,
        page=page,
        text=clean,
        metadata=metadata,
        embedding=embedder.encode(clean),
    )


def _record_id(document_id: str, source_type: str, source_id: str, text: str) -> str:
    payload = f"{document_id}|{source_type}|{source_id}|{text}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"vec_{digest}"


def _chunk_text(text: str, max_chunk_chars: int) -> list[str]:
    normalized = clean_text(text)
    if not normalized:
        return []
    if len(normalized) <= max_chunk_chars:
        return [normalized]

    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        if not sentence:
            continue
        piece = clean_text(sentence)
        add_len = len(piece) + (1 if current else 0)
        if current and current_len + add_len > max_chunk_chars:
            chunks.append(" ".join(current))
            current = [piece]
            current_len = len(piece)
            continue
        current.append(piece)
        current_len += add_len

    if current:
        chunks.append(" ".join(current))

    return [chunk for chunk in chunks if chunk]


def _is_informative_text(text: str) -> bool:
    value = clean_text(text)
    if len(value) < 20:
        return False
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    if len(tokens) < 4:
        return False
    alpha_tokens = [tok for tok in tokens if any(ch.isalpha() for ch in tok)]
    return len(alpha_tokens) >= 2


__all__ = ["HashingEmbedder", "build_vector_records"]
