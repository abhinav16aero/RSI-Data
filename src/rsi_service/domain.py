from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def intersects(self, other: "BBox") -> bool:
        return not (
            self.x1 <= other.x0
            or self.x0 >= other.x1
            or self.y1 <= other.y0
            or self.y0 >= other.y1
        )

    def iou(self, other: "BBox") -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        iw = max(0.0, ix1 - ix0)
        ih = max(0.0, iy1 - iy0)
        inter = iw * ih
        union = self.area + other.area - inter
        if union <= 0:
            return 0.0
        return inter / union

    @classmethod
    def from_points(cls, points: list["BBox"]) -> "BBox":
        if not points:
            return cls(0.0, 0.0, 0.0, 0.0)
        return cls(
            min(p.x0 for p in points),
            min(p.y0 for p in points),
            max(p.x1 for p in points),
            max(p.y1 for p in points),
        )


@dataclass(slots=True)
class Word:
    id: str
    page: int
    text: str
    bbox: BBox
    block_id: str | None = None
    line_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["bbox"] = asdict(self.bbox)
        return payload


@dataclass(slots=True)
class Line:
    id: str
    page: int
    bbox: BBox
    text: str
    word_ids: list[str] = field(default_factory=list)
    block_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["bbox"] = asdict(self.bbox)
        return payload


@dataclass(slots=True)
class Block:
    id: str
    page: int
    bbox: BBox
    text: str
    line_ids: list[str] = field(default_factory=list)
    flow_id: str | None = None
    column_id: int | None = None
    block_type: str = "text"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["bbox"] = asdict(self.bbox)
        return payload


@dataclass(slots=True)
class TableCell:
    id: str
    table_id: str
    page: int
    row_idx: int
    col_idx: int
    row_span: int
    col_span: int
    bbox: BBox
    text: str
    is_header: bool
    row_header: str | None = None
    col_header: str | None = None
    unit: str | None = None
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["bbox"] = asdict(self.bbox)
        return payload


@dataclass(slots=True)
class Table:
    id: str
    page: int
    bbox: BBox
    title: str | None
    cells: list[TableCell] = field(default_factory=list)
    confidence: float = 0.0
    key_pairs: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "page": self.page,
            "bbox": asdict(self.bbox),
            "title": self.title,
            "confidence": self.confidence,
            "key_pairs": self.key_pairs,
            "cells": [cell.to_dict() for cell in self.cells],
        }


@dataclass(slots=True)
class Fact:
    id: str
    metric: str
    value_raw: str
    value_num: float | None
    unit: str | None
    period: str | None
    dimensions: dict[str, str] = field(default_factory=dict)
    table_id: str | None = None
    cell_id: str | None = None
    page: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TableKeyValue:
    id: str
    table_id: str
    cell_id: str
    page: int
    row_idx: int
    col_idx: int
    row_key: str
    col_key: str
    key_pair: str
    value_raw: str
    value_num: float | None
    unit: str | None
    period: str | None
    confidence: float
    table_title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DocumentParse:
    document_id: str
    source_path: str
    page_count: int
    words: list[Word] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    table_key_values: list[TableKeyValue] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "source_path": self.source_path,
            "page_count": self.page_count,
            "words": [w.to_dict() for w in self.words],
            "lines": [l.to_dict() for l in self.lines],
            "blocks": [b.to_dict() for b in self.blocks],
            "tables": [t.to_dict() for t in self.tables],
            "table_key_values": [kv.to_dict() for kv in self.table_key_values],
            "facts": [f.to_dict() for f in self.facts],
        }
