from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from sqlalchemy import (
    JSON,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

from .domain import DocumentParse


class Base(DeclarativeBase):
    pass


class DocumentORM(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source_path: Mapped[str] = mapped_column(Text)
    page_count: Mapped[int] = mapped_column(Integer)

    blocks: Mapped[list["BlockORM"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    tables: Mapped[list["TableORM"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    facts: Mapped[list["FactORM"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class BlockORM(Base):
    __tablename__ = "blocks"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    page: Mapped[int] = mapped_column(Integer, index=True)
    block_type: Mapped[str] = mapped_column(String(32), default="text", index=True)
    text: Mapped[str] = mapped_column(Text)
    bbox: Mapped[dict] = mapped_column(JSON)

    document: Mapped[DocumentORM] = relationship(back_populates="blocks")


class TableORM(Base):
    __tablename__ = "tables"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    page: Mapped[int] = mapped_column(Integer, index=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    bbox: Mapped[dict] = mapped_column(JSON)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)

    document: Mapped[DocumentORM] = relationship(back_populates="tables")
    cells: Mapped[list["CellORM"]] = relationship(back_populates="table", cascade="all, delete-orphan")


class CellORM(Base):
    __tablename__ = "cells"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    table_id: Mapped[str] = mapped_column(ForeignKey("tables.id", ondelete="CASCADE"), index=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    page: Mapped[int] = mapped_column(Integer, index=True)
    row_idx: Mapped[int] = mapped_column(Integer, index=True)
    col_idx: Mapped[int] = mapped_column(Integer, index=True)
    row_span: Mapped[int] = mapped_column(Integer, default=1)
    col_span: Mapped[int] = mapped_column(Integer, default=1)
    text: Mapped[str] = mapped_column(Text)
    is_header: Mapped[int] = mapped_column(Integer, default=0)
    row_header: Mapped[str | None] = mapped_column(Text, nullable=True)
    col_header: Mapped[str | None] = mapped_column(Text, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    bbox: Mapped[dict] = mapped_column(JSON)

    table: Mapped[TableORM] = relationship(back_populates="cells")


class FactORM(Base):
    __tablename__ = "facts"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    metric: Mapped[str] = mapped_column(Text, index=True)
    value_raw: Mapped[str] = mapped_column(String(128))
    value_num: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    unit: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    period: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    dimensions: Mapped[dict] = mapped_column(JSON, default=dict)
    table_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    cell_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)

    document: Mapped[DocumentORM] = relationship(back_populates="facts")


class TableKeyValueORM(Base):
    __tablename__ = "table_key_values"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    table_id: Mapped[str] = mapped_column(ForeignKey("tables.id", ondelete="CASCADE"), index=True)
    cell_id: Mapped[str] = mapped_column(ForeignKey("cells.id", ondelete="CASCADE"), index=True)
    page: Mapped[int] = mapped_column(Integer, index=True)
    row_idx: Mapped[int] = mapped_column(Integer, index=True)
    col_idx: Mapped[int] = mapped_column(Integer, index=True)
    row_key: Mapped[str] = mapped_column(Text, index=True)
    col_key: Mapped[str] = mapped_column(Text, index=True)
    key_pair: Mapped[str] = mapped_column(Text, index=True)
    value_raw: Mapped[str] = mapped_column(Text)
    value_num: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    unit: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    period: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    table_title: Mapped[str | None] = mapped_column(Text, nullable=True)


class GraphNodeORM(Base):
    __tablename__ = "graph_nodes"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    node_type: Mapped[str] = mapped_column(String(32), index=True)
    label: Mapped[str] = mapped_column(Text, index=True)
    properties: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class GraphEdgeORM(Base):
    __tablename__ = "graph_edges"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    source_type: Mapped[str] = mapped_column(String(32), index=True)
    source_id: Mapped[str] = mapped_column(String(128), index=True)
    relation: Mapped[str] = mapped_column(String(64), index=True)
    target_type: Mapped[str] = mapped_column(String(32), index=True)
    target_id: Mapped[str] = mapped_column(String(128), index=True)
    properties: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class VectorChunkORM(Base):
    __tablename__ = "vector_chunks"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    source_type: Mapped[str] = mapped_column(String(32), index=True)
    source_id: Mapped[str] = mapped_column(String(128), index=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    text: Mapped[str] = mapped_column(Text)
    meta_json: Mapped[dict | None] = mapped_column("metadata", JSON, nullable=True)
    embedding: Mapped[list[float]] = mapped_column(JSON)


class Storage:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            f"sqlite:///{self.db_path}",
            future=True,
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )
        self.session_factory = sessionmaker(bind=self.engine, autoflush=False, autocommit=False, future=True)
        # Prime and keep a stable sqlite handle for long extraction jobs.
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS block_fts "
                    "USING fts5(document_id, block_id, text, tokenize='porter');"
                )
            )

    def session(self) -> Session:
        return self.session_factory()

    def replace_document(self, parse: DocumentParse, delete_existing: bool = True) -> None:
        with self.session() as sess:
            if delete_existing:
                self._delete_existing(sess, parse.document_id)
            inserted_node_ids: set[str] = set()

            def add_graph_node(node: GraphNodeORM) -> None:
                if node.id in inserted_node_ids:
                    return
                inserted_node_ids.add(node.id)
                sess.add(node)

            def add_graph_edge(
                source_type: str,
                source_id: str,
                relation: str,
                target_type: str,
                target_id: str,
                properties: dict | None,
            ) -> None:
                edge_id = self._graph_edge_id(
                    parse.document_id,
                    source_type,
                    source_id,
                    relation,
                    target_type,
                    target_id,
                    properties,
                )
                sess.add(
                    GraphEdgeORM(
                        id=edge_id,
                        document_id=parse.document_id,
                        source_type=source_type,
                        source_id=source_id,
                        relation=relation,
                        target_type=target_type,
                        target_id=target_id,
                        properties=properties,
                    )
                )

            sess.add(
                DocumentORM(
                    id=parse.document_id,
                    source_path=parse.source_path,
                    page_count=parse.page_count,
                )
            )
            add_graph_node(
                GraphNodeORM(
                    id=f"doc::{parse.document_id}",
                    document_id=parse.document_id,
                    node_type="document",
                    label=parse.document_id,
                    properties={"source_path": parse.source_path, "page_count": parse.page_count},
                ),
            )

            for block in parse.blocks:
                sess.add(
                    BlockORM(
                        id=block.id,
                        document_id=parse.document_id,
                        page=block.page,
                        block_type=block.block_type,
                        text=block.text,
                        bbox=block.to_dict()["bbox"],
                    )
                )
                block_node_id = f"block::{block.id}"
                add_graph_node(
                    GraphNodeORM(
                        id=block_node_id,
                        document_id=parse.document_id,
                        node_type="block",
                        label=block.text[:320],
                        properties={
                            "page": block.page,
                            "block_type": block.block_type,
                            "column_id": block.column_id,
                        },
                    )
                )
                add_graph_edge(
                    source_type="document",
                    source_id=f"doc::{parse.document_id}",
                    relation="CONTAINS",
                    target_type="block",
                    target_id=block_node_id,
                    properties={"page": block.page},
                )

            last_block_by_page: dict[int, str] = {}
            for block in parse.blocks:
                block_node_id = f"block::{block.id}"
                prev_block_id = last_block_by_page.get(block.page)
                if prev_block_id and prev_block_id != block_node_id:
                    add_graph_edge(
                        source_type="block",
                        source_id=prev_block_id,
                        relation="NEXT",
                        target_type="block",
                        target_id=block_node_id,
                        properties={"page": block.page},
                    )
                last_block_by_page[block.page] = block_node_id

            for table in parse.tables:
                sess.add(
                    TableORM(
                        id=table.id,
                        document_id=parse.document_id,
                        page=table.page,
                        title=table.title,
                        bbox=table.to_dict()["bbox"],
                        confidence=table.confidence,
                    )
                )
                table_node_id = f"table::{table.id}"
                add_graph_node(
                    GraphNodeORM(
                        id=table_node_id,
                        document_id=parse.document_id,
                        node_type="table",
                        label=table.title or table.id,
                        properties={"page": table.page, "confidence": table.confidence},
                    ),
                )
                add_graph_edge(
                    source_type="document",
                    source_id=f"doc::{parse.document_id}",
                    relation="CONTAINS",
                    target_type="table",
                    target_id=table_node_id,
                    properties=None,
                )
                for cell in table.cells:
                    sess.add(
                        CellORM(
                            id=cell.id,
                            table_id=table.id,
                            document_id=parse.document_id,
                            page=cell.page,
                            row_idx=cell.row_idx,
                            col_idx=cell.col_idx,
                            row_span=cell.row_span,
                            col_span=cell.col_span,
                            text=cell.text,
                            is_header=1 if cell.is_header else 0,
                            row_header=cell.row_header,
                            col_header=cell.col_header,
                            unit=cell.unit,
                            confidence=cell.confidence,
                            bbox=cell.to_dict()["bbox"],
                        )
                    )
                    cell_node_id = f"cell::{cell.id}"
                    add_graph_node(
                        GraphNodeORM(
                            id=cell_node_id,
                            document_id=parse.document_id,
                            node_type="cell",
                            label=cell.text,
                            properties={
                                "row": cell.row_idx,
                                "col": cell.col_idx,
                                "row_header": cell.row_header,
                                "col_header": cell.col_header,
                                "unit": cell.unit,
                                "page": cell.page,
                            },
                        ),
                    )
                    add_graph_edge(
                        source_type="table",
                        source_id=table_node_id,
                        relation="HAS_CELL",
                        target_type="cell",
                        target_id=cell_node_id,
                        properties={"row": cell.row_idx, "col": cell.col_idx},
                    )

            for fact in parse.facts:
                sess.add(
                    FactORM(
                        id=fact.id,
                        document_id=parse.document_id,
                        page=fact.page,
                        metric=fact.metric,
                        value_raw=fact.value_raw,
                        value_num=fact.value_num,
                        unit=fact.unit,
                        period=fact.period,
                        dimensions=fact.dimensions,
                        table_id=fact.table_id,
                        cell_id=fact.cell_id,
                    )
                )
                fact_node_id = f"fact::{fact.id}"
                add_graph_node(
                    GraphNodeORM(
                        id=fact_node_id,
                        document_id=parse.document_id,
                        node_type="fact",
                        label=fact.metric,
                        properties={
                            "value_raw": fact.value_raw,
                            "value_num": fact.value_num,
                            "unit": fact.unit,
                            "period": fact.period,
                            "page": fact.page,
                        },
                    ),
                )
                add_graph_edge(
                    source_type="table",
                    source_id=f"table::{fact.table_id}" if fact.table_id else f"doc::{parse.document_id}",
                    relation="HAS_FACT",
                    target_type="fact",
                    target_id=fact_node_id,
                    properties=None,
                )

                metric_node_id = self._graph_node_id(parse.document_id, "metric", fact.metric)
                add_graph_node(
                    GraphNodeORM(
                        id=metric_node_id,
                        document_id=parse.document_id,
                        node_type="metric",
                        label=fact.metric,
                        properties=None,
                    ),
                )
                add_graph_edge(
                    source_type="fact",
                    source_id=fact_node_id,
                    relation="HAS_METRIC",
                    target_type="metric",
                    target_id=metric_node_id,
                    properties=None,
                )

                if fact.period:
                    period_node_id = self._graph_node_id(parse.document_id, "period", fact.period)
                    add_graph_node(
                        GraphNodeORM(
                            id=period_node_id,
                            document_id=parse.document_id,
                            node_type="period",
                            label=fact.period,
                            properties=None,
                        ),
                    )
                    add_graph_edge(
                        source_type="fact",
                        source_id=fact_node_id,
                        relation="HAS_PERIOD",
                        target_type="period",
                        target_id=period_node_id,
                        properties=None,
                    )

                if fact.unit:
                    unit_node_id = self._graph_node_id(parse.document_id, "unit", fact.unit)
                    add_graph_node(
                        GraphNodeORM(
                            id=unit_node_id,
                            document_id=parse.document_id,
                            node_type="unit",
                            label=fact.unit,
                            properties=None,
                        ),
                    )
                    add_graph_edge(
                        source_type="fact",
                        source_id=fact_node_id,
                        relation="HAS_UNIT",
                        target_type="unit",
                        target_id=unit_node_id,
                        properties=None,
                    )
                if fact.cell_id:
                    add_graph_edge(
                        source_type="fact",
                        source_id=fact_node_id,
                        relation="DERIVED_FROM",
                        target_type="cell",
                        target_id=f"cell::{fact.cell_id}",
                        properties=None,
                    )

            for item in parse.table_key_values:
                sess.add(
                    TableKeyValueORM(
                        id=item.id,
                        document_id=parse.document_id,
                        table_id=item.table_id,
                        cell_id=item.cell_id,
                        page=item.page,
                        row_idx=item.row_idx,
                        col_idx=item.col_idx,
                        row_key=item.row_key,
                        col_key=item.col_key,
                        key_pair=item.key_pair,
                        value_raw=item.value_raw,
                        value_num=item.value_num,
                        unit=item.unit,
                        period=item.period,
                        confidence=item.confidence,
                        table_title=item.table_title,
                    )
                )
                kv_node_id = f"table_kv::{item.id}"
                add_graph_node(
                    GraphNodeORM(
                        id=kv_node_id,
                        document_id=parse.document_id,
                        node_type="table_kv",
                        label=item.key_pair,
                        properties={
                            "value_raw": item.value_raw,
                            "value_num": item.value_num,
                            "row_key": item.row_key,
                            "col_key": item.col_key,
                            "unit": item.unit,
                            "period": item.period,
                            "table_title": item.table_title,
                        },
                    ),
                )
                add_graph_edge(
                    source_type="table",
                    source_id=f"table::{item.table_id}",
                    relation="HAS_KEY_VALUE",
                    target_type="table_kv",
                    target_id=kv_node_id,
                    properties={"row": item.row_idx, "col": item.col_idx},
                )
                add_graph_edge(
                    source_type="table_kv",
                    source_id=kv_node_id,
                    relation="DERIVED_FROM",
                    target_type="cell",
                    target_id=f"cell::{item.cell_id}",
                    properties=None,
                )

            sess.execute(text("DELETE FROM block_fts WHERE document_id = :doc_id"), {"doc_id": parse.document_id})
            for block in parse.blocks:
                sess.execute(
                    text("INSERT INTO block_fts(document_id, block_id, text) VALUES (:doc_id, :bid, :txt)"),
                    {"doc_id": parse.document_id, "bid": block.id, "txt": block.text},
                )

            sess.commit()

    def purge_document(self, document_id: str) -> None:
        with self.session() as sess:
            self._delete_existing(sess, document_id)
            sess.commit()

    def _delete_existing(self, sess: Session, document_id: str) -> None:
        sess.execute(text("DELETE FROM vector_chunks WHERE document_id = :doc_id"), {"doc_id": document_id})
        sess.execute(text("DELETE FROM graph_edges WHERE document_id = :doc_id"), {"doc_id": document_id})
        sess.execute(text("DELETE FROM graph_nodes WHERE document_id = :doc_id"), {"doc_id": document_id})
        try:
            sess.execute(text("DELETE FROM block_fts WHERE document_id = :doc_id"), {"doc_id": document_id})
        except OperationalError:
            # If FTS shadow files are transiently unhealthy, recreate index and continue.
            sess.execute(text("DROP TABLE IF EXISTS block_fts"))
            sess.execute(
                text(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS block_fts "
                    "USING fts5(document_id, block_id, text, tokenize='porter');"
                )
            )
        sess.execute(text("DELETE FROM table_key_values WHERE document_id = :doc_id"), {"doc_id": document_id})
        sess.execute(text("DELETE FROM cells WHERE document_id = :doc_id"), {"doc_id": document_id})
        sess.execute(text("DELETE FROM tables WHERE document_id = :doc_id"), {"doc_id": document_id})
        sess.execute(text("DELETE FROM facts WHERE document_id = :doc_id"), {"doc_id": document_id})
        sess.execute(text("DELETE FROM blocks WHERE document_id = :doc_id"), {"doc_id": document_id})
        sess.execute(text("DELETE FROM documents WHERE id = :doc_id"), {"doc_id": document_id})

    def _graph_node_id(self, document_id: str, node_type: str, label: str) -> str:
        digest = hashlib.sha1(f"{document_id}|{node_type}|{label}".encode("utf-8")).hexdigest()[:16]
        return f"{node_type}::{digest}"

    def _graph_edge_id(
        self,
        document_id: str,
        source_type: str,
        source_id: str,
        relation: str,
        target_type: str,
        target_id: str,
        properties: dict | None,
    ) -> str:
        props = "" if not properties else json.dumps(properties, sort_keys=True)
        payload = "|".join([document_id, source_type, source_id, relation, target_type, target_id, props])
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
        return f"edge::{digest}"

    def search_blocks(self, document_id: str, query: str, limit: int = 10) -> list[dict]:
        with self.session() as sess:
            rows = sess.execute(
                text(
                    "SELECT b.id, b.page, b.text, bm25(block_fts) AS score "
                    "FROM block_fts "
                    "JOIN blocks b ON b.id = block_fts.block_id "
                    "WHERE block_fts.document_id = :doc_id AND block_fts.text MATCH :q "
                    "ORDER BY score LIMIT :lim"
                ),
                {"doc_id": document_id, "q": query, "lim": limit},
            ).mappings()
            return [dict(row) for row in rows]

    def get_structured_facts(self, document_id: str, metric_like: str | None, period: str | None, limit: int = 10) -> list[dict]:
        clauses = ["document_id = :doc_id"]
        params: dict[str, str | int] = {"doc_id": document_id, "lim": limit}

        if metric_like:
            clauses.append("metric LIKE :metric")
            params["metric"] = f"%{metric_like}%"
        if period:
            clauses.append("period = :period")
            params["period"] = period

        where_sql = " AND ".join(clauses)
        sql = (
            "SELECT id, page, metric, value_raw, value_num, unit, period, dimensions, table_id, cell_id "
            f"FROM facts WHERE {where_sql} ORDER BY page, metric LIMIT :lim"
        )

        with self.session() as sess:
            rows = sess.execute(text(sql), params).mappings()
            result = []
            for row in rows:
                payload = dict(row)
                dimensions = payload.get("dimensions")
                if isinstance(dimensions, str):
                    try:
                        payload["dimensions"] = json.loads(dimensions)
                    except json.JSONDecodeError:
                        payload["dimensions"] = {"raw": dimensions}
                result.append(payload)
            return result

    def get_graph_facts(self, document_id: str, metric_like: str | None, period: str | None, limit: int = 10) -> list[dict]:
        params: dict[str, object] = {"doc_id": document_id, "lim": limit}
        metric_clause = ""
        period_clause = ""
        metric_where = ""
        period_where = ""

        if metric_like:
            metric_clause = "AND lower(m.label) LIKE lower(:metric)"
            params["metric"] = f"%{metric_like}%"
            metric_where = "AND m.id IS NOT NULL"
        if period:
            period_clause = "AND p.label = :period"
            params["period"] = period
            period_where = "AND p.id IS NOT NULL"

        sql = f"""
            SELECT
                f.id,
                f.page,
                f.metric,
                f.value_raw,
                f.value_num,
                f.unit,
                f.period,
                f.dimensions,
                f.table_id,
                f.cell_id,
                (
                    CASE WHEN m.id IS NOT NULL THEN 2 ELSE 0 END +
                    CASE WHEN p.id IS NOT NULL THEN 2 ELSE 0 END +
                    CASE WHEN u.id IS NOT NULL THEN 1 ELSE 0 END
                ) AS graph_score
            FROM facts f
            LEFT JOIN graph_edges em
                ON em.document_id = f.document_id
                AND em.source_type = 'fact'
                AND em.source_id = 'fact::' || f.id
                AND em.relation = 'HAS_METRIC'
            LEFT JOIN graph_nodes m
                ON m.id = em.target_id
                AND m.node_type = 'metric'
                {metric_clause}
            LEFT JOIN graph_edges ep
                ON ep.document_id = f.document_id
                AND ep.source_type = 'fact'
                AND ep.source_id = 'fact::' || f.id
                AND ep.relation = 'HAS_PERIOD'
            LEFT JOIN graph_nodes p
                ON p.id = ep.target_id
                AND p.node_type = 'period'
                {period_clause}
            LEFT JOIN graph_edges eu
                ON eu.document_id = f.document_id
                AND eu.source_type = 'fact'
                AND eu.source_id = 'fact::' || f.id
                AND eu.relation = 'HAS_UNIT'
            LEFT JOIN graph_nodes u
                ON u.id = eu.target_id
                AND u.node_type = 'unit'
            WHERE f.document_id = :doc_id
            {metric_where}
            {period_where}
            ORDER BY graph_score DESC, f.page ASC
            LIMIT :lim
        """

        with self.session() as sess:
            rows = sess.execute(text(sql), params).mappings()
            result = []
            for row in rows:
                payload = dict(row)
                dimensions = payload.get("dimensions")
                if isinstance(dimensions, str):
                    try:
                        payload["dimensions"] = json.loads(dimensions)
                    except json.JSONDecodeError:
                        payload["dimensions"] = {"raw": dimensions}
                result.append(payload)
            return result

    def search_graph_nodes(
        self,
        document_id: str,
        query: str,
        node_types: list[str] | None = None,
        limit: int = 20,
    ) -> list[dict]:
        stopwords = {
            "what",
            "is",
            "the",
            "in",
            "for",
            "and",
            "of",
            "from",
            "show",
            "give",
            "value",
            "values",
            "data",
            "table",
        }
        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", query.lower())
            if len(tok) > 2 and not tok.isdigit() and tok not in stopwords
        ][:8]
        if not tokens:
            return []

        params: dict[str, object] = {"doc_id": document_id, "lim": max(limit * 5, 100)}
        clauses = ["document_id = :doc_id"]
        if node_types is None:
            node_types = ["table_kv", "fact", "table", "cell", "block", "metric"]
        if node_types:
            names: list[str] = []
            for idx, node_type in enumerate(node_types):
                key = f"nt_{idx}"
                names.append(f":{key}")
                params[key] = node_type
            clauses.append(f"node_type IN ({', '.join(names)})")

        sql = (
            "SELECT id, node_type, label, properties "
            f"FROM graph_nodes WHERE {' AND '.join(clauses)} LIMIT :lim"
        )

        with self.session() as sess:
            rows = sess.execute(text(sql), params).mappings()
            scored: list[dict] = []
            for row in rows:
                payload = dict(row)
                properties = payload.get("properties")
                if isinstance(properties, str):
                    try:
                        properties = json.loads(properties)
                    except json.JSONDecodeError:
                        properties = {"raw": properties}
                prop_text = ""
                if isinstance(properties, dict):
                    parts = [
                        properties.get("row_key"),
                        properties.get("col_key"),
                        properties.get("table_title"),
                        properties.get("value_raw"),
                        properties.get("unit"),
                        properties.get("period"),
                        properties.get("row_header"),
                        properties.get("col_header"),
                        properties.get("block_type"),
                    ]
                    prop_text = " ".join(str(part) for part in parts if part)
                hay = f"{payload.get('label', '')} {prop_text}".lower()
                overlap = sum(1 for tok in tokens if tok in hay)
                if overlap == 0:
                    continue
                payload["properties"] = properties or {}
                payload["node_score"] = overlap / max(1, len(tokens))
                scored.append(payload)
            scored.sort(key=lambda x: float(x.get("node_score", 0.0)), reverse=True)
            return scored[:limit]

    def get_graph_nodes_by_ids(self, document_id: str, node_ids: list[str]) -> list[dict]:
        if not node_ids:
            return []
        params: dict[str, object] = {"doc_id": document_id}
        names: list[str] = []
        for idx, node_id in enumerate(node_ids):
            key = f"id_{idx}"
            names.append(f":{key}")
            params[key] = node_id

        sql = (
            "SELECT id, node_type, label, properties "
            "FROM graph_nodes "
            f"WHERE document_id = :doc_id AND id IN ({', '.join(names)})"
        )
        with self.session() as sess:
            rows = sess.execute(text(sql), params).mappings()
            out: list[dict] = []
            for row in rows:
                payload = dict(row)
                properties = payload.get("properties")
                if isinstance(properties, str):
                    try:
                        properties = json.loads(properties)
                    except json.JSONDecodeError:
                        properties = {"raw": properties}
                payload["properties"] = properties or {}
                out.append(payload)
            return out

    def get_graph_edges_for_nodes(self, document_id: str, node_ids: list[str], limit: int = 300) -> list[dict]:
        if not node_ids:
            return []
        params: dict[str, object] = {"doc_id": document_id, "lim": limit}
        names: list[str] = []
        for idx, node_id in enumerate(node_ids):
            key = f"nid_{idx}"
            names.append(f":{key}")
            params[key] = node_id

        in_clause = ", ".join(names)
        sql = (
            "SELECT id, source_type, source_id, relation, target_type, target_id, properties "
            "FROM graph_edges "
            "WHERE document_id = :doc_id "
            f"AND (source_id IN ({in_clause}) OR target_id IN ({in_clause})) "
            "LIMIT :lim"
        )
        with self.session() as sess:
            rows = sess.execute(text(sql), params).mappings()
            out: list[dict] = []
            for row in rows:
                payload = dict(row)
                properties = payload.get("properties")
                if isinstance(properties, str):
                    try:
                        properties = json.loads(properties)
                    except json.JSONDecodeError:
                        properties = {"raw": properties}
                payload["properties"] = properties or {}
                out.append(payload)
            return out

    def get_document_stats(self, document_id: str) -> dict[str, int]:
        queries = {
            "blocks": "SELECT COUNT(*) FROM blocks WHERE document_id = :doc_id",
            "tables": "SELECT COUNT(*) FROM tables WHERE document_id = :doc_id",
            "cells": "SELECT COUNT(*) FROM cells WHERE document_id = :doc_id",
            "table_key_values": "SELECT COUNT(*) FROM table_key_values WHERE document_id = :doc_id",
            "facts": "SELECT COUNT(*) FROM facts WHERE document_id = :doc_id",
            "vector_chunks": "SELECT COUNT(*) FROM vector_chunks WHERE document_id = :doc_id",
            "graph_nodes": "SELECT COUNT(*) FROM graph_nodes WHERE document_id = :doc_id",
            "graph_edges": "SELECT COUNT(*) FROM graph_edges WHERE document_id = :doc_id",
        }
        out: dict[str, int] = {}
        with self.session() as sess:
            for key, sql in queries.items():
                value = sess.execute(text(sql), {"doc_id": document_id}).scalar() or 0
                out[key] = int(value)
        return out

    def search_table_key_values(
        self,
        document_id: str,
        row_like: str | None,
        col_like: str | None,
        metric_like: str | None,
        period: str | None,
        unit: str | None,
        numeric_only: bool = False,
        limit: int = 10,
    ) -> list[dict]:
        params: dict[str, object] = {"doc_id": document_id, "lim": limit}
        clauses = ["document_id = :doc_id"]
        score_terms = ["confidence"]

        if row_like:
            params["row_like"] = f"%{row_like}%"
            score_terms.append("CASE WHEN lower(row_key) LIKE lower(:row_like) THEN 2 ELSE 0 END")
        if col_like:
            params["col_like"] = f"%{col_like}%"
            score_terms.append("CASE WHEN lower(col_key) LIKE lower(:col_like) THEN 2 ELSE 0 END")
        if row_like and col_like:
            clauses.append("lower(row_key) LIKE lower(:row_like)")
            clauses.append("lower(col_key) LIKE lower(:col_like)")
        elif row_like:
            clauses.append("lower(row_key) LIKE lower(:row_like)")
        elif col_like:
            clauses.append("lower(col_key) LIKE lower(:col_like)")

        if metric_like:
            params["metric_like"] = f"%{metric_like}%"
            metric_expr = "(lower(coalesce(table_title,'')) LIKE lower(:metric_like) OR lower(row_key) LIKE lower(:metric_like) OR lower(col_key) LIKE lower(:metric_like))"
            score_terms.append(f"CASE WHEN {metric_expr} THEN 1 ELSE 0 END")
            if not row_like and not col_like:
                clauses.append(metric_expr)
        if period:
            params["period"] = period
            params["period_like"] = f"%{period.lower()}%"
            period_expr = "(period = :period OR lower(col_key) LIKE lower(:period_like))"
            score_terms.append(f"CASE WHEN {period_expr} THEN 1 ELSE 0 END")
            if not col_like:
                clauses.append(period_expr)
        if unit:
            params["unit"] = unit
            params["unit_like"] = f"%{unit.lower()}%"
            unit_expr = "(lower(coalesce(unit,'')) = lower(:unit) OR lower(value_raw) LIKE lower(:unit_like))"
            score_terms.append(f"CASE WHEN {unit_expr} THEN 1 ELSE 0 END")
            clauses.append(unit_expr)
        if numeric_only:
            clauses.append("value_num IS NOT NULL")

        where_sql = " AND ".join(clauses)
        score_sql = " + ".join(score_terms)
        sql = f"""
            SELECT
                id,
                table_id,
                cell_id,
                page,
                row_idx,
                col_idx,
                row_key,
                col_key,
                key_pair,
                value_raw,
                value_num,
                unit,
                period,
                confidence,
                table_title,
                ({score_sql}) AS kv_score
            FROM table_key_values
            WHERE {where_sql}
            ORDER BY kv_score DESC, confidence DESC
            LIMIT :lim
        """
        with self.session() as sess:
            rows = sess.execute(text(sql), params).mappings()
            return [dict(row) for row in rows]

    def replace_vector_chunks(self, document_id: str, chunks: list[dict]) -> None:
        with self.session() as sess:
            sess.execute(text("DELETE FROM vector_chunks WHERE document_id = :doc_id"), {"doc_id": document_id})
            for chunk in chunks:
                sess.add(
                    VectorChunkORM(
                        id=chunk["id"],
                        document_id=document_id,
                        source_type=chunk["source_type"],
                        source_id=chunk["source_id"],
                        page=chunk.get("page"),
                        text=chunk["text"],
                        meta_json=chunk.get("metadata"),
                        embedding=chunk["embedding"],
                    )
                )
            sess.commit()

    def search_vector_chunks(self, document_id: str, query_embedding: list[float], limit: int = 8) -> list[dict]:
        with self.session() as sess:
            rows = sess.execute(
                text(
                    "SELECT id, source_type, source_id, page, text, metadata, embedding "
                    "FROM vector_chunks WHERE document_id = :doc_id"
                ),
                {"doc_id": document_id},
            ).mappings()
            scored: list[dict] = []
            for row in rows:
                payload = dict(row)
                embedding = payload.get("embedding") or []
                if isinstance(embedding, str):
                    try:
                        embedding = json.loads(embedding)
                    except json.JSONDecodeError:
                        embedding = []
                metadata = payload.get("metadata")
                if isinstance(metadata, str):
                    try:
                        payload["metadata"] = json.loads(metadata)
                    except json.JSONDecodeError:
                        payload["metadata"] = {}
                score = self._cosine(query_embedding, embedding)
                payload["vector_score"] = score
                scored.append(payload)
            scored.sort(key=lambda r: r.get("vector_score", 0.0), reverse=True)
            return scored[:limit]

    def _cosine(self, left: list[float], right: list[float]) -> float:
        if not left or not right:
            return 0.0
        if len(left) != len(right):
            dim = min(len(left), len(right))
            left = left[:dim]
            right = right[:dim]
        dot = sum(a * b for a, b in zip(left, right))
        ln = math.sqrt(sum(a * a for a in left))
        rn = math.sqrt(sum(b * b for b in right))
        if ln <= 0.0 or rn <= 0.0:
            return 0.0
        return dot / (ln * rn)
