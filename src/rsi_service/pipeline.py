from __future__ import annotations

import csv
import gc
import hashlib
import json
import time
from pathlib import Path

from sqlalchemy.exc import OperationalError

from .config import Settings
from .domain import DocumentParse
from .extract.fact_builder import build_facts
from .extract.image_line_detector import ImageLineTableDetector
from .extract.keypair_builder import build_table_key_values
from .extract.poppler_parser import PopplerLayoutParser
from .extract.reading_order import apply_reading_order
from .extract.table_extractor import extract_tables
from .storage import Storage
from .vector_index import build_vector_index
from .vector_store import HashingEmbedder, build_vector_records


class IngestionPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.parser = PopplerLayoutParser()
        self.image_table_detector = ImageLineTableDetector()
        self.embedder = HashingEmbedder(dim=settings.vector_dim)
        self.storage = Storage(settings.db_path)
        self.vector_index = build_vector_index(settings, self.storage) if settings.enable_vector_index else None
        self.storage.create_schema()
        self.settings.export_dir.mkdir(parents=True, exist_ok=True)

    def ingest(self, pdf_path: Path, document_id: str | None = None) -> DocumentParse:
        pdf_path = pdf_path.resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if document_id is None:
            document_id = self._default_document_id(pdf_path)

        self._purge_with_retry(document_id)

        parsed = self.parser.parse(pdf_path=pdf_path, document_id=document_id)
        apply_reading_order(parsed)
        image_boxes_by_page: dict[int, list] = {}
        if (
            self.settings.enable_image_table_detector
            and parsed.page_count <= self.settings.image_detector_page_cap
        ):
            image_boxes_by_page = self.image_table_detector.detect(pdf_path, parsed.page_count, self.settings)
        extract_tables(parsed, self.settings, image_boxes_by_page=image_boxes_by_page)
        build_table_key_values(parsed)
        build_facts(parsed)
        self._store_with_retry(parsed, delete_existing=False)
        if self.vector_index:
            vector_records = build_vector_records(parsed, self.embedder)
            self.vector_index.upsert(parsed.document_id, vector_records)
        self._export(parsed)
        return parsed

    def purge_document(self, document_id: str) -> None:
        self._purge_with_retry(document_id)

    def _default_document_id(self, pdf_path: Path) -> str:
        digest = hashlib.sha1(str(pdf_path).encode("utf-8")).hexdigest()[:12]
        return f"doc_{pdf_path.stem.lower().replace(' ', '_')}_{digest}"

    def _export(self, parsed: DocumentParse) -> None:
        out_json = self.settings.export_dir / f"{parsed.document_id}.json"
        out_cells = self.settings.export_dir / f"{parsed.document_id}_cells.csv"
        out_facts = self.settings.export_dir / f"{parsed.document_id}_facts.csv"
        out_keyvals = self.settings.export_dir / f"{parsed.document_id}_table_key_values.csv"
        out_coord = self.settings.export_dir / f"{parsed.document_id}_coord_values.csv"

        with out_json.open("w", encoding="utf-8") as fp:
            json.dump(parsed.to_dict(), fp, ensure_ascii=True, indent=2)

        with out_cells.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "document_id",
                    "table_id",
                    "cell_id",
                    "page",
                    "row_idx",
                    "col_idx",
                    "is_header",
                    "row_header",
                    "col_header",
                    "text",
                    "unit",
                    "confidence",
                ],
            )
            writer.writeheader()
            for table in parsed.tables:
                for cell in table.cells:
                    writer.writerow(
                        {
                            "document_id": parsed.document_id,
                            "table_id": table.id,
                            "cell_id": cell.id,
                            "page": cell.page,
                            "row_idx": cell.row_idx,
                            "col_idx": cell.col_idx,
                            "is_header": int(cell.is_header),
                            "row_header": cell.row_header or "",
                            "col_header": cell.col_header or "",
                            "text": cell.text,
                            "unit": cell.unit or "",
                            "confidence": f"{cell.confidence:.3f}",
                        }
                    )

        with out_facts.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "document_id",
                    "fact_id",
                    "metric",
                    "value_raw",
                    "value_num",
                    "unit",
                    "period",
                    "page",
                    "table_id",
                    "cell_id",
                ],
            )
            writer.writeheader()
            for fact in parsed.facts:
                writer.writerow(
                    {
                        "document_id": parsed.document_id,
                        "fact_id": fact.id,
                        "metric": fact.metric,
                        "value_raw": fact.value_raw,
                        "value_num": "" if fact.value_num is None else fact.value_num,
                        "unit": fact.unit or "",
                        "period": fact.period or "",
                        "page": "" if fact.page is None else fact.page,
                        "table_id": fact.table_id or "",
                        "cell_id": fact.cell_id or "",
                    }
                )

        with out_keyvals.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "document_id",
                    "id",
                    "table_id",
                    "cell_id",
                    "page",
                    "row_idx",
                    "col_idx",
                    "row_key",
                    "col_key",
                    "key_pair",
                    "value_raw",
                    "value_num",
                    "unit",
                    "period",
                    "confidence",
                    "table_title",
                ],
            )
            writer.writeheader()
            for item in parsed.table_key_values:
                writer.writerow(
                    {
                        "document_id": parsed.document_id,
                        "id": item.id,
                        "table_id": item.table_id,
                        "cell_id": item.cell_id,
                        "page": item.page,
                        "row_idx": item.row_idx,
                        "col_idx": item.col_idx,
                        "row_key": item.row_key,
                        "col_key": item.col_key,
                        "key_pair": item.key_pair,
                        "value_raw": item.value_raw,
                        "value_num": "" if item.value_num is None else item.value_num,
                        "unit": item.unit or "",
                        "period": item.period or "",
                        "confidence": f"{item.confidence:.3f}",
                        "table_title": item.table_title or "",
                    }
                )

        with out_coord.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "document_id",
                    "table_id",
                    "cell_id",
                    "page",
                    "row_idx",
                    "col_idx",
                    "coord_key",
                    "value_raw",
                    "value_num",
                    "row_key",
                    "col_key",
                    "unit",
                    "period",
                ],
            )
            writer.writeheader()
            for item in parsed.table_key_values:
                writer.writerow(
                    {
                        "document_id": parsed.document_id,
                        "table_id": item.table_id,
                        "cell_id": item.cell_id,
                        "page": item.page,
                        "row_idx": item.row_idx,
                        "col_idx": item.col_idx,
                        "coord_key": f"({item.row_idx},{item.col_idx})",
                        "value_raw": item.value_raw,
                        "value_num": "" if item.value_num is None else item.value_num,
                        "row_key": item.row_key,
                        "col_key": item.col_key,
                        "unit": item.unit or "",
                        "period": item.period or "",
                    }
                )

    def _store_with_retry(self, parsed: DocumentParse, delete_existing: bool) -> None:
        attempts = 3
        for attempt in range(1, attempts + 1):
            try:
                self.storage.replace_document(parsed, delete_existing=delete_existing)
                return
            except OperationalError as exc:
                if "unable to open database file" not in str(exc).lower() or attempt == attempts:
                    raise
                gc.collect()
                time.sleep(0.5 * attempt)

    def _purge_with_retry(self, document_id: str) -> None:
        attempts = 3
        for attempt in range(1, attempts + 1):
            try:
                self.storage.purge_document(document_id)
                if self.vector_index:
                    self.vector_index.delete(document_id)
                return
            except OperationalError as exc:
                if "unable to open database file" not in str(exc).lower() or attempt == attempts:
                    raise
                gc.collect()
                time.sleep(0.5 * attempt)
