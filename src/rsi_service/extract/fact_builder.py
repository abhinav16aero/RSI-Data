from __future__ import annotations

import hashlib
import re

from ..domain import DocumentParse, Fact
from ..normalization import extract_first_number, extract_period, normalize_label


def build_facts(parse: DocumentParse) -> list[Fact]:
    facts: list[Fact] = []

    for table in parse.tables:
        for cell in table.cells:
            if cell.is_header:
                continue

            number = extract_first_number(cell.text)
            if number.value is None:
                continue
            if _should_skip_cell(cell_text=cell.text, row_header=cell.row_header, col_header=cell.col_header, table_title=table.title):
                continue

            metric_parts = [table.title, cell.col_header]
            metric = " | ".join(part for part in metric_parts if part)
            metric = metric or "table_value"
            if not table.title and not cell.row_header:
                # Low-context numeric fragments become noisy pseudo-facts.
                continue

            period_source = " ".join(
                part
                for part in [
                    cell.col_header,
                    cell.row_header,
                    table.title,
                ]
                if part
            )
            period = extract_period(period_source)

            dimensions = {
                "row_header": cell.row_header or "",
                "col_header": cell.col_header or "",
                "table_title": table.title or "",
            }

            fact = Fact(
                id=_fact_id(parse.document_id, table.id, cell.id, metric, number.raw),
                metric=normalize_label(metric),
                value_raw=number.raw,
                value_num=number.value,
                unit=cell.unit or number.unit,
                period=period,
                dimensions=dimensions,
                table_id=table.id,
                cell_id=cell.id,
                page=cell.page,
            )
            facts.append(fact)

    parse.facts = facts
    return facts


def _fact_id(document_id: str, table_id: str, cell_id: str, metric: str, value_raw: str) -> str:
    payload = f"{document_id}|{table_id}|{cell_id}|{metric}|{value_raw}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"fact_{digest}"


def _should_skip_cell(
    cell_text: str,
    row_header: str | None,
    col_header: str | None,
    table_title: str | None,
) -> bool:
    text = normalize_label(" ".join(part for part in [cell_text, row_header or "", col_header or "", table_title or ""] if part))
    if not text:
        return True
    noise_tokens = ("source", "note", "press release", "dated", "also includes")
    if any(tok in text for tok in noise_tokens):
        return True
    if re.fullmatch(r"[0-9 .,/()%+-]+", text) and not row_header and not table_title:
        return True
    return False


__all__ = ["build_facts"]
