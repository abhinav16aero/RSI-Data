from __future__ import annotations

import hashlib
import re

from ..domain import DocumentParse, TableKeyValue
from ..normalization import clean_text, extract_first_number, extract_period, normalize_label


def build_table_key_values(parse: DocumentParse) -> list[TableKeyValue]:
    items: list[TableKeyValue] = []

    for table in parse.tables:
        key_pairs: dict[str, str] = {}
        for cell in table.cells:
            if cell.is_header:
                continue

            row_key = clean_text(cell.row_header or "")
            col_key = clean_text(cell.col_header or "")
            # Keep only semantically complete keys to support precise row+column retrieval.
            if not row_key or not col_key:
                continue
            if _is_noisy_key(row_key) or _is_noisy_key(col_key):
                continue

            key_pair = f"({row_key}, {col_key})"
            parsed_num = extract_first_number(cell.text)
            if parsed_num.value is None:
                continue

            period = extract_period(" ".join(part for part in [col_key, row_key, table.title or ""] if part))

            kv = TableKeyValue(
                id=_make_id(parse.document_id, table.id, cell.id, key_pair, cell.text),
                table_id=table.id,
                cell_id=cell.id,
                page=cell.page,
                row_idx=cell.row_idx,
                col_idx=cell.col_idx,
                row_key=normalize_label(row_key) if row_key else "",
                col_key=normalize_label(col_key) if col_key else "",
                key_pair=key_pair,
                value_raw=cell.text,
                value_num=parsed_num.value,
                unit=cell.unit or parsed_num.unit,
                period=period,
                confidence=cell.confidence,
                table_title=table.title,
            )
            items.append(kv)
            key_pairs[key_pair] = cell.text

        table.key_pairs = key_pairs

    parse.table_key_values = items
    return items


def _make_id(document_id: str, table_id: str, cell_id: str, key_pair: str, value_raw: str) -> str:
    payload = f"{document_id}|{table_id}|{cell_id}|{key_pair}|{value_raw}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"kv_{digest}"


def _is_noisy_key(text: str) -> bool:
    value = normalize_label(text)
    if not value:
        return True
    if re.fullmatch(r"\d{4}[-/]\d{2,4}", value) or re.fullmatch(r"\d{4}", value):
        return False
    if len(value) > 120:
        return True
    if value.startswith("#"):
        return True
    if re.fullmatch(r"[0-9 .,/()-]+", value):
        return True
    noise_tokens = ("source", "note", "press release", "dated", "also includes", "table:")
    return any(tok in value for tok in noise_tokens)


__all__ = ["build_table_key_values"]
