from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class CellMetrics:
    key_precision: float
    key_recall: float
    key_f1: float
    value_accuracy_on_key_match: float
    matched_keys: int


@dataclass(slots=True)
class QAMetrics:
    exact_match: float
    numeric_relaxed_match: float
    total: int


def evaluate_cells(gold_csv: Path, pred_csv: Path) -> CellMetrics:
    gold = _load_cell_map(gold_csv)
    pred = _load_cell_map(pred_csv)

    gold_keys = set(gold)
    pred_keys = set(pred)
    key_matches = gold_keys & pred_keys

    precision = len(key_matches) / max(1, len(pred_keys))
    recall = len(key_matches) / max(1, len(gold_keys))
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    value_hits = 0
    for key in key_matches:
        if _value_equal(gold[key], pred[key]):
            value_hits += 1

    value_acc = value_hits / max(1, len(key_matches))
    return CellMetrics(precision, recall, f1, value_acc, len(key_matches))


def evaluate_qa(gold_json: Path, pred_json: Path) -> QAMetrics:
    gold = _load_qa(gold_json)
    pred = _load_qa(pred_json)

    total = len(gold)
    em_hits = 0
    relaxed_hits = 0

    for qid, gold_answer in gold.items():
        pred_answer = pred.get(qid, "")
        if _normalize_text(pred_answer) == _normalize_text(gold_answer):
            em_hits += 1
            relaxed_hits += 1
            continue
        if _value_equal(gold_answer, pred_answer, rel_tol=0.02):
            relaxed_hits += 1

    return QAMetrics(
        exact_match=em_hits / max(1, total),
        numeric_relaxed_match=relaxed_hits / max(1, total),
        total=total,
    )


def run_evaluation(
    gold_cells: Path,
    pred_cells: Path,
    gold_qa: Path | None = None,
    pred_qa: Path | None = None,
) -> dict:
    cell_metrics = evaluate_cells(gold_cells, pred_cells)
    result = {
        "cells": {
            "key_precision": round(cell_metrics.key_precision, 4),
            "key_recall": round(cell_metrics.key_recall, 4),
            "key_f1": round(cell_metrics.key_f1, 4),
            "value_accuracy_on_key_match": round(cell_metrics.value_accuracy_on_key_match, 4),
            "matched_keys": cell_metrics.matched_keys,
        }
    }

    if gold_qa and pred_qa:
        qa = evaluate_qa(gold_qa, pred_qa)
        result["qa"] = {
            "exact_match": round(qa.exact_match, 4),
            "numeric_relaxed_match": round(qa.numeric_relaxed_match, 4),
            "total": qa.total,
        }

    return result


def _load_cell_map(path: Path) -> dict[tuple[str, str, str], str]:
    out: dict[tuple[str, str, str], str] = {}
    with path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            table_id = row.get("table_id", "")
            row_key = _normalize_text(row.get("row_key") or row.get("row_header") or "")
            col_key = _normalize_text(row.get("col_key") or row.get("col_header") or "")
            value = row.get("value_raw") or row.get("text") or ""
            if not table_id:
                continue
            out[(table_id, row_key, col_key)] = value
    return out


def _load_qa(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for item in payload:
        qid = str(item.get("id"))
        ans = str(item.get("answer") or item.get("prediction") or "")
        out[qid] = ans
    return out


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split()).strip()


def _parse_float(text: str) -> float | None:
    raw = text.strip().replace(",", "")
    if raw.startswith("(") and raw.endswith(")"):
        raw = f"-{raw[1:-1]}"
    try:
        return float(raw)
    except ValueError:
        return None


def _value_equal(left: str, right: str, rel_tol: float = 0.001) -> bool:
    lf = _parse_float(left)
    rf = _parse_float(right)
    if lf is not None and rf is not None:
        base = max(1.0, abs(lf))
        return abs(lf - rf) <= rel_tol * base
    return _normalize_text(left) == _normalize_text(right)


__all__ = ["evaluate_cells", "evaluate_qa", "run_evaluation"]
