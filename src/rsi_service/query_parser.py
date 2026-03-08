from __future__ import annotations

import re
from dataclasses import dataclass

from .normalization import extract_period

_STOPWORDS = {
    "what",
    "is",
    "the",
    "of",
    "in",
    "for",
    "and",
    "to",
    "a",
    "an",
    "was",
    "were",
    "show",
    "give",
    "me",
    "how",
    "many",
    "much",
    "value",
    "values",
    "total",
    "number",
    "table",
    "data",
    "from",
    "row",
    "rows",
    "col",
    "column",
    "columns",
}

_UNITS = ["%", "crore", "lakh", "million", "billion", "km", "tonne", "inr", "rs"]


@dataclass(slots=True)
class QueryIntent:
    raw_query: str
    mode: str
    period: str | None
    unit: str | None
    metric_hint: str | None
    row_hint: str | None
    col_hint: str | None


class QueryParser:
    def parse(self, query: str) -> QueryIntent:
        text = query.strip()
        lower = text.lower()

        period = extract_period(text)
        unit = self._extract_unit(lower)
        row_hint, col_hint = self._extract_row_col_hints(lower, period)
        metric_hint = self._metric_hint(lower, row_hint=row_hint, col_hint=col_hint, period=period, unit=unit)

        mode = "hybrid"
        structured_keywords = ["table", "row", "column", "value", "count", "cell"]
        if row_hint or any(k in lower for k in structured_keywords):
            mode = "structured"
        elif len(lower.split()) <= 3 and not period:
            mode = "text"

        return QueryIntent(
            raw_query=text,
            mode=mode,
            period=period,
            unit=unit,
            metric_hint=metric_hint,
            row_hint=row_hint,
            col_hint=col_hint,
        )

    def _extract_unit(self, query: str) -> str | None:
        for unit in _UNITS:
            if unit == "%":
                if "%" in query:
                    return unit
                continue
            if re.search(rf"\b{re.escape(unit)}\b", query):
                return unit
        return None

    def _extract_row_col_hints(self, query: str, period: str | None) -> tuple[str | None, str | None]:
        row_hint = None
        col_hint = None

        quantity_match = re.search(
            r"(?:number|count|no\.?)\s+o[fd]\s+([a-z0-9 /&,().-]{2,}?)(?=\s+(?:in|for|during|under|at)\b|$)",
            query,
        )
        if quantity_match:
            entity = self._clean_phrase(quantity_match.group(1))
            if entity:
                row_hint = self._clean_phrase(f"number of {entity}")

        row_explicit = re.search(
            r"(?:row|rows)\s*[:=]?\s*([a-z0-9 /&,().-]{2,}?)(?=\s+(?:col|column|columns|in|for)\b|$)",
            query,
        )
        col_explicit = re.search(
            r"(?:columns|column|col)\s*[:=]?\s*([a-z0-9 /&,().-]{2,}?)(?=\s+(?:in|for|during|under)\b|$)",
            query,
        )
        if row_explicit:
            row_hint = self._clean_phrase(row_explicit.group(1))
        if col_explicit:
            col_hint = self._clean_phrase(col_explicit.group(1))

        pair_match = re.search(r"for\s+(.+?)\s+(?:in|under|during|at)\s+(.+)", query)
        if pair_match and not row_hint:
            row_hint = self._clean_phrase(pair_match.group(1))
            if not col_hint:
                col_hint = self._clean_phrase(pair_match.group(2))

        by_match = re.search(r"by\s+(.+?)\s+for\s+(.+)", query)
        if by_match and not row_hint:
            row_hint = self._clean_phrase(by_match.group(1))
            if not col_hint:
                col_hint = self._clean_phrase(by_match.group(2))

        if period and not col_hint:
            col_hint = period

        return row_hint, col_hint

    def _metric_hint(
        self,
        query: str,
        row_hint: str | None,
        col_hint: str | None,
        period: str | None,
        unit: str | None,
    ) -> str | None:
        tokens = re.findall(r"[a-z][a-z0-9_-]+", query)

        excluded: set[str] = set(_STOPWORDS)
        for phrase in [row_hint, col_hint, period, unit]:
            if not phrase:
                continue
            excluded.update(re.findall(r"[a-z0-9_-]+", phrase.lower()))

        kept = [tok for tok in tokens if tok not in excluded and len(tok) > 2]
        if not kept:
            return None
        return " ".join(kept[:6])

    def _clean_phrase(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip(" .,:;-")
        if len(text) > 120:
            text = text[:120].strip()
        return text


__all__ = ["QueryIntent", "QueryParser"]
