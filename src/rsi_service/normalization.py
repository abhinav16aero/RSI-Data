from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER_PATTERN = re.compile(r"(?:\(-\)\s*)?\(?[-+]?\d[\d,]*(?:\.\d+)?\)?")
_PERIOD_PATTERN = re.compile(r"\b(\d{4}\s*[-/]\s*\d{2,4}|\d{4})\b")


@dataclass(slots=True)
class ParsedNumber:
    raw: str
    value: float | None
    unit: str | None


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_label(text: str) -> str:
    return clean_text(text).lower()


def parse_number(token: str) -> float | None:
    text = clean_text(token)
    if not text:
        return None

    # Handle accounting style variants:
    # (123.4), (-)123.4, unicode minus, etc.
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = text.replace("\u00a0", " ")

    negative = False
    if text.startswith("(-)"):
        negative = True
        text = text[3:].strip()
    elif text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    text = text.replace(",", "")
    text = text.replace("%", "")
    text = text.replace(" ", "")
    text = re.sub(r"[^0-9.+-]", "", text)
    if not text:
        return None

    try:
        value = float(text)
    except ValueError:
        return None
    if negative and value > 0:
        value = -value
    return value


def extract_first_number(text: str) -> ParsedNumber:
    match = _NUMBER_PATTERN.search(text)
    if not match:
        return ParsedNumber(raw="", value=None, unit=infer_unit(text))
    raw = match.group(0)
    return ParsedNumber(raw=raw, value=parse_number(raw), unit=infer_unit(text))


def infer_unit(text: str) -> str | None:
    t = text.lower()
    unit_rules = [
        ("%", "%"),
        ("rs.", "INR"),
        ("rupees", "INR"),
        ("crore", "crore"),
        ("lakh", "lakh"),
        ("million", "million"),
        ("billion", "billion"),
        ("km", "km"),
        ("tonne", "tonne"),
        ("passenger", "passengers"),
    ]
    for needle, unit in unit_rules:
        if needle in t:
            return unit
    return None


def extract_period(text: str) -> str | None:
    match = _PERIOD_PATTERN.search(text)
    if not match:
        return None
    return re.sub(r"\s+", "", match.group(1))


def is_mostly_numeric(text: str) -> bool:
    if not text.strip():
        return False
    chars = [c for c in text if c.isdigit() or c.isalpha()]
    if not chars:
        return False
    digits = sum(1 for c in chars if c.isdigit())
    return digits / len(chars) >= 0.5
