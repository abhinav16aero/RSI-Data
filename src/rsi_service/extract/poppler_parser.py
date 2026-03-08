from __future__ import annotations

import hashlib
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from ..domain import BBox, Block, DocumentParse, Line, Word
from ..normalization import clean_text


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _bbox_from_attrs(attrs: dict[str, str]) -> BBox:
    return BBox(
        x0=float(attrs.get("xMin", 0.0)),
        y0=float(attrs.get("yMin", 0.0)),
        x1=float(attrs.get("xMax", 0.0)),
        y1=float(attrs.get("yMax", 0.0)),
    )


def _make_id(prefix: str, *parts: object) -> str:
    token = "|".join(str(part) for part in parts)
    digest = hashlib.sha1(token.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _is_valid_xml_char(ch: str) -> bool:
    code = ord(ch)
    return (
        code in (0x09, 0x0A, 0x0D)
        or 0x20 <= code <= 0xD7FF
        or 0xE000 <= code <= 0xFFFD
        or 0x10000 <= code <= 0x10FFFF
    )


def _sanitize_xml_text(xml_text: str) -> str:
    # pdftotext can emit control chars (e.g. 0x07) that are illegal in XML 1.0.
    # Replace them with spaces so ElementTree can parse while preserving layout offsets.
    return "".join(ch if _is_valid_xml_char(ch) else " " for ch in xml_text)


class PopplerLayoutParser:
    def __init__(self, pdftotext_bin: str = "pdftotext") -> None:
        self.pdftotext_bin = pdftotext_bin

    def parse(self, pdf_path: Path, document_id: str) -> DocumentParse:
        layout_html = self._run_bbox_layout(pdf_path)
        try:
            root = ET.fromstring(layout_html)
        except ET.ParseError:
            root = ET.fromstring(_sanitize_xml_text(layout_html))

        pages = []
        for elem in root.iter():
            if _local_name(elem.tag) == "page":
                pages.append(elem)

        parse = DocumentParse(
            document_id=document_id,
            source_path=str(pdf_path),
            page_count=len(pages),
        )

        for page_idx, page_elem in enumerate(pages, start=1):
            self._parse_page(parse, page_elem, page_idx)

        return parse

    def _run_bbox_layout(self, pdf_path: Path) -> str:
        cmd = [self.pdftotext_bin, "-bbox-layout", str(pdf_path), "-"]
        proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
        return proc.stdout

    def _parse_page(self, parse: DocumentParse, page_elem: ET.Element, page_idx: int) -> None:
        flow_idx = -1
        for flow_elem in page_elem:
            if _local_name(flow_elem.tag) != "flow":
                continue
            flow_idx += 1
            for block_idx, block_elem in enumerate(flow_elem):
                if _local_name(block_elem.tag) != "block":
                    continue

                block_bbox = _bbox_from_attrs(block_elem.attrib)
                block_line_ids: list[str] = []
                block_text_fragments: list[str] = []
                block_id = _make_id("blk", parse.document_id, page_idx, flow_idx, block_idx)

                for line_idx, line_elem in enumerate(block_elem):
                    if _local_name(line_elem.tag) != "line":
                        continue
                    line_bbox = _bbox_from_attrs(line_elem.attrib)
                    line_words: list[Word] = []
                    for word_idx, word_elem in enumerate(line_elem):
                        if _local_name(word_elem.tag) != "word":
                            continue
                        text = clean_text("".join(word_elem.itertext()))
                        if not text:
                            continue
                        word_bbox = _bbox_from_attrs(word_elem.attrib)
                        word_id = _make_id(
                            "w",
                            parse.document_id,
                            page_idx,
                            flow_idx,
                            block_idx,
                            line_idx,
                            word_idx,
                            text,
                        )
                        line_words.append(
                            Word(
                                id=word_id,
                                page=page_idx,
                                text=text,
                                bbox=word_bbox,
                                block_id=block_id,
                            )
                        )

                    if not line_words:
                        continue

                    line_text = clean_text(" ".join(word.text for word in line_words))
                    line_id = _make_id("ln", parse.document_id, page_idx, flow_idx, block_idx, line_idx, line_text)
                    for word in line_words:
                        word.line_id = line_id
                    parse.words.extend(line_words)

                    line = Line(
                        id=line_id,
                        page=page_idx,
                        bbox=line_bbox,
                        text=line_text,
                        word_ids=[word.id for word in line_words],
                        block_id=block_id,
                    )
                    parse.lines.append(line)
                    block_line_ids.append(line_id)
                    block_text_fragments.append(line_text)

                if not block_line_ids:
                    continue

                parse.blocks.append(
                    Block(
                        id=block_id,
                        page=page_idx,
                        bbox=block_bbox,
                        text=clean_text("\n".join(block_text_fragments)),
                        line_ids=block_line_ids,
                        flow_id=f"flow_{page_idx}_{flow_idx}",
                    )
                )
