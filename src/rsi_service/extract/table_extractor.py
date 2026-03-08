from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass

from ..config import Settings
from ..domain import BBox, DocumentParse, Table, TableCell, Word
from ..normalization import clean_text, infer_unit, parse_number


@dataclass(slots=True)
class _LineView:
    id: str
    page: int
    y0: float
    y1: float
    words: list[Word]

    @property
    def numeric_ratio(self) -> float:
        if not self.words:
            return 0.0
        numeric = sum(1 for word in self.words if parse_number(word.text) is not None)
        return numeric / max(1, len(self.words))

    @property
    def x0(self) -> float:
        return min(word.bbox.x0 for word in self.words)

    @property
    def x1(self) -> float:
        return max(word.bbox.x1 for word in self.words)

    @property
    def bbox(self) -> BBox:
        return BBox(self.x0, self.y0, self.x1, self.y1)


def extract_tables(
    parse: DocumentParse,
    settings: Settings,
    image_boxes_by_page: dict[int, list[BBox]] | None = None,
) -> list[Table]:
    words_by_id = {word.id: word for word in parse.words}
    lines_by_page: dict[int, list[_LineView]] = defaultdict(list)

    line_to_block: dict[str, str] = {}
    block_by_id = {block.id: block for block in parse.blocks}

    for line in parse.lines:
        block = block_by_id.get(line.block_id or "")
        if block and block.block_type == "artifact":
            continue
        words = [words_by_id[word_id] for word_id in line.word_ids if word_id in words_by_id]
        words.sort(key=lambda w: w.bbox.x0)
        if not words:
            continue
        lines_by_page[line.page].append(
            _LineView(
                id=line.id,
                page=line.page,
                y0=line.bbox.y0,
                y1=line.bbox.y1,
                words=words,
            )
        )
        line_to_block[line.id] = line.block_id or ""

    extracted: list[Table] = []

    for page, page_lines in lines_by_page.items():
        page_lines.sort(key=lambda ln: (ln.y0, ln.words[0].bbox.x0))
        segments = _segment_table_regions(page_lines, settings)

        # Pass 1: text-driven extraction.
        for seg_idx, segment in enumerate(segments):
            table_id = _make_id(parse.document_id, page, seg_idx, segment[0].id, segment[-1].id, "txt")
            table = _build_table(
                table_id=table_id,
                page=page,
                segment=segment,
                settings=settings,
                parse=parse,
                line_to_block=line_to_block,
                block_by_id=block_by_id,
            )
            if table:
                extracted.append(table)

        # Pass 2: image-driven candidate recovery and confidence consensus.
        page_boxes = (image_boxes_by_page or {}).get(page, [])
        if page_boxes:
            matched: set[int] = set()

            for table in extracted:
                if table.page != page:
                    continue
                for idx, box in enumerate(page_boxes):
                    if table.bbox.iou(box) >= settings.image_table_iou_threshold:
                        table.confidence = min(0.98, table.confidence + 0.12)
                        matched.add(idx)

            next_idx = len(segments)
            for box_idx, box in enumerate(page_boxes):
                if box_idx in matched:
                    continue
                candidate_lines = [line for line in page_lines if _line_hits_box(line, box)]
                if len(candidate_lines) < settings.min_table_rows:
                    continue
                refined_segments = _segment_table_regions(candidate_lines, settings)
                for segment in refined_segments:
                    table_id = _make_id(parse.document_id, page, next_idx, segment[0].id, segment[-1].id, "img")
                    next_idx += 1
                    table = _build_table(
                        table_id=table_id,
                        page=page,
                        segment=segment,
                        settings=settings,
                        parse=parse,
                        line_to_block=line_to_block,
                        block_by_id=block_by_id,
                    )
                    if not table:
                        continue
                    if table.bbox.iou(box) < 0.05:
                        continue
                    table.confidence = min(0.98, table.confidence + 0.08)
                    extracted.append(table)

    parse.tables = _deduplicate_tables(extracted)
    return parse.tables


def _segment_table_regions(lines: list[_LineView], settings: Settings) -> list[list[_LineView]]:
    if not lines:
        return []

    lines = sorted(lines, key=lambda ln: (ln.y0, ln.x0))
    segments: list[list[_LineView]] = []
    current: list[_LineView] = []

    for line in lines:
        is_candidate = _is_tableish_line(line, settings)
        if not current:
            if is_candidate:
                current = [line]
            continue

        prev = current[-1]
        gap = line.y0 - prev.y1
        if gap > 16:
            if _segment_valid(current, settings):
                segments.append(current)
            current = [line] if is_candidate else []
            continue

        if is_candidate or prev.numeric_ratio >= settings.min_numeric_ratio:
            current.append(line)
        else:
            if _segment_valid(current, settings):
                segments.append(current)
            current = []

    if _segment_valid(current, settings):
        segments.append(current)

    return segments


def _segment_valid(segment: list[_LineView], settings: Settings) -> bool:
    if len(segment) < settings.min_table_rows:
        return False
    numeric_rows = sum(1 for line in segment if line.numeric_ratio >= settings.min_numeric_ratio)
    return numeric_rows >= max(1, len(segment) // 3)


def _is_tableish_line(line: _LineView, settings: Settings) -> bool:
    if len(line.words) < 2:
        return False

    if line.numeric_ratio >= settings.min_numeric_ratio:
        return True

    xs = [w.bbox.x0 for w in line.words]
    if len(xs) >= 3:
        gaps = [b - a for a, b in zip(xs, xs[1:])]
        large_gaps = sum(1 for gap in gaps if gap >= settings.column_gap_threshold)
        if large_gaps >= 2:
            return True

    return False


def _build_table(
    table_id: str,
    page: int,
    segment: list[_LineView],
    settings: Settings,
    parse: DocumentParse,
    line_to_block: dict[str, str],
    block_by_id: dict[str, object],
) -> Table | None:
    anchors = _infer_column_anchors(segment, settings)
    if len(anchors) < 2:
        return None

    rows: list[dict[int, list[Word]]] = []
    all_cells: list[TableCell] = []

    for row_idx, line in enumerate(segment):
        row: dict[int, list[Word]] = defaultdict(list)
        for word in line.words:
            col_idx = _nearest_anchor(anchors, (word.bbox.x0 + word.bbox.x1) / 2)
            row[col_idx].append(word)
        rows.append(row)

        for col_idx in range(len(anchors)):
            words = row.get(col_idx, [])
            if not words:
                continue
            cell_bbox = BBox.from_points([word.bbox for word in words])
            text = clean_text(" ".join(word.text for word in sorted(words, key=lambda w: w.bbox.x0)))
            cell_id = f"{table_id}_r{row_idx:03d}_c{col_idx:03d}"
            all_cells.append(
                TableCell(
                    id=cell_id,
                    table_id=table_id,
                    page=page,
                    row_idx=row_idx,
                    col_idx=col_idx,
                    row_span=1,
                    col_span=1,
                    bbox=cell_bbox,
                    text=text,
                    is_header=False,
                    confidence=0.72,
                )
            )

    if not all_cells:
        return None

    header_rows = _header_rows(rows, settings)
    col_header_map: dict[int, str] = {}
    for col_idx in range(len(anchors)):
        header_chunks: list[str] = []
        for row_idx in sorted(header_rows):
            words = rows[row_idx].get(col_idx, [])
            if words:
                header_chunks.append(clean_text(" ".join(word.text for word in words)))
        if header_chunks:
            col_header_map[col_idx] = clean_text(" ".join(header_chunks))

    row_header_map: dict[int, str] = {}
    for row_idx, row in enumerate(rows):
        for col_idx in range(min(3, len(anchors))):
            words = row.get(col_idx, [])
            if not words:
                continue
            candidate = clean_text(" ".join(word.text for word in words))
            if not candidate:
                continue
            if parse_number(candidate) is not None:
                continue
            row_header_map[row_idx] = candidate
            break

    for cell in all_cells:
        if cell.row_idx in header_rows:
            cell.is_header = True
            cell.confidence = 0.9
        cell.col_header = col_header_map.get(cell.col_idx)
        if cell.row_idx not in header_rows:
            cell.row_header = row_header_map.get(cell.row_idx)
        context = " ".join(part for part in [cell.col_header, cell.row_header, cell.text] if part)
        cell.unit = infer_unit(context)

    table_bbox = BBox.from_points([line.bbox for line in segment])
    title = _find_table_title(segment, parse, line_to_block, block_by_id)

    confidence = min(0.95, 0.50 + len(segment) * 0.03 + len(anchors) * 0.02)
    return Table(
        id=table_id,
        page=page,
        bbox=table_bbox,
        title=title,
        cells=all_cells,
        confidence=confidence,
    )


def _infer_column_anchors(segment: list[_LineView], settings: Settings) -> list[float]:
    clusters: list[list[float]] = []
    for line in segment:
        for word in line.words:
            x = word.bbox.x0
            matched = False
            for cluster in clusters:
                mean = sum(cluster) / len(cluster)
                if abs(x - mean) <= settings.column_gap_threshold:
                    cluster.append(x)
                    matched = True
                    break
            if not matched:
                clusters.append([x])

    anchors = sorted(sum(cluster) / len(cluster) for cluster in clusters)
    kept: list[float] = []
    for anchor in anchors:
        support = sum(1 for line in segment for word in line.words if abs(word.bbox.x0 - anchor) <= settings.column_gap_threshold)
        if support >= 2:
            kept.append(anchor)
    return kept


def _nearest_anchor(anchors: list[float], x: float) -> int:
    return min(range(len(anchors)), key=lambda idx: abs(anchors[idx] - x))


def _header_rows(rows: list[dict[int, list[Word]]], settings: Settings) -> set[int]:
    out: set[int] = set()
    scan_rows = min(settings.header_row_scan + 1, len(rows))
    for row_idx, row in enumerate(rows[:scan_rows]):
        tokens = [word for words in row.values() for word in words]
        if not tokens:
            continue
        numeric = sum(1 for tok in tokens if parse_number(tok.text) is not None)
        ratio = numeric / max(1, len(tokens))
        if ratio < 0.45:
            out.add(row_idx)
    return out


def _find_table_title(
    segment: list[_LineView],
    parse: DocumentParse,
    line_to_block: dict[str, str],
    block_by_id: dict[str, object],
) -> str | None:
    first_line = segment[0]
    first_block_id = line_to_block.get(first_line.id)
    if not first_block_id:
        return None
    first_block = block_by_id.get(first_block_id)
    if not first_block:
        return None

    same_page = [block for block in parse.blocks if block.page == first_line.page and block.block_type in {"heading", "table_title"}]
    same_page.sort(key=lambda b: b.bbox.y1)
    candidates = [block for block in same_page if block.bbox.y1 <= first_block.bbox.y0]
    if not candidates:
        return None

    nearest = max(candidates, key=lambda b: b.bbox.y1)
    if first_block.bbox.y0 - nearest.bbox.y1 > 30:
        return None
    return nearest.text[:280]


def _line_hits_box(line: _LineView, box: BBox) -> bool:
    return line.bbox.intersects(box)


def _deduplicate_tables(tables: list[Table]) -> list[Table]:
    if not tables:
        return []

    ordered = sorted(tables, key=lambda t: (t.page, -t.confidence, -(len(t.cells))))
    kept: list[Table] = []
    for table in ordered:
        duplicate = False
        for prev in kept:
            if table.page != prev.page:
                continue
            if table.bbox.iou(prev.bbox) >= 0.70:
                duplicate = True
                break
        if not duplicate:
            kept.append(table)

    kept.sort(key=lambda t: (t.page, t.bbox.y0, t.bbox.x0))
    return kept


def _make_id(document_id: str, page: int, seg_idx: int, first_line: str, last_line: str, source: str) -> str:
    payload = f"{document_id}|{page}|{seg_idx}|{first_line}|{last_line}|{source}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"tbl_{digest}"


__all__ = ["extract_tables"]
