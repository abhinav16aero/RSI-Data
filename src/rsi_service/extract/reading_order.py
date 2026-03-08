from __future__ import annotations

from collections import Counter, defaultdict

from ..domain import Block, DocumentParse
from ..normalization import normalize_label


def apply_reading_order(parse: DocumentParse) -> None:
    _mark_repeated_artifacts(parse)

    by_page: dict[int, list[Block]] = defaultdict(list)
    for block in parse.blocks:
        by_page[block.page].append(block)

    ordered: list[Block] = []
    for page in sorted(by_page):
        page_blocks = [b for b in by_page[page] if b.block_type != "artifact"]
        page_blocks.sort(key=lambda b: (b.bbox.y0, b.bbox.x0))
        _assign_block_types(page_blocks)
        _assign_columns(page_blocks)

        if any(block.column_id is not None for block in page_blocks):
            page_blocks.sort(key=lambda b: (b.column_id if b.column_id is not None else 0, b.bbox.y0, b.bbox.x0))
        else:
            page_blocks.sort(key=lambda b: (b.bbox.y0, b.bbox.x0))

        ordered.extend(page_blocks)

    parse.blocks = ordered


def _mark_repeated_artifacts(parse: DocumentParse) -> None:
    by_text_pages: dict[str, set[int]] = defaultdict(set)
    for block in parse.blocks:
        label = normalize_label(block.text)
        if label:
            by_text_pages[label].add(block.page)

    repeated = {text for text, pages in by_text_pages.items() if len(pages) >= 3}

    page_max_y: dict[int, float] = defaultdict(float)
    for block in parse.blocks:
        page_max_y[block.page] = max(page_max_y[block.page], block.bbox.y1)

    for block in parse.blocks:
        label = normalize_label(block.text)
        if label not in repeated:
            continue

        max_y = page_max_y.get(block.page, 0.0)
        if max_y <= 0:
            continue
        near_top = block.bbox.y0 <= max_y * 0.12
        near_bottom = block.bbox.y1 >= max_y * 0.90
        if near_top or near_bottom:
            block.block_type = "artifact"


def _assign_block_types(page_blocks: list[Block]) -> None:
    for block in page_blocks:
        text = block.text.strip()
        if not text:
            block.block_type = "artifact"
            continue

        if len(text) < 120 and text.replace(" ", "").isupper():
            block.block_type = "heading"
            continue

        if text.lower().startswith("table") and len(text) < 160:
            block.block_type = "table_title"
            continue

        block.block_type = "text"


def _assign_columns(page_blocks: list[Block]) -> None:
    if len(page_blocks) < 6:
        for block in page_blocks:
            block.column_id = 0
        return

    midpoints = sorted((block.bbox.x0 + block.bbox.x1) / 2 for block in page_blocks)
    median = midpoints[len(midpoints) // 2]

    left = [b for b in page_blocks if ((b.bbox.x0 + b.bbox.x1) / 2) <= median]
    right = [b for b in page_blocks if ((b.bbox.x0 + b.bbox.x1) / 2) > median]

    if len(left) < 2 or len(right) < 2:
        for block in page_blocks:
            block.column_id = 0
        return

    left_max_x = max(b.bbox.x1 for b in left)
    right_min_x = min(b.bbox.x0 for b in right)

    # Require a visible gutter between columns.
    if right_min_x - left_max_x < 20:
        for block in page_blocks:
            block.column_id = 0
        return

    for block in page_blocks:
        center = (block.bbox.x0 + block.bbox.x1) / 2
        block.column_id = 0 if center <= median else 1


__all__ = ["apply_reading_order"]
