from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..config import Settings
from ..domain import BBox


class ImageLineTableDetector:
    def __init__(self, pdftoppm_bin: str = "pdftoppm") -> None:
        self.pdftoppm_bin = pdftoppm_bin

    def detect(self, pdf_path: Path, page_count: int, settings: Settings) -> dict[int, list[BBox]]:
        if page_count <= 0:
            return {}

        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        out: dict[int, list[BBox]] = {}

        with tempfile.TemporaryDirectory(prefix="rsi_imgtbl_", dir=settings.cache_dir) as tmpdir:
            prefix = Path(tmpdir) / "page"
            cmd = [
                self.pdftoppm_bin,
                "-f",
                "1",
                "-l",
                str(page_count),
                "-r",
                str(settings.poppler_dpi),
                "-png",
                str(pdf_path),
                str(prefix),
            ]
            subprocess.run(cmd, check=True)

            for page in range(1, page_count + 1):
                image_path = Path(f"{prefix}-{page}.png")
                if not image_path.exists():
                    continue
                boxes = self._detect_page_boxes(image_path, settings)
                if boxes:
                    out[page] = boxes

        return out

    def _detect_page_boxes(self, image_path: Path, settings: Settings) -> list[BBox]:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return []

        h, w = image.shape
        binary = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            7,
        )

        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, w // 35), 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(24, h // 35)))

        horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=1)
        vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel, iterations=1)
        grid = cv2.add(horiz, vert)
        grid = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=1)

        contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: list[BBox] = []
        scale = 72.0 / settings.poppler_dpi
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = bw * bh
            if bw < w * settings.image_table_min_width_ratio:
                continue
            if bh < h * settings.image_table_min_height_ratio:
                continue
            if area < (w * h) * settings.image_table_min_area_ratio:
                continue

            line_region = grid[y : y + bh, x : x + bw]
            line_density = cv2.countNonZero(line_region) / max(1, area)
            if line_density < 0.015:
                continue

            boxes.append(BBox(x * scale, y * scale, (x + bw) * scale, (y + bh) * scale))

        return _merge_boxes(boxes)


def _merge_boxes(boxes: list[BBox]) -> list[BBox]:
    if not boxes:
        return []

    pending = boxes[:]
    merged: list[BBox] = []

    while pending:
        current = pending.pop()
        changed = True
        while changed:
            changed = False
            next_pending: list[BBox] = []
            for other in pending:
                overlap = current.iou(other)
                enclosed = (
                    current.x0 <= other.x0 <= other.x1 <= current.x1
                    and current.y0 <= other.y0 <= other.y1 <= current.y1
                ) or (
                    other.x0 <= current.x0 <= current.x1 <= other.x1
                    and other.y0 <= current.y0 <= current.y1 <= other.y1
                )
                if overlap >= 0.25 or enclosed:
                    current = BBox.from_points([current, other])
                    changed = True
                else:
                    next_pending.append(other)
            pending = next_pending
        merged.append(current)

    merged.sort(key=lambda b: (b.y0, b.x0))
    return merged


__all__ = ["ImageLineTableDetector"]
