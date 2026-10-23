from __future__ import annotations

import base64
import io
import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
CATALOG_PATH = ARTIFACT_DIR / "product_catalog.json"


class ProductDetectionService:
    """Lightweight runtime detector for generated retail shelf images.

    The generated training data is exported in YOLO label format. This service provides
    deterministic local inference for the demo by segmenting the same package colors.
    A production deployment can swap this boundary for Ultralytics YOLO weights.
    """

    def __init__(self, catalog_path: Path = CATALOG_PATH) -> None:
        self.catalog_path = catalog_path
        self._catalog: list[dict[str, Any]] | None = None

    @property
    def catalog(self) -> list[dict[str, Any]]:
        if self._catalog is None:
            if self.catalog_path.exists():
                self._catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            else:
                self._catalog = []
        return self._catalog

    def detect_base64(self, image_base64: str) -> dict[str, Any]:
        payload = image_base64.split(",", 1)[-1]
        image = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
        return self.detect_image(image)

    def detect_image(self, image: Image.Image) -> dict[str, Any]:
        array = np.asarray(image.convert("RGB"))
        height, width = array.shape[:2]
        detections: list[dict[str, Any]] = []

        for product in self.catalog:
            target = np.array(product["rgb"], dtype=np.int16)
            distance = np.linalg.norm(array.astype(np.int16) - target, axis=2)
            mask = distance < 45
            for x1, y1, x2, y2, area in _connected_components(mask):
                if area < 220:
                    continue
                detections.append(
                    {
                        "product_id": product["product_id"],
                        "label": product["label"],
                        "confidence": 0.91,
                        "bbox": [
                            round(x1 / width, 4),
                            round(y1 / height, 4),
                            round(x2 / width, 4),
                            round(y2 / height, 4),
                        ],
                    }
                )

        counts: dict[str, int] = {}
        for detection in detections:
            counts[detection["product_id"]] = counts.get(detection["product_id"], 0) + 1

        return {"detections": detections, "counts": counts, "total_visible_products": len(detections)}


def _connected_components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    visited = np.zeros(mask.shape, dtype=bool)
    components: list[tuple[int, int, int, int, int]] = []
    height, width = mask.shape
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue
            queue: deque[tuple[int, int]] = deque([(x, y)])
            visited[y, x] = True
            min_x = max_x = x
            min_y = max_y = y
            area = 0
            while queue:
                cx, cy = queue.popleft()
                area += 1
                min_x, max_x = min(min_x, cx), max(max_x, cx)
                min_y, max_y = min(min_y, cy), max(max_y, cy)
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < width and 0 <= ny < height and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((nx, ny))
            components.append((min_x, min_y, max_x + 1, max_y + 1, area))
    return components
