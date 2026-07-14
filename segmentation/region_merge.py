"""
segmentation/region_merge.py

Fusión de regiones fragmentadas que comparten la misma etiqueta.
"""
from __future__ import annotations

import numpy as np


def _center_norm(bbox: tuple[int, int, int, int], image_w: int, image_h: int) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0 / image_w, (y1 + y2) / 2.0 / image_h)


def _bbox_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int],
                   image_w: int, image_h: int) -> float:
    ax, ay = _center_norm(a, image_w, image_h)
    bx, by = _center_norm(b, image_w, image_h)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _merge_bbox(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def merge_nearby_regions(labeled_regions: list[dict], distance_threshold_pct: float = 0.10,
                         image_w: int = 1, image_h: int = 1) -> list[dict]:
    merged: list[dict] = []
    groups: dict[str, list[dict]] = {}
    for region in labeled_regions:
        groups.setdefault(region["name"], []).append(region)

    for name, items in groups.items():
        if len(items) == 1:
            merged.extend(items)
            continue

        used = set()
        for i, base in enumerate(items):
            if i in used:
                continue

            current_mask = (base["mask"] > 0).astype(np.uint8) * 255
            current_bbox = base["bbox"]
            current_conf = float(base.get("confidence", 0.0))
            used.add(i)

            for j, other in enumerate(items):
                if j in used:
                    continue
                if _bbox_distance(current_bbox, other["bbox"], image_w, image_h) < distance_threshold_pct:
                    current_mask = np.maximum(current_mask, (other["mask"] > 0).astype(np.uint8) * 255)
                    current_bbox = _merge_bbox(current_bbox, other["bbox"])
                    current_conf = max(current_conf, float(other.get("confidence", 0.0)))
                    used.add(j)

            merged.append({
                "id": f"merged_{name}_{len(merged)+1}",
                "name": name,
                "label": name,
                "bbox": current_bbox,
                "mask": current_mask,
                "confidence": current_conf,
                "source": "clip_merged" if base.get("source") == "clip" else base.get("source", "clip"),
            })

    return merged