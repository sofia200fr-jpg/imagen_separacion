"""
segmentation/region_filter.py

Descarte de regiones de fondo, ruido y duplicados con YOLO-person.
"""
from __future__ import annotations

import numpy as np


def _mask_bool(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(bool)


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = _mask_bool(mask_a)
    b = _mask_bool(mask_b)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union + 1e-6)


def _get_mask(obj):
    if isinstance(obj, dict):
        return obj.get("mask")
    return getattr(obj, "mask", None)


def filter_regions(regions: list[dict], yolo_persons: list[dict],
                   max_bg_ratio: float = 0.85, min_area_ratio: float = 0.001,
                   iou_threshold: float = 0.85) -> list[dict]:
    filtered = []
    for region in regions:
        mask = region["mask"]
        area_ratio = region["area_ratio"]
        if area_ratio > max_bg_ratio or area_ratio < min_area_ratio:
            continue

        duplicate_person = False
        for person in yolo_persons:
            person_mask = _get_mask(person)
            if person_mask is None:
                continue
            if _mask_iou(mask, person_mask) >= iou_threshold:
                duplicate_person = True
                break
        if duplicate_person:
            continue

        filtered.append(region)

    unique_regions: list[dict] = []
    for candidate in filtered:
        duplicate = False
        for existing in unique_regions:
            if _mask_iou(candidate["mask"], existing["mask"]) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            unique_regions.append(candidate)

    return unique_regions