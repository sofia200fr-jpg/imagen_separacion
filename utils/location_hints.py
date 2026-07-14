"""
utils/location_hints.py

Cálculos geométricos para hints de ubicación en prompt y desempate espacial.
"""
from __future__ import annotations

LOCATION_COORDINATES: dict[str, tuple[float, float, float, float]] = {
    "arriba izquierda": (0.0, 0.0, 0.5, 0.5),
    "arriba centro": (0.0, 0.25, 0.5, 0.75),
    "arriba derecha": (0.0, 0.5, 0.5, 1.0),
    "centro izquierda": (0.25, 0.0, 0.75, 0.5),
    "centro": (0.25, 0.25, 0.75, 0.75),
    "centro derecha": (0.25, 0.5, 0.75, 1.0),
    "abajo izquierda": (0.5, 0.0, 1.0, 0.5),
    "abajo centro": (0.5, 0.25, 1.0, 0.75),
    "abajo derecha": (0.5, 0.5, 1.0, 1.0),
}


def calculate_ioa(bbox: list[float] | tuple[float, float, float, float], hint_name: str) -> float:
    if hint_name not in LOCATION_COORDINATES:
        return 0.0

    ymin_b, xmin_b, ymax_b, xmax_b = bbox
    ymin_h, xmin_h, ymax_h, xmax_h = LOCATION_COORDINATES[hint_name]

    ymin_i = max(ymin_b, ymin_h)
    xmin_i = max(xmin_b, xmin_h)
    ymax_i = min(ymax_b, ymax_h)
    xmax_i = min(xmax_b, xmax_h)

    if ymax_i <= ymin_i or xmax_i <= xmin_i:
        return 0.0

    intersection = (ymax_i - ymin_i) * (xmax_i - xmin_i)
    bbox_area = max(1e-6, (ymax_b - ymin_b) * (xmax_b - xmin_b))
    return intersection / bbox_area