"""
ordering/heuristic_zindex.py

Heuristica por defecto de orden de capas (PRD seccion 3/4), usada cuando NO
hay scene_hints.json (sin prompt) o como desempate dentro de un mismo grupo
de prompt hints. Instantanea: tamano del bbox + posicion vertical (Y del
centro). Objetos mas grandes y/o mas abajo en la imagen tienden a estar mas
"cerca" de la camara -> z_index mayor.
"""
from __future__ import annotations

from utils.image_utils import bbox_area, bbox_center_percent


def compute_heuristic_scores(detections, canvas_w: int, canvas_h: int) -> list[float]:
    """
    Devuelve un score normalizado (0..1) por deteccion, combinando area
    relativa (peso 0.6) y posicion vertical del centro (peso 0.4). Mayor
    score = deberia ir mas al frente (z_index mayor).
    """
    if not detections:
        return []

    areas = [bbox_area(d.bbox) for d in detections]
    max_area = max(areas) if max(areas) > 0 else 1

    scores = []
    for det, area in zip(detections, areas):
        area_norm = area / max_area
        center = bbox_center_percent(det.bbox, canvas_w, canvas_h)
        y_norm = center["y"] / 100.0  # 0 (arriba) .. 1 (abajo)
        score = 0.6 * area_norm + 0.4 * y_norm
        scores.append(score)
    return scores


def heuristic_zindex_ranks(detections, canvas_w: int, canvas_h: int) -> list[int]:
    """
    Devuelve z_index enteros (0 = mas al fondo) asignados por orden de score
    ascendente. Usado cuando NO hay prompt hints en absoluto.
    """
    scores = compute_heuristic_scores(detections, canvas_w, canvas_h)
    order = sorted(range(len(detections)), key=lambda i: scores[i])
    z_by_index = [0] * len(detections)
    for z, idx in enumerate(order):
        z_by_index[idx] = z
    return z_by_index
