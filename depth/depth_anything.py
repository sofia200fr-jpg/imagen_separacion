"""
depth/depth_anything.py

Modo "profundidad" OPCIONAL (PRD seccion 3/4/11): z-index por profundidad
real via Depth Anything V2 Small, para parallax fino. Desactivado por
defecto (config.yaml: depth.enabled=false) porque suma tiempo de
procesamiento sin ser necesario para el 90% de los casos (heuristica o
hints de prompt ya cubren el orden de capas razonablemente bien).
"""
from __future__ import annotations

import time

import numpy as np
from PIL import Image

from utils.stage_result import StageResult


def load_depth_model(model_name: str):
    from transformers import pipeline
    return pipeline(task="depth-estimation", model=model_name, device=-1)  # CPU


def estimate_depth_per_object(depth_pipe, image_rgb: Image.Image,
                               detections) -> dict[int, float]:
    """Devuelve {indice_deteccion: profundidad_promedio_en_su_mascara}."""
    result = depth_pipe(image_rgb)
    depth_map = np.array(result["depth"])  # más alto = más cerca (segun el modelo)

    depths = {}
    for i, det in enumerate(detections):
        mask_bool = det.mask > 0
        if mask_bool.sum() == 0:
            depths[i] = 0.0
            continue
        depths[i] = float(depth_map[mask_bool].mean())
    return depths


def depth_stage(enabled: bool, model_name: str, image_rgb: Image.Image, detections) -> StageResult:
    t0 = time.time()

    if not enabled:
        return StageResult.ok_result(
            stage="depth", data=None,
            message="Modo profundidad desactivado (config.yaml); se usa heuristica/prompt hints.",
            elapsed_seconds=time.time() - t0,
        )

    if not detections:
        return StageResult.ok_result(
            stage="depth", data={},
            message="Sin detecciones; no hay nada que ordenar por profundidad.",
            elapsed_seconds=time.time() - t0,
        )

    try:
        from memory_manager import model_context
        with model_context(f"depth:{model_name}", lambda: load_depth_model(model_name)) as depth_pipe:
            depths = estimate_depth_per_object(depth_pipe, image_rgb, detections)
        return StageResult.ok_result(
            stage="depth", data=depths,
            message=f"Profundidad estimada para {len(depths)} objetos.",
            elapsed_seconds=time.time() - t0,
        )
    except Exception as e:
        return StageResult.warn_result(
            stage="depth", data=None,
            message=f"No se pudo estimar profundidad ({e}); se usa heuristica/prompt hints.",
            elapsed_seconds=time.time() - t0,
        )
