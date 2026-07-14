"""
detection/yolo_seg.py

Etapa de deteccion de personas con YOLO11-seg. Devuelve detecciones
uniformes para el pipeline v2.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image

from memory_manager import model_context
from utils.stage_result import StageResult


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    mask: np.ndarray
    source: str = "yolo"


def load_yolo_model(model_name: str, models_dir: str):
    from ultralytics import YOLO

    os.makedirs(models_dir, exist_ok=True)
    weight_path = os.path.join(models_dir, model_name)
    if os.path.isfile(weight_path):
        return YOLO(weight_path)

    model = YOLO(model_name)
    if os.path.isfile(model_name) and model_name != weight_path:
        try:
            os.replace(model_name, weight_path)
            model = YOLO(weight_path)
        except OSError:
            pass
    return model


def _should_keep_class(cls_id: int, allowed_class_ids: Iterable[int] | None) -> bool:
    if allowed_class_ids is None:
        return True
    return cls_id in allowed_class_ids


def run_yolo_seg(model, image_working: Image.Image, confidence_threshold: float,
                 allowed_class_ids: Iterable[int] | None = None) -> list[Detection]:
    img_array = np.array(image_working)
    h, w = img_array.shape[:2]

    results = model.predict(
        source=img_array,
        conf=confidence_threshold,
        verbose=False,
        retina_masks=True,
    )

    detections: list[Detection] = []
    if not results:
        return detections

    result = results[0]
    if result.masks is None or result.boxes is None:
        return detections

    names = result.names
    masks_data = result.masks.data.cpu().numpy()
    boxes = result.boxes

    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        if not _should_keep_class(cls_id, allowed_class_ids):
            continue

        conf = float(boxes.conf[i].item())
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]

        mask = masks_data[i]
        if mask.shape[:2] != (h, w):
            import cv2
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_bin = (mask > 0.5).astype(np.uint8) * 255

        ys, xs = np.where(mask_bin > 0)
        if len(xs) == 0:
            continue
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

        detections.append(Detection(
            label=label,
            confidence=conf,
            bbox=bbox,
            mask=mask_bin,
            source="yolo",
        ))

    return detections


def yolo_stage(model, image_working: Image.Image, confidence_threshold: float,
               allowed_class_ids: Iterable[int] | None = None) -> StageResult:
    t0 = time.time()
    try:
        detections = run_yolo_seg(model, image_working, confidence_threshold, allowed_class_ids)
        elapsed = time.time() - t0
        if not detections:
            return StageResult.warn_result(
                stage="yolo_seg", data=[],
                message="YOLO11-seg no detecto ningun objeto por encima del umbral de confianza.",
                elapsed_seconds=elapsed,
            )
        return StageResult.ok_result(
            stage="yolo_seg", data=detections,
            message=f"{len(detections)} objetos detectados.",
            elapsed_seconds=elapsed,
        )
    except Exception as e:
        return StageResult.error_result(
            stage="yolo_seg", message=f"Fallo YOLO11-seg: {e}",
            elapsed_seconds=time.time() - t0,
        )
