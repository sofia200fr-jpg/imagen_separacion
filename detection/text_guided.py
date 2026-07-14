"""
detection/text_guided.py

Etapa 3 del pipeline (PRD seccion 3, condicional): detector guiado por texto,
disparado SOLO para los elementos que scene_hints.json marco en
"unmatched_by_yolo" (clases fuera del vocabulario cerrado de YOLO/COCO).
Se le pasa una lista CORTA y dirigida (max_hints), nunca busqueda abierta.

Usa OWLv2 (zero-shot open-vocabulary detection) via `transformers`. Si el
paquete no esta instalado, o no hay internet para bajar los pesos desde
Hugging Face, esta etapa degrada a WARNING (no rompe el pipeline): esos
elementos quedan sin detectar y trazados en report.json.
"""
from __future__ import annotations

import time

import numpy as np

from detection.yolo_seg import Detection
from utils.stage_result import StageResult


def load_owlv2_model(model_name: str):
    """
    Loader para memory_manager.model_context(). Requiere `transformers` +
    `torch` + descarga de pesos (necesita internet real, no solo PyPI/GitHub).
    """
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    processor = Owlv2Processor.from_pretrained(model_name)
    model = Owlv2ForObjectDetection.from_pretrained(model_name)
    model.eval()
    return processor, model


def run_text_guided(processor, model, image_working, hint_names: list[str],
                     box_confidence_threshold: float) -> list[Detection]:
    import torch
    from PIL import Image as PILImage

    if not hint_names:
        return []

    img_array = np.array(image_working)
    h, w = img_array.shape[:2]

    texts = [hint_names]  # OWLv2 espera lista de listas (un batch de queries por imagen)
    inputs = processor(text=texts, images=image_working, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([[h, w]])
    results = processor.post_process_object_detection(
        outputs=outputs, threshold=box_confidence_threshold, target_sizes=target_sizes
    )[0]

    detections: list[Detection] = []
    for score, label_idx, box in zip(results["scores"], results["labels"], results["boxes"]):
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        # Sin mascara real (OWLv2 solo da cajas): se usa una mascara
        # rectangular como aproximacion, documentada en report.json.
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 255
        label_name = hint_names[int(label_idx.item())]
        detections.append(Detection(
            label=label_name, confidence=float(score.item()),
            bbox=(x1, y1, x2, y2), mask=mask, source="text_guided",
        ))
    return detections


def text_guided_stage(enabled: bool, unmatched_names: list[str], max_hints: int,
                       model_name: str, image_working,
                       box_confidence_threshold: float) -> StageResult:
    t0 = time.time()

    if not enabled:
        return StageResult.warn_result(
            stage="text_guided", data=[],
            message="Detector guiado por texto desactivado en config.yaml.",
            elapsed_seconds=time.time() - t0,
        )

    if not unmatched_names:
        return StageResult.ok_result(
            stage="text_guided", data=[],
            message="Nada pendiente de scene_hints (unmatched_by_yolo vacio); "
                    "no se activa el detector guiado por texto.",
            elapsed_seconds=time.time() - t0,
        )

    hint_names = unmatched_names[:max_hints]

    try:
        from memory_manager import model_context
        with model_context(f"owlv2:{model_name}", lambda: load_owlv2_model(model_name)) as (processor, model):
            detections = run_text_guided(processor, model, image_working, hint_names, box_confidence_threshold)
        elapsed = time.time() - t0
        return StageResult.ok_result(
            stage="text_guided", data=detections,
            message=f"{len(detections)}/{len(hint_names)} hints del prompt encontrados "
                    f"por deteccion guiada por texto.",
            elapsed_seconds=elapsed, hints_tried=hint_names,
        )
    except ImportError as e:
        return StageResult.warn_result(
            stage="text_guided", data=[],
            message=f"Dependencia opcional no instalada ({e}); se omite deteccion guiada por "
                    f"texto para: {hint_names}. Instalar con: pip install transformers",
            elapsed_seconds=time.time() - t0,
        )
    except Exception as e:
        return StageResult.warn_result(
            stage="text_guided", data=[],
            message=f"No se pudo correr el detector guiado por texto ({e}); "
                    f"probablemente sin internet para bajar pesos de Hugging Face. "
                    f"Elementos sin cubrir: {hint_names}",
            elapsed_seconds=time.time() - t0,
        )
