"""
segmentation/sam2_refine.py

Etapa 4 del pipeline (PRD seccion 3/4, OPCIONAL): refinamiento de bordes con
SAM2 Hiera Tiny, aplicado SOLO sobre las cajas ya detectadas (no sobre toda
la imagen). Desactivado por defecto en config.yaml (sam2 no es un paquete
trivial de instalar via pip). Si esta activado pero falla la carga, degrada
a WARNING y se conservan las mascaras originales de YOLO/text_guided.
"""
from __future__ import annotations

import time

import numpy as np

from detection.yolo_seg import Detection
from utils.stage_result import StageResult


def load_sam2_model(checkpoint: str, models_dir: str):
    """Requiere el paquete `sam2` (Meta AI). No trivial via pip estandar."""
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    import os

    ckpt_path = os.path.join(models_dir, checkpoint)
    sam2_model = build_sam2("sam2_hiera_t.yaml", ckpt_path, device="cpu")
    return SAM2ImagePredictor(sam2_model)


def refine_with_sam2(predictor, image_working, detections: list[Detection]) -> list[Detection]:
    img_array = np.array(image_working)
    predictor.set_image(img_array)

    refined = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        masks, scores, _ = predictor.predict(box=np.array([x1, y1, x2, y2]), multimask_output=False)
        if masks is not None and len(masks) > 0:
            mask_bin = (masks[0] > 0.5).astype(np.uint8) * 255
            refined.append(Detection(
                label=det.label, confidence=det.confidence, bbox=det.bbox,
                mask=mask_bin, source=det.source,
            ))
        else:
            refined.append(det)
    return refined


def sam2_stage(enabled: bool, checkpoint: str, models_dir: str,
               image_working, detections: list[Detection]) -> StageResult:
    t0 = time.time()

    if not enabled:
        return StageResult.ok_result(
            stage="sam2_refine", data=detections,
            message="SAM2 desactivado (config.yaml); se usan las mascaras de deteccion tal cual.",
            elapsed_seconds=time.time() - t0,
        )

    if not detections:
        return StageResult.ok_result(
            stage="sam2_refine", data=detections,
            message="Sin detecciones que refinar.",
            elapsed_seconds=time.time() - t0,
        )

    try:
        from memory_manager import model_context
        with model_context("sam2_hiera_tiny", lambda: load_sam2_model(checkpoint, models_dir)) as predictor:
            refined = refine_with_sam2(predictor, image_working, detections)
        return StageResult.ok_result(
            stage="sam2_refine", data=refined,
            message=f"Bordes refinados con SAM2 para {len(refined)} objetos.",
            elapsed_seconds=time.time() - t0,
        )
    except ImportError as e:
        return StageResult.warn_result(
            stage="sam2_refine", data=detections,
            message=f"Paquete 'sam2' no instalado ({e}); se conservan mascaras originales.",
            elapsed_seconds=time.time() - t0,
        )
    except Exception as e:
        return StageResult.warn_result(
            stage="sam2_refine", data=detections,
            message=f"Fallo SAM2 ({e}); se conservan mascaras originales.",
            elapsed_seconds=time.time() - t0,
        )
