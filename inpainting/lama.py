"""
inpainting/lama.py

Etapa 6 del pipeline (PRD seccion 3/4): reconstruccion del fondo.

Dos backends:
  - "opencv": rapido (segundos), usa cv2.inpaint (Telea o Navier-Stokes).
    Es el default en config.yaml — cumple el requisito de VELOCIDAD del PRD.
  - "lama": mejor calidad para texturas complejas, mas pesado. Si falla la
    carga (paquete no instalado / sin internet para pesos), el pipeline cae
    automaticamente a "opencv" y lo deja registrado en report.json — nunca
    aborta el batch por esto.
"""
from __future__ import annotations

import time

import numpy as np
from PIL import Image

from utils.image_utils import dilate_mask
from utils.stage_result import StageResult


def _union_mask(image_shape: tuple[int, int], masks: list[np.ndarray], dilate_px: int) -> np.ndarray:
    h, w = image_shape
    union = np.zeros((h, w), dtype=np.uint8)
    for m in masks:
        union = np.maximum(union, m)
    if dilate_px > 0:
        union = dilate_mask(union, dilate_px)
    return union


def inpaint_opencv(image_rgb: Image.Image, masks: list[np.ndarray],
                    method: str = "telea", dilate_px: int = 6) -> Image.Image:
    import cv2
    img_array = np.array(image_rgb)
    h, w = img_array.shape[:2]
    union = _union_mask((h, w), masks, dilate_px)

    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    result_bgr = cv2.inpaint(bgr, union, inpaintRadius=5, flags=flag)
    result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(result_rgb)


def load_lama_model(model_name: str):
    """Requiere el paquete `simple-lama-inpainting` (auto-descarga pesos)."""
    from simple_lama_inpainting import SimpleLama
    return SimpleLama()


def inpaint_lama(lama_model, image_rgb: Image.Image, masks: list[np.ndarray],
                  dilate_px: int = 6) -> Image.Image:
    img_array = np.array(image_rgb)
    h, w = img_array.shape[:2]
    union = _union_mask((h, w), masks, dilate_px)
    mask_img = Image.fromarray(union).convert("L")
    result = lama_model(image_rgb, mask_img)
    if not isinstance(result, Image.Image):
        result = Image.fromarray(np.array(result))
    return result.convert("RGB")


def inpainting_stage(backend: str, image_rgb: Image.Image, masks: list[np.ndarray],
                      opencv_method: str, opencv_dilate_px: int,
                      lama_model_name: str) -> StageResult:
    t0 = time.time()

    if not masks:
        return StageResult.ok_result(
            stage="inpainting", data=image_rgb,
            message="Sin objetos detectados; el fondo se guarda igual a la imagen original.",
            elapsed_seconds=time.time() - t0, backend_used="none",
        )

    if backend == "lama":
        try:
            from memory_manager import model_context
            with model_context(f"lama:{lama_model_name}", lambda: load_lama_model(lama_model_name)) as lama_model:
                result = inpaint_lama(lama_model, image_rgb, masks, opencv_dilate_px)
            return StageResult.ok_result(
                stage="inpainting", data=result,
                message="Fondo reconstruido con LaMa.",
                elapsed_seconds=time.time() - t0, backend_used="lama",
            )
        except Exception as e:
            # Fallback automatico a opencv, documentado (PRD 4: LaMa puede fallar
            # por falta de internet/RAM; nunca debe tumbar el batch).
            t_fallback = time.time()
            result = inpaint_opencv(image_rgb, masks, opencv_method, opencv_dilate_px)
            return StageResult.warn_result(
                stage="inpainting", data=result,
                message=f"LaMa fallo ({e}); se uso fallback automatico a OpenCV ({opencv_method}).",
                elapsed_seconds=time.time() - t0, backend_used="opencv_fallback",
            )

    # backend == "opencv" (default, rapido)
    try:
        result = inpaint_opencv(image_rgb, masks, opencv_method, opencv_dilate_px)
        return StageResult.ok_result(
            stage="inpainting", data=result,
            message=f"Fondo reconstruido con OpenCV ({opencv_method}).",
            elapsed_seconds=time.time() - t0, backend_used="opencv",
        )
    except Exception as e:
        return StageResult.error_result(
            stage="inpainting", message=f"Fallo inpainting OpenCV: {e}",
            elapsed_seconds=time.time() - t0,
        )
