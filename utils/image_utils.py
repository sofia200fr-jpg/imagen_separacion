"""
Utilidades de imagen compartidas por el pipeline.

Todo lo que toca pixeles (carga, normalizacion EXIF, reescalado de trabajo,
recorte a PNG con alfa desde una mascara, dilatacion de mascara, calculo de
porcentajes sobre el lienzo, solape entre cajas) vive aca para que el resto
de los modulos no dependa directamente de PIL/OpenCV/numpy.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def load_image_rgb(path: str) -> Image.Image:
    """Carga una imagen, aplica la orientacion EXIF y la normaliza a RGB."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def resize_for_working_resolution(img: Image.Image, max_dim: int) -> tuple[Image.Image, float]:
    """
    Reescala la imagen para que su lado mas largo no supere max_dim.
    Devuelve (imagen_reescalada, factor_de_escala) donde factor_de_escala
    es el numero por el que hay que MULTIPLICAR coordenadas en la imagen
    de trabajo para volver a la resolucion original.
    """
    w, h = img.size
    longest = max(w, h)
    if longest <= max_dim:
        return img, 1.0
    scale_down = max_dim / float(longest)
    new_w, new_h = max(1, round(w * scale_down)), max(1, round(h * scale_down))
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    scale_up = 1.0 / scale_down  # para volver a coords originales
    return resized, scale_up


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    """Dilata una mascara binaria (uint8, 0/255) por `px` pixeles."""
    if px <= 0:
        return mask
    import cv2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    return cv2.dilate(mask, kernel, iterations=1)


def mask_to_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """bbox (x1,y1,x2,y2) a partir de una mascara binaria. None si la mascara esta vacia."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_rgba_from_mask(img_rgb: Image.Image, mask: np.ndarray, bbox: tuple[int, int, int, int]) -> Image.Image:
    """
    Recorta img_rgb a `bbox` y le aplica `mask` (misma resolucion que img_rgb)
    como canal alfa. Devuelve una imagen RGBA recortada al tamano del bbox.
    """
    x1, y1, x2, y2 = bbox
    region = img_rgb.crop((x1, y1, x2, y2)).convert("RGBA")
    alpha = mask[y1:y2, x1:x2]
    alpha_img = Image.fromarray(alpha).convert("L")
    r, g, b, _ = region.split()
    return Image.merge("RGBA", (r, g, b, alpha_img))


def bbox_to_percent(bbox: tuple[int, int, int, int], canvas_w: int, canvas_h: int) -> dict:
    x1, y1, x2, y2 = bbox
    return {
        "x": round(100.0 * x1 / canvas_w, 2),
        "y": round(100.0 * y1 / canvas_h, 2),
        "width": round(100.0 * (x2 - x1) / canvas_w, 2),
        "height": round(100.0 * (y2 - y1) / canvas_h, 2),
    }


def bbox_center_percent(bbox: tuple[int, int, int, int], canvas_w: int, canvas_h: int) -> dict:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return {
        "x": round(100.0 * cx / canvas_w, 2),
        "y": round(100.0 * cy / canvas_h, 2),
    }


def bbox_area(bbox: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def bbox_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Que fraccion del area de `a` esta cubierta por `b`. 0..1."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = bbox_area(a)
    if area_a == 0:
        return 0.0
    return inter / area_a


def scale_bbox(bbox: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (round(x1 * scale), round(y1 * scale), round(x2 * scale), round(y2 * scale))


def scale_mask_to(mask: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    import cv2
    return cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
