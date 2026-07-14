"""
export/scene_json.py

Etapa 8 del pipeline (PRD seccion 6): construye el dict scene.json con el
esquema EXACTO documentado, incluyendo bbox en px y en %, centro en %,
z_index + z_index_source, y estimacion de oclusion (solape de bboxes con
el objeto de menor z_index marcado como parcialmente tapado).
"""
from __future__ import annotations

from utils.image_utils import bbox_to_percent, bbox_center_percent, bbox_overlap_ratio

OCCLUSION_OVERLAP_THRESHOLD = 0.35  # % del area propia cubierta por otro objeto de mayor z


def estimate_occlusion(detections, z_indices: list[int]) -> list[bool]:
    n = len(detections)
    occluded = [False] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if z_indices[j] <= z_indices[i]:
                continue  # j no esta "delante" de i
            overlap = bbox_overlap_ratio(detections[i].bbox, detections[j].bbox)
            if overlap >= OCCLUSION_OVERLAP_THRESHOLD:
                occluded[i] = True
                break
    return occluded


def build_scene_json(image_id: str, source_image_name: str, background_name: str,
                      canvas_w: int, canvas_h: int, detections, asset_filenames: list[str],
                      z_indices: list[int], z_sources: list[str]) -> dict:
    occluded = estimate_occlusion(detections, z_indices)

    objects = []
    for i, det in enumerate(detections):
        objects.append({
            "id": f"obj_{i+1:03d}",
            "label": det.label,
            "confidence": round(float(det.confidence), 4),
            "source": det.source,
            "file": f"assets/{asset_filenames[i]}",
            "bbox_px": list(det.bbox),
            "position_percent": bbox_to_percent(det.bbox, canvas_w, canvas_h),
            "center_percent": bbox_center_percent(det.bbox, canvas_w, canvas_h),
            "z_index": int(z_indices[i]),
            "z_index_source": z_sources[i],
            "occlusion_estimated": bool(occluded[i]),
        })

    # De adelante hacia atras no importa el orden en el array; se ordena por
    # z_index ascendente para que sea legible/facil de recorrer al animar.
    objects.sort(key=lambda o: o["z_index"])

    return {
        "id": image_id,
        "source_image": source_image_name,
        "aspect_ratio": "16:9",
        "canvas": {"width": canvas_w, "height": canvas_h},
        "background": background_name,
        "objects": objects,
    }
