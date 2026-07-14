"""
export/assets_writer.py

Etapa final del pipeline (PRD seccion 6): escribe la carpeta de salida
completa para una imagen: original, background_clean.png, assets/*.png,
scene_hints.json, scene.json y report.json.
"""
from __future__ import annotations

import json
import os
import shutil

from PIL import Image

from utils.image_utils import crop_rgba_from_mask


def make_asset_filename(index: int, label: str) -> str:
    safe_label = "".join(c if c.isalnum() else "_" for c in label.strip().lower())
    safe_label = safe_label.strip("_") or "objeto"
    return f"obj_{index+1:03d}_{safe_label}.png"


def write_output(output_dir: str, image_id: str, original_image_path: str,
                  image_rgb_working, background_rgb, detections,
                  scene_hints: dict | None, scene_json_dict: dict,
                  asset_filenames: list[str], report_dict: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    assets_dir = os.path.join(output_dir, "assets")
    os.makedirs(assets_dir, exist_ok=True)

    # 1. Copia de la imagen original (formato tal cual vino)
    ext = os.path.splitext(original_image_path)[1] or ".jpg"
    shutil.copyfile(original_image_path, os.path.join(output_dir, f"original{ext}"))

    # 2. Fondo reconstruido
    background_rgb.save(os.path.join(output_dir, "background_clean.png"))

    # 3. Cada objeto recortado a PNG con canal alfa
    for i, det in enumerate(detections):
        rgba = crop_rgba_from_mask(image_rgb_working, det.mask, det.bbox)
        rgba.save(os.path.join(assets_dir, asset_filenames[i]))

    # 4. scene_hints.json (si hubo prompt)
    if scene_hints is not None:
        with open(os.path.join(output_dir, "scene_hints.json"), "w", encoding="utf-8") as f:
            json.dump(scene_hints, f, indent=2, ensure_ascii=False)

    # 5. scene.json
    with open(os.path.join(output_dir, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(scene_json_dict, f, indent=2, ensure_ascii=False)

    # 6. report.json
    with open(os.path.join(output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, ensure_ascii=False)
