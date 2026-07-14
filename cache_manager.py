"""
cache_manager.py

Reanudabilidad por imagen (PRD seccion 7.2): si el proceso de una imagen
falla en una etapa pesada (YOLO, text_guided, sam2, inpainting), no se
reprocesan las etapas anteriores ya completadas. El estado vive en
cache_dir/<image_id>/stage_status.json + pickles de los resultados
intermedios pesados.

Nivel pragmatico elegido: si `output/<image_id>/report.json` existe y
marca la imagen como completada exitosamente, se saltea por completo
(no se reprocesa). Si no esta completa, se reintenta desde cero esa
imagen puntual (las etapas son rapidas en modo default salvo YOLO/LaMa,
que son las que mas tiempo consumen y las que mas frecuentemente pueden
fallar por falta de RAM/red) -- pero se deja la infraestructura de cache
por-etapa lista para uso mas fino si se activan SAM2/text_guided/LaMa
(las etapas realmente pesadas).
"""
from __future__ import annotations

import json
import os
import pickle


class ImageCache:
    def __init__(self, cache_dir: str, image_id: str):
        self.dir = os.path.join(cache_dir, image_id)
        os.makedirs(self.dir, exist_ok=True)
        self.status_path = os.path.join(self.dir, "stage_status.json")

    def _load_status(self) -> dict:
        if os.path.isfile(self.status_path):
            with open(self.status_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_status(self, status: dict) -> None:
        with open(self.status_path, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)

    def is_stage_done(self, stage: str) -> bool:
        return self._load_status().get(stage) == "done"

    def mark_stage_done(self, stage: str) -> None:
        status = self._load_status()
        status[stage] = "done"
        self._save_status(status)

    def save_data(self, stage: str, data) -> None:
        path = os.path.join(self.dir, f"{stage}.pkl")
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load_data(self, stage: str):
        path = os.path.join(self.dir, f"{stage}.pkl")
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def reset(self) -> None:
        import shutil
        if os.path.isdir(self.dir):
            shutil.rmtree(self.dir)
        os.makedirs(self.dir, exist_ok=True)


def is_image_already_processed(output_root: str, image_id: str) -> bool:
    """Nivel de resume simple y robusto: si ya existe un report.json con
    status 'completed' para esta imagen, no se reprocesa."""
    report_path = os.path.join(output_root, image_id, "report.json")
    if not os.path.isfile(report_path):
        return False
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        return report.get("status") == "completed"
    except (json.JSONDecodeError, OSError):
        return False
