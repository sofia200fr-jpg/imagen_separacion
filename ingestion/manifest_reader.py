"""
ingestion/manifest_reader.py

Lee input_root/manifest.json (PRD seccion 2.3): un array de objetos
{ id, prompt, path }. Valida el esquema minimo, resuelve `path` contra
`input_root`, y devuelve una lista de ManifestEntry listas para procesar.

No aborta todo el batch si UNA entrada esta mal formada: la marca como
invalida con un motivo, y el resto sigue.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from utils.logging_utils import get_logger

log = get_logger()


@dataclass
class ManifestEntry:
    id: str
    prompt: Optional[str]
    path: str                 # relativo, tal como viene en el manifest
    resolved_path: str        # absoluto/resuelto contra input_root
    valid: bool
    invalid_reason: Optional[str] = None


def read_manifest(input_root: str) -> list[ManifestEntry]:
    manifest_path = os.path.join(input_root, "manifest.json")
    entries: list[ManifestEntry] = []

    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            f"No se encontro manifest.json en '{input_root}'. "
            f"Se esperaba un array [{{id, prompt, path}}, ...] en {manifest_path}"
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError("manifest.json debe ser un array JSON en la raiz.")

    seen_ids = set()
    for i, item in enumerate(raw):
        img_id = item.get("id") if isinstance(item, dict) else None
        rel_path = item.get("path") if isinstance(item, dict) else None
        prompt = item.get("prompt") if isinstance(item, dict) else None

        if not img_id:
            entries.append(ManifestEntry(
                id=f"__invalid_{i}", prompt=prompt, path=rel_path or "",
                resolved_path="", valid=False,
                invalid_reason="falta el campo 'id'",
            ))
            continue

        if img_id in seen_ids:
            entries.append(ManifestEntry(
                id=img_id, prompt=prompt, path=rel_path or "",
                resolved_path="", valid=False,
                invalid_reason="id duplicado en manifest.json",
            ))
            continue
        seen_ids.add(img_id)

        if not rel_path:
            entries.append(ManifestEntry(
                id=img_id, prompt=prompt, path="", resolved_path="",
                valid=False, invalid_reason="falta el campo 'path'",
            ))
            continue

        resolved = os.path.normpath(os.path.join(input_root, rel_path))
        if not os.path.isfile(resolved):
            entries.append(ManifestEntry(
                id=img_id, prompt=prompt, path=rel_path, resolved_path=resolved,
                valid=False, invalid_reason=f"archivo no encontrado: {resolved}",
            ))
            continue

        if not prompt or not str(prompt).strip():
            log.warning(f"[manifest] '{img_id}' no trae 'prompt' (o esta vacio); "
                        f"se procesara en modo deteccion ciega (sin scene_hints).")

        entries.append(ManifestEntry(
            id=img_id, prompt=prompt, path=rel_path, resolved_path=resolved,
            valid=True,
        ))

    n_valid = sum(1 for e in entries if e.valid)
    log.info(f"[manifest] {n_valid}/{len(entries)} entradas validas en {manifest_path}")
    return entries
