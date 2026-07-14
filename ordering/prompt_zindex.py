"""
ordering/prompt_zindex.py

Etapa 7 del pipeline (PRD seccion 3/4/6): usa scene_hints.json (generado del
prompt de Nano Banana) como fuente PRIMARIA de z-index cuando existe. Cada
deteccion se empareja con el `expected_element` mas probable:

  - Detecciones "text_guided": el label YA es el nombre del hint (se disparo
    justamente para ese hint) -> match directo por nombre.
  - Detecciones "yolo": se busca entre los hints cuyo `matched_coco_class`
    coincide con el label COCO detectado; si hay varios candidatos del mismo
    tipo (ej. dos guitarras), se desempata por cercania de ubicacion
    (location_hint del prompt vs. posicion real del bbox).

Los objetos que no matchean ningun hint (o cuando no hay prompt) caen a la
heuristica (tamano + posicion). Dentro de un mismo tier de prompt (mismo
suggested_z_index), se usa el score heuristico como desempate para dar un
orden fino y determinista.
"""
from __future__ import annotations

from utils.image_utils import bbox_center_percent
from ordering.heuristic_zindex import compute_heuristic_scores

_LOCATION_TO_XY = {
    "centro": (50, 50), "arriba": (50, 15), "abajo": (50, 85),
    "izquierda": (15, 50), "derecha": (85, 50),
    "arriba izquierda": (15, 15), "arriba derecha": (85, 15),
    "abajo izquierda": (15, 85), "abajo derecha": (85, 85),
    "dispersa": (50, 50), "sin_ubicacion": (50, 50),
}


def _location_distance(location_hint: str, center_percent: dict) -> float:
    hx, hy = _LOCATION_TO_XY.get(location_hint, (50, 50))
    dx = center_percent["x"] - hx
    dy = center_percent["y"] - hy
    return (dx * dx + dy * dy) ** 0.5


def match_detections_to_hints(detections, expected_elements, canvas_w: int, canvas_h: int):
    """
    Devuelve una lista paralela a `detections` de:
      (suggested_z_index_or_None, matched_hint_name_or_None)
    """
    # Pool de hints validos como objetos recortables (excluye fondo, z=-1)
    pool = [el for el in expected_elements if el.get("suggested_z_index", -1) >= 0]
    used_hint_indices = set()

    matches = []
    for det in detections:
        best_idx = None

        if det.source == "text_guided":
            for i, hint in enumerate(pool):
                if i in used_hint_indices:
                    continue
                if hint["name"].strip().lower() == det.label.strip().lower():
                    best_idx = i
                    break
        else:  # yolo
            center = bbox_center_percent(det.bbox, canvas_w, canvas_h)
            candidates = [
                i for i, hint in enumerate(pool)
                if i not in used_hint_indices and hint.get("matched_coco_class") == det.label
            ]
            if len(candidates) == 1:
                best_idx = candidates[0]
            elif len(candidates) > 1:
                # Desempate por cercania entre location_hint del prompt y
                # la posicion real del bbox detectado.
                best_idx = min(
                    candidates,
                    key=lambda i: _location_distance(pool[i]["location_hint"], center),
                )

        if best_idx is not None:
            used_hint_indices.add(best_idx)
            matches.append((pool[best_idx]["suggested_z_index"], pool[best_idx]["name"]))
        else:
            matches.append((None, None))

    return matches


def prompt_zindex_assignment(detections, expected_elements, canvas_w: int, canvas_h: int):
    """
    Devuelve (z_index_list, z_index_source_list, matched_hint_name_list),
    todas paralelas a `detections`.

    z_index final = suggested_z_index_del_prompt * 1000 + rank_heuristico_dentro_del_tier
    (esto preserva el orden de capas por macro-grupo del prompt, y usa la
    heuristica solo como desempate FINO dentro del mismo grupo — nunca al reves).
    Los objetos sin match de prompt quedan en su propio "tier" heuristico
    puro, intercalado por score relativo.
    """
    if not detections:
        return [], [], []

    matches = match_detections_to_hints(detections, expected_elements, canvas_w, canvas_h)
    heuristic_scores = compute_heuristic_scores(detections, canvas_w, canvas_h)

    tiers: dict[int | str, list[int]] = {}
    for i, (tier, _name) in enumerate(matches):
        key = tier if tier is not None else "no_hint"
        tiers.setdefault(key, []).append(i)

    z_index_final = [0] * len(detections)
    z_source_final = [""] * len(detections)

    # Tiers con prompt: ordenados por su tier numerico (0,1,2,...)
    numeric_tiers = sorted([k for k in tiers if k != "no_hint"])
    # Tier "no_hint" se ubica intercalado segun su score heuristico global
    # promedio, comparado contra el promedio de cada tier numerico.
    no_hint_indices = tiers.get("no_hint", [])

    base = 0
    all_keys_ordered = []
    if no_hint_indices and numeric_tiers:
        avg_no_hint = sum(heuristic_scores[i] for i in no_hint_indices) / len(no_hint_indices)
        inserted = False
        for k in numeric_tiers:
            idxs = tiers[k]
            avg_tier = sum(heuristic_scores[i] for i in idxs) / len(idxs)
            if not inserted and avg_no_hint < avg_tier:
                all_keys_ordered.append("no_hint")
                inserted = True
            all_keys_ordered.append(k)
        if not inserted:
            all_keys_ordered.append("no_hint")
    elif no_hint_indices:
        all_keys_ordered = ["no_hint"]
    else:
        all_keys_ordered = numeric_tiers

    for key in all_keys_ordered:
        idxs = tiers[key]
        idxs_sorted = sorted(idxs, key=lambda i: heuristic_scores[i])
        for rank, i in enumerate(idxs_sorted):
            z_index_final[i] = base + rank
            z_source_final[i] = "prompt_hint" if key != "no_hint" else "heuristic"
        base += len(idxs_sorted)

    matched_names = [m[1] for m in matches]
    return z_index_final, z_source_final, matched_names
