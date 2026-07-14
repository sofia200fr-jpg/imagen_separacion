"""
pipeline.py

Orquestador central para la arquitectura v2.

Secuencia:
  0. parser de prompt -> scene_hints.json
  1. preprocesamiento -> imagen de trabajo
  2. YOLO11-seg persona -> detecciones de persona
  3. FastSAM -> regiones ciegas
  4. filtro de regiones -> ruido/fondo/duplicados
  5. CLIP labeler -> etiquetas semánticas por prompt
  6. fusión de regiones similares -> unificar fragmentos
  7. inpainting -> fondo limpio
  8. orden de capas -> z_index
  9. exportación -> assets + scene.json + report.json

Regla de memoria: un solo modelo cargado a la vez.
Nunca aborta el batch completo por un error en una imagen puntual.
"""
from __future__ import annotations

import os
import time
import traceback

from cache_manager import is_image_already_processed
from detection.yolo_seg import Detection, load_yolo_model, yolo_stage
from depth.depth_anything import depth_stage
from export.assets_writer import make_asset_filename, write_output
from export.scene_json import build_scene_json
from ingestion.manifest_reader import read_manifest
from ingestion.prompt_parser import parse_prompt_stage
from inpainting.lama import inpainting_stage
from labeling.clip_labeling import CLIPLabeler
from memory_manager import model_context
from ordering.heuristic_zindex import heuristic_zindex_ranks
from ordering.prompt_zindex import prompt_zindex_assignment
from segmentation.fastsam_seg import FastSAMSegmenter
from segmentation.region_filter import filter_regions
from segmentation.region_merge import merge_nearby_regions
from utils.image_utils import load_image_rgb, resize_for_working_resolution
from utils.logging_utils import get_logger
from utils.stage_result import StageResult

log = get_logger()


def _get_input_value(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _region_to_detection(region: dict) -> Detection:
    label = _get_input_value(region, "label") or _get_input_value(region, "name") or "unmatched"
    bbox = tuple(int(v) for v in _get_input_value(region, "bbox", (0, 0, 0, 0)))
    mask = _get_input_value(region, "mask")
    confidence = float(_get_input_value(region, "confidence", 0.0) or 0.0)
    source = _get_input_value(region, "source", "clip")
    return Detection(label=label, confidence=confidence, bbox=bbox, mask=mask, source=source)


def _create_unmatched_regions(regions: list[dict]) -> list[dict]:
    result = []
    for idx, region in enumerate(regions):
        label = f"unmatched_region_{idx+1:03d}"
        result.append({
            "name": label,
            "label": label,
            "bbox": region["bbox"],
            "mask": region["mask"],
            "confidence": float(region.get("confidence", 0.0) or 0.0),
            "source": "clip_unmatched",
        })
    return result


def process_single_image(entry, config: dict, output_root: str, cache_dir: str, models_dir: str) -> dict:
    """Procesa UNA imagen de punta a punta. Devuelve el dict de report.json."""
    image_id = entry.id
    t_total = time.time()
    stage_reports: list[dict] = []
    output_dir = os.path.join(output_root, image_id)

    def record(stage_result: StageResult) -> StageResult:
        stage_reports.append(stage_result.to_dict())
        return stage_result

    prompt_result = record(parse_prompt_stage(entry.prompt, image_id))
    scene_hints = prompt_result.data if prompt_result.status.value != "ERROR" else None

    image_full = load_image_rgb(entry.resolved_path)
    max_dim = config["image"]["max_working_dimension"]
    image_working, scale_up = resize_for_working_resolution(image_full, max_dim)
    working_w, working_h = image_working.size
    log.info(f"[{image_id}] Imagen cargada: {image_full.size} -> trabajo {image_working.size} (scale_up={scale_up:.3f})")

    yolo_cfg = config["models"]
    pipeline_cfg = config["pipeline"]

    with model_context(f"yolo:{yolo_cfg['yolo_path']}",
                       lambda: load_yolo_model(yolo_cfg["yolo_path"], models_dir)) as yolo_model:
        yolo_result = record(yolo_stage(
            yolo_model,
            image_working,
            pipeline_cfg["yolo_confidence_threshold"],
            allowed_class_ids=[0],
        ))
    person_detections = list(yolo_result.data or [])

    with model_context(
        f"fastsam:{yolo_cfg['fastsam_path']}",
        lambda: FastSAMSegmenter(
            model_path=os.path.join(models_dir, yolo_cfg["fastsam_path"]),
            device=yolo_cfg.get("device", "cpu"),
        )
    ) as fastsam:
        try:
            t0 = time.time()
            raw_regions = fastsam.segment_blindly(
                image_working,
                conf_threshold=pipeline_cfg["fastsam_confidence_threshold"],
                iou_threshold=pipeline_cfg["fastsam_iou_threshold"],
            )
            record(StageResult.ok_result(
                stage="fastsam", data=raw_regions,
                message=f"FastSAM detecto {len(raw_regions)} regiones.",
                elapsed_seconds=time.time() - t0,
            ))
        except Exception as e:
            record(StageResult.error_result(
                stage="fastsam", message=f"Fallo FastSAM: {e}",
                elapsed_seconds=time.time() - t0,
            ))
            raw_regions = []

    try:
        t0 = time.time()
        filtered_regions = filter_regions(
            raw_regions,
            person_detections,
            max_bg_ratio=pipeline_cfg["max_background_ratio"],
            min_area_ratio=pipeline_cfg["min_area_ratio"],
            iou_threshold=pipeline_cfg["filter_iou_threshold"],
        )
        record(StageResult.ok_result(
            stage="region_filter", data=filtered_regions,
            message=f"Filtradas {len(filtered_regions)} regiones de {len(raw_regions)}.",
            elapsed_seconds=time.time() - t0,
        ))
    except Exception as e:
        record(StageResult.error_result(
            stage="region_filter", message=f"Fallo el filtro de regiones: {e}",
            elapsed_seconds=time.time() - t0,
        ))
        filtered_regions = []

    if scene_hints and scene_hints.get("expected_elements") and pipeline_cfg["clip_enabled"]:
        try:
            t0 = time.time()
            with model_context(
                f"clip:{yolo_cfg['clip_model']}",
                lambda: CLIPLabeler(model_name=yolo_cfg["clip_model"], device=yolo_cfg.get("device", "cpu"))
            ) as clip_labeler:
                labeled_regions = clip_labeler.label_regions(
                    entry.resolved_path,
                    filtered_regions,
                    scene_hints["expected_elements"],
                    similarity_threshold=pipeline_cfg["similarity_threshold"],
                    location_hint_weight=pipeline_cfg["location_hint_weight"],
                )
            record(StageResult.ok_result(
                stage="clip_labeling", data=labeled_regions,
                message=f"CLIP etiqueto {len(labeled_regions)} regiones.",
                elapsed_seconds=time.time() - t0,
            ))
        except ImportError as e:
            record(StageResult.warn_result(
                stage="clip_labeling", data=[],
                message=f"Dependencia opcional CLIP no instalada ({e}); no se etiquetan regiones.",
                elapsed_seconds=time.time() - t0,
            ))
            labeled_regions = _create_unmatched_regions(filtered_regions)
        except Exception as e:
            record(StageResult.warn_result(
                stage="clip_labeling", data=[],
                message=f"CLIP fallo ({e}); exportando regiones sin match.",
                elapsed_seconds=time.time() - t0,
            ))
            labeled_regions = _create_unmatched_regions(filtered_regions)
    else:
        labeled_regions = _create_unmatched_regions(filtered_regions)
        record(StageResult.ok_result(
            stage="clip_labeling", data=labeled_regions,
            message=("No hay prompt o CLIP desactivado; se exportan como unmatched."
                     if filtered_regions else "No hay regiones para etiquetar."),
            elapsed_seconds=0.0,
        ))

    try:
        t0 = time.time()
        merged_regions = merge_nearby_regions(
            labeled_regions,
            distance_threshold_pct=pipeline_cfg["merge_distance_pct"],
            image_w=working_w,
            image_h=working_h,
        ) if pipeline_cfg["merge_enabled"] else labeled_regions
        record(StageResult.ok_result(
            stage="region_merge", data=merged_regions,
            message=f"{len(merged_regions)} regiones finales despues de fusionar.",
            elapsed_seconds=time.time() - t0,
        ))
    except Exception as e:
        record(StageResult.error_result(
            stage="region_merge", message=f"Fallo merge de regiones: {e}",
            elapsed_seconds=time.time() - t0,
        ))
        merged_regions = labeled_regions

    final_detections = person_detections + [_region_to_detection(region) for region in merged_regions]

    inp_cfg = config["inpainting"]
    masks = [d.mask for d in final_detections]
    inpaint_result = record(inpainting_stage(
        backend=inp_cfg["backend"],
        image_rgb=image_working,
        masks=masks,
        opencv_method=inp_cfg["opencv_method"],
        opencv_dilate_px=inp_cfg["opencv_dilate_px"],
        lama_model_name=inp_cfg["lama_model"],
    ))
    background_rgb = inpaint_result.data if inpaint_result.data is not None else image_working

    ord_cfg = config["ordering"]
    depth_cfg = config["depth"]
    depth_result = record(depth_stage(depth_cfg["enabled"], depth_cfg["model"], image_working, final_detections))

    if scene_hints and ord_cfg["use_prompt_hints"] and scene_hints.get("expected_elements"):
        z_indices, z_sources, matched_names = prompt_zindex_assignment(
            final_detections, scene_hints["expected_elements"], working_w, working_h,
        )
    elif depth_result.data:
        items = sorted(range(len(final_detections)), key=lambda i: depth_result.data.get(i, 0.0))
        z_indices = [0] * len(final_detections)
        for z, idx in enumerate(items):
            z_indices[idx] = z
        z_sources = ["depth_model"] * len(final_detections)
    else:
        z_indices = heuristic_zindex_ranks(final_detections, working_w, working_h)
        z_sources = ["heuristic"] * len(final_detections)

    asset_filenames = [make_asset_filename(i, d.label) for i, d in enumerate(final_detections)]
    scene_dict = build_scene_json(
        image_id=image_id,
        source_image_name=f"original{os.path.splitext(entry.resolved_path)[1]}",
        background_name="background_clean.png",
        canvas_w=working_w,
        canvas_h=working_h,
        detections=final_detections,
        asset_filenames=asset_filenames,
        z_indices=z_indices,
        z_sources=z_sources,
    )

    total_elapsed = time.time() - t_total
    n_expected = len(scene_hints["expected_elements"]) if scene_hints else None
    n_found = len(final_detections)
    report = {
        "id": image_id,
        "status": "completed",
        "total_elapsed_seconds": round(total_elapsed, 3),
        "n_objects_detected": n_found,
        "n_objects_from_yolo": sum(1 for d in final_detections if d.source == "yolo"),
        "n_objects_from_clip": sum(1 for d in final_detections if d.source.startswith("clip")),
        "n_expected_from_prompt": n_expected,
        "working_resolution": {"width": working_w, "height": working_h},
        "original_resolution": {"width": image_full.size[0], "height": image_full.size[1]},
        "stages": stage_reports,
        "warnings": [s["message"] for s in stage_reports if s["status"] == "WARNING"],
    }

    write_output(
        output_dir=output_dir,
        image_id=image_id,
        original_image_path=entry.resolved_path,
        image_rgb_working=image_working,
        background_rgb=background_rgb,
        detections=final_detections,
        scene_hints=scene_hints,
        scene_json_dict=scene_dict,
        asset_filenames=asset_filenames,
        report_dict=report,
    )

    log.info(f"[{image_id}] Completado en {total_elapsed:.2f}s — {n_found} objetos, {len(report['warnings'])} advertencias.")
    return report


def run_pipeline(config: dict) -> list[dict]:
    input_root = config["paths"]["input_root"]
    output_root = config["paths"]["output_root"]
    cache_dir = config["paths"]["cache_dir"]
    models_dir = config["paths"]["models_dir"]
    resume_enabled = config["resume"]["enabled"]

    entries = read_manifest(input_root)
    reports: list[dict] = []

    for entry in entries:
        if not entry.valid:
            log.warning(f"[manifest] Saltando '{entry.id}': {entry.invalid_reason}")
            reports.append({"id": entry.id, "status": "skipped_invalid_manifest_entry", "reason": entry.invalid_reason})
            continue

        if resume_enabled and is_image_already_processed(output_root, entry.id):
            log.info(f"[{entry.id}] Ya procesada (resume activo); se salta.")
            reports.append({"id": entry.id, "status": "skipped_already_done"})
            continue

        try:
            report = process_single_image(entry, config, output_root, cache_dir, models_dir)
            reports.append(report)
        except Exception as e:
            log.error(f"[{entry.id}] ERROR fatal procesando la imagen: {e}")
            log.error(traceback.format_exc())
            reports.append({"id": entry.id, "status": "failed", "error": str(e)})

    return reports
