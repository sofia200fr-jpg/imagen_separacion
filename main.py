#!/usr/bin/env python3
"""
main.py — punto de entrada del scene_decomposer.

Uso:
    python3 main.py                      # usa config.yaml en el cwd
    python3 main.py --config otro.yaml   # usa otro archivo de config
    python3 main.py --reset-cache        # borra cache/ antes de correr

Lee input_root/manifest.json, procesa cada imagen de punta a punta
(YOLO11-seg -> [detector guiado por texto] -> [SAM2] -> LaMa/OpenCV ->
orden de capas -> scene.json), y escribe todo en output_root/<id>/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import yaml

from pipeline import run_pipeline
from utils.logging_utils import get_logger, setup_logger

log = get_logger()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Scene Decomposer — pipeline de descomposicion de escenas")
    parser.add_argument("--config", default="config.yaml", help="Ruta al archivo de configuracion YAML")
    parser.add_argument("--reset-cache", action="store_true", help="Borra la carpeta cache/ antes de correr")
    args = parser.parse_args()

    if not os.path.isfile(args.config):
        print(f"ERROR: no se encontro el archivo de configuracion '{args.config}'", file=sys.stderr)
        sys.exit(1)

    config = load_config(args.config)

    setup_logger(level=config["logging"]["level"], log_file=config["logging"]["log_file"])

    for key in ("output_root", "cache_dir", "models_dir"):
        os.makedirs(config["paths"][key], exist_ok=True)

    if args.reset_cache and os.path.isdir(config["paths"]["cache_dir"]):
        shutil.rmtree(config["paths"]["cache_dir"])
        os.makedirs(config["paths"]["cache_dir"], exist_ok=True)
        # Desactivar resume para forzar la recreación de los outputs
        config["resume"]["enabled"] = False
        log.info("Caché reseteado y 'resume' desactivado para esta ejecución.")

    reports = run_pipeline(config)

    n_ok = sum(1 for r in reports if r.get("status") == "completed")
    n_failed = sum(1 for r in reports if r.get("status") == "failed")
    n_skipped = sum(1 for r in reports if str(r.get("status", "")).startswith("skipped"))

    print("\n" + "=" * 60)
    print(f"RESUMEN: {n_ok} completadas, {n_failed} fallidas, {n_skipped} saltadas "
          f"(de {len(reports)} entradas en el manifest)")
    print("=" * 60)

    summary_path = os.path.join(config["paths"]["output_root"], "batch_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)
    print(f"Resumen completo guardado en: {summary_path}")

    sys.exit(1 if n_failed > 0 else 0)


if __name__ == "__main__":
    main()
