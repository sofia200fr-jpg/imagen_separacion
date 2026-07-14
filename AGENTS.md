# AI Agent Guide for `scene_decomposer`

## Purpose
This repo is a CPU-first image scene decomposition pipeline that converts a single input image into layered PNG assets, a cleaned background, and a `scene.json` ready for animation.

## How to run
- Create and activate a Python virtual environment.
- Install core dependencies:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  ```
- Run the pipeline:
  ```bash
  python3 main.py
  ```
- Alternate options:
  ```bash
  python3 main.py --config another_config.yaml
  python3 main.py --reset-cache
  ```

## Key files and directories
- `main.py`: entry point. loads `config.yaml`, creates folders, optionally resets cache, and invokes `pipeline.run_pipeline()`.
- `pipeline.py`: central orchestrator for the full image pipeline and error handling.
- `config.yaml`: runtime configuration for image resolution, detection, segmentation, inpainting, depth, ordering, logging, and resume behavior.
- `requirements.txt`: required Python packages plus optional capabilities commented out.
- `PRD.md`: primary design document, architecture decisions, and constraints.
- `README.md`: user-facing usage instructions and project overview.

Subdirectories:
- `ingestion/`: `manifest_reader.py`, `prompt_parser.py`
- `detection/`: `yolo_seg.py`, `text_guided.py`
- `segmentation/`: `fastsam_seg.py`, `sam2_refine.py`
- `labeling/`: `clip_labeling.py`
- `inpainting/`: `lama.py`
- `depth/`: `depth_anything.py`
- `ordering/`: `heuristic_zindex.py`, `prompt_zindex.py`
- `export/`: `assets_writer.py`, `scene_json.py`
- `utils/`: logging, image utilities, stage reporting

## Important conventions
- The pipeline is designed for CPU/low-RAM execution. Avoid adding GPU-only or heavy parallel model-loading behavior unless explicitly gated by config.
- The core pipeline should preserve the rule: "one model loaded in RAM at a time." This is enforced by `memory_manager.model_context`.
- The current v2 pipeline uses:
  - `detection/yolo_seg.py` for person-only YOLO detections
  - `segmentation/fastsam_seg.py` for blind FastSAM region discovery
  - `labeling/clip_labeling.py` for CLIP-based semantic match against prompt elements
  - `segmentation/region_filter.py` and `segmentation/region_merge.py` for region cleanup and fusion
- `text_guided.py` remains in the repo for legacy compatibility but is not part of the default v2 execution path.
- Input images are assumed to be 16:9 in v1. The code does not validate or correct aspect ratio; relative positions are computed in percentage space.
- Optional features degrade gracefully:
  - `pipeline.clip_enabled`
  - `segmentation.sam2_refine.enabled`
  - `inpainting.backend` may fallback to OpenCV if LaMa is unavailable
  - `depth.enabled`
- `manifest.json` is the single source of truth for input images. Each entry must include `id`, `path`, and optionally `prompt`.
- The pipeline is resilient to per-image failures. One image error should not abort the batch.

## What AI agents should do
- Prefer editing `config.yaml` for runtime behavior changes instead of hardcoding values.
- Keep changes small and consistent with the existing sequential pipeline.
- If adding new optional dependencies, ensure the pipeline still works without them and logs warnings instead of crashing.
- Use `README.md` and `PRD.md` for domain context rather than duplicating design rationale.

## Notes for debugging
- A completed image is skipped on rerun when `resume.enabled` is true and the output folder already contains `report.json` with a `completed` status.
- `output/img_xxx/` contains the runtime artifacts and is the best place to verify end-to-end behavior.
- `report.json` includes stage reports, warnings, and the status of optional stages.

## Missing or absent project artifacts
- No dedicated test suite or test runner is present in the repo root.
- There is no existing `.github/copilot-instructions.md` or `AGENTS.md` in the repository.

## Useful links
- `README.md`
- `PRD.md`
- `config.yaml`
- `requirements.txt`
