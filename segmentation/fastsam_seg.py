"""
segmentation/fastsam_seg.py

Segmentación ciega global usando FastSAM.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class FastSAMRegion:
    id: str
    bbox: tuple[int, int, int, int]
    mask: np.ndarray
    area_ratio: float
    source: str = "fastsam"


class FastSAMSegmenter:
    def __init__(self, model_path: str = "FastSAM-s.pt", device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        self.model = None

    def _load_model(self):
        if self.model is None:
            from ultralytics import FastSAM
            self.model = FastSAM(self.model_path)

    def segment_blindly(self, image: str | Image.Image, conf_threshold: float = 0.25,
                        iou_threshold: float = 0.7) -> list[dict[str, Any]]:
        self._load_model()

        if isinstance(image, str):
            image_pil = Image.open(image).convert("RGB")
            source = image
        else:
            image_pil = image
            source = np.array(image)

        w, h = image_pil.size

        results = self.model(
            source=source,
            device=self.device,
            retina_masks=True,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False,
        )

        if not results or results[0].masks is None:
            return []

        masks_data = results[0].masks.data.cpu().numpy()
        boxes = results[0].boxes.xyxyn.cpu().numpy()

        regions: list[dict[str, Any]] = []
        for i, mask in enumerate(masks_data):
            # FastSAM devuelve mascaras 0..1 o booleanas.
            mask_bin = (mask > 0.5).astype(np.uint8) * 255
            ymin_n, xmin_n, ymax_n, xmax_n = boxes[i]
            x1 = max(0, int(round(xmin_n * w)))
            y1 = max(0, int(round(ymin_n * h)))
            x2 = min(w, int(round(xmax_n * w)))
            y2 = min(h, int(round(ymax_n * h)))
            if x2 <= x1 or y2 <= y1:
                continue
            area_ratio = float(mask_bin.sum()) / float(w * h)

            regions.append({
                "id": f"fastsam_region_{i}",
                "bbox": (x1, y1, x2, y2),
                "mask": mask_bin,
                "area_ratio": area_ratio,
                "source": "fastsam",
            })

        return regions