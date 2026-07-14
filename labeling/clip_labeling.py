"""
labeling/clip_labeling.py

Clasificación semántica de regiones a partir del prompt del usuario usando CLIP.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


class CLIPLabeler:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.processor = None

    def _load_model(self):
        if self.model is not None:
            return
        from transformers import CLIPModel, CLIPProcessor
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

    def _apply_mask_to_crop(self, image: Image.Image, bbox: tuple[int, int, int, int], mask: np.ndarray) -> Image.Image:
        x1, y1, x2, y2 = bbox
        crop = image.crop((x1, y1, x2, y2)).convert("RGBA")
        alpha = mask[y1:y2, x1:x2]
        if alpha.shape != (y2 - y1, x2 - x1):
            alpha = np.array(Image.fromarray(alpha).resize((x2 - x1, y2 - y1), resample=Image.NEAREST))
        alpha_img = Image.fromarray((alpha > 0).astype(np.uint8) * 255).convert("L")
        crop.putalpha(alpha_img)
        return crop.convert("RGB")

    def _normalize_bbox(self, bbox: tuple[int, int, int, int], image_w: int, image_h: int) -> list[float]:
        x1, y1, x2, y2 = bbox
        return [y1 / image_h, x1 / image_w, y2 / image_h, x2 / image_w]

    def label_regions(self, image_path: str, regions: list[dict], expected_elements: list[dict],
                      similarity_threshold: float = 0.22, location_hint_weight: float = 0.08) -> list[dict]:
        self._load_model()

        image = Image.open(image_path).convert("RGB")
        image_w, image_h = image.size
        labeled: list[dict] = []

        if not regions:
            return []

        if not expected_elements:
            for idx, region in enumerate(regions):
                labeled.append({
                    "id": f"unmatched_region_{idx+1}",
                    "name": f"unmatched_region_{idx+1}",
                    "label": f"unmatched_region_{idx+1}",
                    "bbox": region["bbox"],
                    "mask": region["mask"],
                    "confidence": 0.0,
                    "source": "clip_unmatched",
                })
            return labeled

        texts = [element["name"] for element in expected_elements]
        text_inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        with np.errstate(all="ignore"):
            with torch.no_grad():
                text_features = self.model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        for idx, region in enumerate(regions):
            bbox = region["bbox"]
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            crop_image = self._apply_mask_to_crop(image, bbox, region["mask"])
            inputs = self.processor(images=crop_image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            scores = (image_features @ text_features.T)[0].cpu().numpy()
            for i, element in enumerate(expected_elements):
                hint = element.get("location_hint")
                if hint:
                    norm_bbox = self._normalize_bbox(bbox, image_w, image_h)
                    from utils.location_hints import calculate_ioa
                    scores[i] += location_hint_weight * calculate_ioa(norm_bbox, hint)

            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
            matched = expected_elements[best_idx]

            if best_score >= similarity_threshold:
                labeled.append({
                    "id": f"{matched['name'].replace(' ', '_')}_{idx+1}",
                    "name": matched["name"],
                    "label": matched["name"],
                    "bbox": region["bbox"],
                    "mask": region["mask"],
                    "confidence": best_score,
                    "source": "clip",
                })
            else:
                labeled.append({
                    "id": f"unmatched_region_{idx+1}",
                    "name": f"unmatched_region_{idx+1}",
                    "label": f"unmatched_region_{idx+1}",
                    "bbox": region["bbox"],
                    "mask": region["mask"],
                    "confidence": best_score,
                    "source": "clip_unmatched",
                })

        return labeled