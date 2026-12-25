"""ZoeDepth wrapper: метрическая глубина из одного RGB-кадра."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image


@dataclass
class DepthResult:
    depth_map: np.ndarray  # (H, W) float32, метры
    confidence: float
    source: str


class DepthEstimator:
    def __init__(self, model_name: str = "ZoeD_NK", device: str = "cuda"):
        self.device = device
        self.source = f"zoedepth_{model_name}"
        # ZoeDepth тащится через torch.hub.
        self._model = torch.hub.load(
            "isl-org/ZoeDepth", model_name, pretrained=True, trust_repo=True
        )
        self._model.to(device)
        self._model.eval()

    @torch.inference_mode()
    def estimate(self, image_rgb: np.ndarray) -> DepthResult:
        pil = Image.fromarray(image_rgb)
        depth = self._model.infer_pil(pil)  # numpy (H, W) метры

        depth = np.asarray(depth, dtype=np.float32)
        # confidence: обратная нормализованная дисперсия в депте (грубая эвристика).
        valid = np.isfinite(depth)
        if not valid.any():
            raise RuntimeError("ZoeDepth вернул полностью невалидную карту глубины")

        d = depth[valid]
        std_norm = float(d.std() / (d.mean() + 1e-6))
        conf = float(np.clip(1.0 - std_norm, 0.0, 1.0))

        return DepthResult(depth_map=depth, confidence=conf, source=self.source)
