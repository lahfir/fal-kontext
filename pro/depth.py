"""Depth estimation helpers for Kontext Loops PRO."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

try:  # optional heavy deps
    import torch
except Exception:  # pragma: no cover - optional
    torch = None


@dataclass
class DepthResult:
    map: np.ndarray
    normalized: np.ndarray
    provider: str


class DepthEstimator:
    def __init__(self) -> None:
        self._model = None
        self._transform = None
        self._device = None
        self._ready = False
        if torch is None:
            return
        try:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
            self._model.to(self._device)
            self._model.eval()
            transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
            self._transform = transforms.small_transform
            self._ready = True
        except Exception:
            self._model = None
            self._transform = None
            self._ready = False

    @property
    def is_ready(self) -> bool:
        return bool(self._ready)

    def __call__(self, image: Image.Image) -> DepthResult:
        if not self.is_ready:
            return DepthResult(
                map=self._simple_depth(image),
                normalized=self._simple_depth(image),
                provider="planar",
            )
        assert torch is not None  # for type checkers
        with torch.no_grad():
            input_batch = self._transform(image).to(self._device)
            prediction = self._model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=image.size[::-1],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            depth_map = prediction.cpu().numpy().astype(np.float32)
        depth_norm = self._normalize(depth_map)
        return DepthResult(map=depth_map, normalized=depth_norm, provider="midas_small")

    @staticmethod
    def _normalize(depth: np.ndarray) -> np.ndarray:
        depth = depth.astype(np.float32)
        depth = depth - depth.min()
        denom = depth.max() - depth.min() + 1e-6
        depth /= denom
        return depth

    @staticmethod
    def _simple_depth(image: Image.Image) -> np.ndarray:
        w, h = image.size
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        grid_x, grid_y = np.meshgrid(x, y)
        depth = (grid_x + grid_y) / 2.0
        return depth.astype(np.float32)


__all__ = ["DepthEstimator", "DepthResult"]
