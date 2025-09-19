"""Depth-based micro parallax effects."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .depth import DepthResult


@dataclass
class ParallaxConfig:
    strength: float = 0.35  # 0..1 user slider mapped
    tilt_deg: float = 0.4


def _translation_from_strength(strength: float) -> int:
    return int(max(1, round(strength * 6)))


def _apply_affine(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    h, w = img.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )


def add_parallax(image: Image.Image, depth: DepthResult, cfg: ParallaxConfig) -> Image.Image:
    base = image.convert("RGBA")
    rgba = np.array(base, dtype=np.float32)
    depth_map = depth.normalized
    median = float(np.median(depth_map))
    fg_mask = (depth_map <= median).astype(np.float32)[..., None]
    bg_mask = 1.0 - fg_mask

    strength = float(np.clip(cfg.strength, 0.0, 1.0))
    pixels = _translation_from_strength(strength)
    fg_dx = pixels
    fg_dy = -pixels * 0.4
    bg_dx = -pixels * 0.6
    bg_dy = pixels * 0.2

    fg_layer = _apply_affine(rgba, fg_dx, fg_dy) * fg_mask
    bg_layer = _apply_affine(rgba, bg_dx, bg_dy) * bg_mask

    composite = fg_layer + bg_layer
    alpha = np.clip((fg_mask + bg_mask), 1e-3, 1.0)
    composite /= alpha

    return Image.fromarray(np.clip(composite, 0, 255).astype(np.uint8), mode="RGBA")


__all__ = ["ParallaxConfig", "add_parallax"]
