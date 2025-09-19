"""Mask utilities for Kontext Loops PRO.

Handles load/save of binary masks, morphological refinements, and
alpha-compositing with feather / hardness controls.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class MaskSettings:
    feather: int = 12
    dilation: int = 2
    hardness: float = 0.7


DEFAULT_MASK_SETTINGS = MaskSettings()


def load_mask(path: Path, size: Optional[Tuple[int, int]] = None) -> Optional[Image.Image]:
    if not path.exists():
        return None
    mask = Image.open(path).convert("L")
    if size and mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    return mask


def save_mask(path: Path, mask: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask.convert("L").save(path)


def mask_to_data_uri(mask: Image.Image) -> str:
    buf = io.BytesIO()
    mask.convert("L").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _apply_morphology(arr: np.ndarray, dilation: int) -> np.ndarray:
    if dilation == 0:
        return arr
    pixels = (arr * 255).astype(np.uint8)
    iterations = abs(int(dilation))
    if iterations == 0:
        return arr
    kernel_size = max(1, iterations * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if dilation > 0:
        morphed = cv2.dilate(pixels, kernel, iterations=1)
    else:
        morphed = cv2.erode(pixels, kernel, iterations=1)
    return morphed.astype(np.float32) / 255.0


def _apply_feather(arr: np.ndarray, feather: int) -> np.ndarray:
    if feather <= 0:
        return arr
    kernel = feather * 2 + 1
    sigma = max(0.5, feather / 2)
    blurred = cv2.GaussianBlur(arr, (kernel, kernel), sigma)
    return np.clip(blurred, 0.0, 1.0)


def _apply_hardness(arr: np.ndarray, hardness: float) -> np.ndarray:
    hardness = float(np.clip(hardness, 0.0, 1.0))
    if hardness >= 0.99:
        return np.clip(arr, 0.0, 1.0)
    softness = 1.0 - hardness
    exponent = 1.0 + softness * 2.5
    adjusted = np.clip(arr, 0.0, 1.0) ** exponent
    return adjusted


def prepare_mask(mask: Image.Image, size: Tuple[int, int], settings: MaskSettings) -> np.ndarray:
    mask = mask.convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    arr = np.asarray(mask, dtype=np.float32) / 255.0
    arr = _apply_morphology(arr, settings.dilation)
    arr = _apply_feather(arr, settings.feather)
    arr = _apply_hardness(arr, settings.hardness)
    return np.expand_dims(np.clip(arr, 0.0, 1.0), axis=-1)


def composite_with_mask(
    base: Image.Image,
    edited: Image.Image,
    mask: Optional[Image.Image],
    settings: MaskSettings = DEFAULT_MASK_SETTINGS,
) -> Image.Image:
    if mask is None:
        return edited

    base_rgba = base.convert("RGBA")
    edited_rgba = edited.convert("RGBA")
    if base_rgba.size != edited_rgba.size:
        edited_rgba = edited_rgba.resize(base_rgba.size, Image.BICUBIC)

    alpha = prepare_mask(mask, base_rgba.size, settings)
    base_np = np.array(base_rgba, dtype=np.float32)
    edit_np = np.array(edited_rgba, dtype=np.float32)
    comp = (edit_np * alpha + base_np * (1.0 - alpha)).astype(np.uint8)
    return Image.fromarray(comp, mode="RGBA")


__all__ = [
    "MaskSettings",
    "DEFAULT_MASK_SETTINGS",
    "load_mask",
    "save_mask",
    "mask_to_data_uri",
    "prepare_mask",
    "composite_with_mask",
]
