"""Optical flow alignment helpers using OpenCV Farneback."""
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from PIL import Image


def _to_gray(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)


def estimate_flow(prev: Image.Image, curr: Image.Image, **kwargs) -> np.ndarray:
    defaults: Dict = dict(
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    defaults.update(kwargs)
    flow = cv2.calcOpticalFlowFarneback(_to_gray(prev), _to_gray(curr), None, **defaults)
    return flow


def warp_with_flow(image: Image.Image, flow: np.ndarray) -> Image.Image:
    h, w = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    warped = cv2.remap(
        np.array(image.convert("RGBA")),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )
    return Image.fromarray(warped, mode="RGBA")


def stabilize_frame(
    prev: Image.Image,
    curr: Image.Image,
    alpha: float = 0.85,
    flow_kwargs: Dict | None = None,
) -> Image.Image:
    if flow_kwargs is None:
        flow_kwargs = {}
    flow = estimate_flow(prev, curr, **flow_kwargs)
    warped_curr = warp_with_flow(curr, flow)
    prev_rgba = prev.convert("RGBA")
    warped_rgba = warped_curr.convert("RGBA")
    prev_np = np.array(prev_rgba, dtype=np.float32)
    curr_np = np.array(warped_rgba, dtype=np.float32)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = (curr_np * alpha + prev_np * (1.0 - alpha)).astype(np.uint8)
    return Image.fromarray(blended, mode="RGBA")


__all__ = ["estimate_flow", "warp_with_flow", "stabilize_frame"]
