"""UI helper utilities for Kontext Loops PRO."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from PIL import Image

from .masks import load_mask, save_mask


@dataclass
class ScriptInfo:
    name: str
    slug: str


class MaskManager:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def sanitize(mask_img: Image.Image) -> Image.Image:
        if mask_img.mode not in ("L", "LA"):
            if mask_img.mode == "RGBA":
                mask_img = mask_img.split()[-1]
            else:
                mask_img = mask_img.convert("L")
        if mask_img.mode == "LA":
            mask_img = mask_img.split()[1]
        return mask_img.point(lambda v: 255 if v > 8 else 0)

    def path_for(self, script_slug: str, step_slug: str) -> Path:
        folder = self.root / script_slug
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{step_slug}.png"

    def state_for(self, script_info: ScriptInfo, step_slugs: List[str]) -> Dict[str, str]:
        state: Dict[str, str] = {}
        for slug in step_slugs:
            path = self.path_for(script_info.slug, slug)
            if path.exists():
                state[slug] = str(path)
        return state

    def load(self, script_info: ScriptInfo, step_slug: str, size: Optional[Tuple[int, int]] = None) -> Optional[Image.Image]:
        if not step_slug:
            return None
        return load_mask(self.path_for(script_info.slug, step_slug), size=size)

    def save(self, script_info: ScriptInfo, step_slug: str, mask: Image.Image) -> Path:
        path = self.path_for(script_info.slug, step_slug)
        save_mask(path, mask)
        return path

    def clear(self, script_info: ScriptInfo, step_slug: str) -> None:
        path = self.path_for(script_info.slug, step_slug)
        if path.exists():
            path.unlink()

    def resolve(self, mask_state: Dict[str, str], size: Tuple[int, int]) -> Dict[str, Image.Image]:
        resolved: Dict[str, Image.Image] = {}
        for slug, path in (mask_state or {}).items():
            if not path:
                continue
            path_obj = Path(path)
            if path_obj.exists():
                mask = load_mask(path_obj, size=size)
                if mask:
                    resolved[slug] = mask
        return resolved


class TimelineManager:
    @staticmethod
    def rows_to_payload(rows: List[List]) -> Dict:
        keyframes = []
        for row in rows:
            if not row or row[1] == "":
                continue
            keyframes.append({"t": float(row[0]), "step_ref": row[1], "intensity": float(row[2])})
        return {"keyframes": keyframes}

    @staticmethod
    def plot_from_keyframes(keyframes: List[Dict]) -> Optional[plt.Figure]:
        if not keyframes:
            return None
        times = [kf["t"] for kf in keyframes]
        intensities = [kf["intensity"] for kf in keyframes]
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.plot(times, intensities, marker="o", color="#ff6f61")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("Intensity")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig

    def rows_to_json(self, rows: List[List]) -> Tuple[str, Optional[plt.Figure]]:
        payload = self.rows_to_payload(rows)
        return json.dumps(payload, indent=2), self.plot_from_keyframes(payload.get("keyframes", []))

    def json_to_rows(self, text: str) -> Tuple[List[List], Optional[plt.Figure]]:
        data = json.loads(text)
        rows = [[kf.get("t", 0.0), kf.get("step_ref", ""), kf.get("intensity", 0.0)] for kf in data.get("keyframes", [])]
        if not rows:
            rows = [[0.0, "", 0.0], [1.0, "", 1.0]]
        return rows, self.plot_from_keyframes(data.get("keyframes", []))


__all__ = ["MaskManager", "TimelineManager", "ScriptInfo"]
