"""Temporal drift guard utilities.

Provides SSIM, histogram consistency, optional CLIP scoring, and
seed-bracket retries to keep Kontext edits on-model.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image
from skimage import exposure
from skimage.metrics import structural_similarity

try:  # optional dependency
    import torch
    import open_clip
except Exception:  # pragma: no cover - optional
    torch = None
    open_clip = None


@dataclass
class DriftThresholds:
    min_ssim_prev: float = 0.92
    min_ssim_orig: float = 0.88
    max_hist_delta: float = 0.12
    enable_clip: bool = True
    keep_color_constancy: bool = True
    max_retries: int = 3
    retry_offsets: tuple = (3, 7, 13)


@dataclass
class DriftMetrics:
    ssim_prev: float
    ssim_orig: float
    hist_delta: float
    clip_score: Optional[float]
    score: float
    retries: int
    accepted_seed_offset: int


class DriftGuard:
    def __init__(self, thresholds: DriftThresholds) -> None:
        self.cfg = thresholds
        self._clip_state = None

    def _load_clip(self):
        if not self.cfg.enable_clip or torch is None or open_clip is None:
            return None
        if self._clip_state is not None:
            return self._clip_state
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k"
            )
            model.to(device)
            model.eval()
            tokenizer = open_clip.get_tokenizer("ViT-B-32")
            self._clip_state = (model, preprocess, tokenizer, device)
        except Exception:
            self._clip_state = None
        return self._clip_state

    @staticmethod
    def _to_float_array(img: Image.Image) -> np.ndarray:
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0

    def _compute_ssim(self, a: Image.Image, b: Image.Image) -> float:
        a_arr = self._to_float_array(a)
        b_arr = self._to_float_array(b)
        return float(
            structural_similarity(
                a_arr,
                b_arr,
                channel_axis=-1,
                data_range=1.0,
            )
        )

    def _hist_delta(self, src: Image.Image, ref: Image.Image) -> float:
        src_arr = self._to_float_array(src)
        ref_arr = self._to_float_array(ref)
        matched = exposure.match_histograms(src_arr, ref_arr, channel_axis=-1)
        delta = float(np.mean(np.abs(src_arr - matched)))
        return delta

    def _clip_similarity(self, image: Image.Image, text: str) -> Optional[float]:
        state = self._load_clip()
        if state is None or not text:
            return None
        model, preprocess, tokenizer, device = state
        with torch.no_grad():  # type: ignore[attr-defined]
            img_tensor = preprocess(image).unsqueeze(0).to(device)
            text_tokens = tokenizer([text]).to(device)
            img_feat = model.encode_image(img_tensor)
            text_feat = model.encode_text(text_tokens)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)
            text_feat /= text_feat.norm(dim=-1, keepdim=True)
            sim = (img_feat * text_feat).sum(dim=-1)
        return float(sim.item())

    def evaluate_candidate(
        self,
        prev: Image.Image,
        candidate: Image.Image,
        original: Image.Image,
        identity_prompt: str = "",
        retries_done: int = 0,
        seed_offset: int = 0,
    ) -> DriftMetrics:
        ssim_prev = self._compute_ssim(prev, candidate)
        ssim_orig = self._compute_ssim(original, candidate)
        hist_delta = self._hist_delta(candidate, original)
        clip_score = self._clip_similarity(candidate, identity_prompt)
        clip_component = clip_score if clip_score is not None else 1.0
        score = 0.5 * ssim_prev + 0.2 * ssim_orig + 0.3 * clip_component
        return DriftMetrics(
            ssim_prev=ssim_prev,
            ssim_orig=ssim_orig,
            hist_delta=hist_delta,
            clip_score=clip_score,
            score=score,
            retries=retries_done,
            accepted_seed_offset=seed_offset,
        )

    def needs_retry(self, metrics: DriftMetrics) -> bool:
        if metrics.retries >= self.cfg.max_retries:
            return False
        if metrics.ssim_prev < self.cfg.min_ssim_prev:
            return True
        if metrics.ssim_orig < self.cfg.min_ssim_orig:
            return True
        if metrics.hist_delta > self.cfg.max_hist_delta:
            return True
        return False

    def pick_best(
        self,
        prev: Image.Image,
        original: Image.Image,
        candidate_fn: Callable[[int], Image.Image],
        identity_prompt: str,
    ) -> Dict:
        attempts: List[Dict] = []
        base_candidate = candidate_fn(0)
        base_metrics = self.evaluate_candidate(prev, base_candidate, original, identity_prompt, 0, 0)
        attempts.append({"metrics": dataclasses.asdict(base_metrics), "image": base_candidate})
        best = attempts[0]

        if self.needs_retry(base_metrics):
            for idx, offset in enumerate(self.cfg.retry_offsets, start=1):
                if idx > self.cfg.max_retries:
                    break
                cand = candidate_fn(offset)
                metrics = self.evaluate_candidate(
                    prev,
                    cand,
                    original,
                    identity_prompt,
                    retries_done=idx,
                    seed_offset=offset,
                )
                attempts.append({"metrics": dataclasses.asdict(metrics), "image": cand})
                if metrics.score > best["metrics"]["score"]:
                    best = attempts[-1]
                if not self.needs_retry(metrics):
                    best = attempts[-1]
                    break
        return {
            "best_image": best["image"],
            "best_metrics": best["metrics"],
            "attempts": [
                {k: v for k, v in attempt.items() if k != "image"}
                for attempt in attempts
            ],
        }


__all__ = [
    "DriftThresholds",
    "DriftMetrics",
    "DriftGuard",
]
