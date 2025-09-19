"""Pipeline orchestration for Kontext Loops PRO."""
from __future__ import annotations

import dataclasses
import io
import json
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from kontext import fal_backend, local_backend
from pro.depth import DepthEstimator
from pro.drift import DriftGuard, DriftThresholds
from pro.flow import stabilize_frame
from pro.masks import MaskSettings, composite_with_mask
from pro.parallax import ParallaxConfig, add_parallax

try:
    from skimage import exposure
    from skimage.metrics import structural_similarity  # noqa: F401  (confirm dependency available)
except Exception:  # pragma: no cover - sanity check
    raise RuntimeError("scikit-image is required. Install via pip install scikit-image")


@dataclass
class MotionStep:
    idx: int
    name: str
    slug: str
    prompt: str
    negative_prompt: str
    region_hint: str
    strength: float


@dataclass
class Invocation:
    step: MotionStep
    intensity: float = 1.0
    mask_key: Optional[str] = None
    mask_settings: MaskSettings = field(default_factory=MaskSettings)
    blend_bias: float = 0.2


@dataclass
class RunnerConfig:
    backend: str = "FAL (Kontext API)"
    seed: int = 12345
    jitter: bool = True
    global_strength: float = 1.0
    drift_thresholds: Optional[DriftThresholds] = None
    stabilization_alpha: float = 0.85
    use_stabilization: bool = False
    use_parallax: bool = False
    parallax_strength: float = 0.35
    identity_prompt: str = ""
    enable_histogram_match: bool = True
    parallax_only_when_available: bool = True


@dataclass
class FrameRecord:
    index: int
    name: str
    seed: int
    seed_offset: int
    metrics: Dict[str, Any]
    mask_key: Optional[str]
    intensity: float
    file_path: Optional[str] = None


def list_motion_scripts(path: Path) -> List[Dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("scripts", [])


def get_motion_script_by_name(path: Path, name: str) -> Optional[Dict]:
    scripts = list_motion_scripts(path)
    for s in scripts:
        if s.get("name") == name:
            return s
    return None


# -- motion graph utilities --------------------------------------------------------------------

INTENSITY_LABELS = [
    (0.15, "barely"),
    (0.3, "slight"),
    (0.5, "subtle"),
    (0.7, "gentle"),
    (0.85, "moderate"),
    (0.95, "clear"),
    (1.01, "strong"),
]


def intensity_phrase(value: float) -> str:
    value = float(np.clip(value, 0.0, 1.0))
    for threshold, label in INTENSITY_LABELS:
        if value <= threshold:
            return label
    return "subtle"


def build_motion_steps(script: Dict) -> List[MotionStep]:
    steps = []
    for idx, step in enumerate(script.get("steps", [])):
        steps.append(
            MotionStep(
                idx=idx,
                name=step.get("name", f"step_{idx+1}"),
                slug=step.get("slug", f"step_{idx+1}"),
                prompt=step.get("prompt", ""),
                negative_prompt=step.get("negative_prompt", ""),
                region_hint=step.get("region_hint", "global"),
                strength=float(step.get("strength", 0.3)),
            )
        )
    return steps


def discretize_motion_graph(
    steps: List[MotionStep],
    graph: Optional[Dict],
    default_fps: int,
) -> List[Invocation]:
    if not graph or not graph.get("keyframes"):
        return [Invocation(step=s, intensity=1.0) for s in steps]

    keyframes = sorted(graph["keyframes"], key=lambda k: float(k["t"]))
    slug_map = {s.slug: s for s in steps}
    duration = float(graph.get("duration", keyframes[-1]["t"]))
    fps = int(graph.get("fps", default_fps))
    total_frames = max(len(keyframes), int(duration * fps))
    invocations: List[Invocation] = []

    times = np.linspace(0.0, duration, total_frames, endpoint=True)
    intensities = []
    for t in times:
        # find surrounding keyframes
        prev_k = keyframes[0]
        next_k = keyframes[-1]
        for kf in keyframes:
            if kf["t"] <= t:
                prev_k = kf
            if kf["t"] >= t:
                next_k = kf
                break
        if next_k["t"] == prev_k["t"]:
            alpha = 0.0
        else:
            alpha = (t - prev_k["t"]) / (next_k["t"] - prev_k["t"])
        intensity = (1 - alpha) * float(prev_k["intensity"]) + alpha * float(next_k["intensity"])
        step_ref = next_k.get("step_ref") or prev_k.get("step_ref")
        intensities.append((step_ref, float(np.clip(intensity, 0.0, 1.0))))

    for idx, (ref, intensity) in enumerate(intensities):
        step = slug_map.get(ref)
        if step is None:
            continue
        phrase = intensity_phrase(intensity)
        prompt = f"{step.prompt}\nRefinement: Apply a {phrase} change." if step.prompt else ""
        augmented = dataclasses.replace(step, prompt=prompt)
        blend_bias = max(0.05, 0.2 * (1.0 - intensity))
        mask_settings = MaskSettings(
            feather=int(max(4, round(16 * (1.0 - intensity)))),
            dilation=2,
            hardness=float(np.clip(0.3 + 0.7 * intensity, 0.2, 1.0)),
        )
        invocations.append(
            Invocation(
                step=augmented,
                intensity=intensity,
                mask_key=step.slug,
                mask_settings=mask_settings,
                blend_bias=blend_bias,
            )
        )
    return invocations


# -- backend dispatch --------------------------------------------------------------------------


def _dispatch_apply_edit(
    backend: str,
    image: Image.Image,
    prompt: str,
    negative_prompt: str,
    strength: float,
    seed: int,
    region_hint: str,
) -> Image.Image:
    if backend == "FAL (Kontext API)":
        fal_backend.init()
        return fal_backend.apply_edit(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            strength=strength,
            seed=seed,
            region_hint=region_hint,
        )
    elif backend == "local (Kontext)":
        local_backend.init()
        return local_backend.apply_edit(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            strength=strength,
            seed=seed,
            region_hint=region_hint,
        )
    else:
        return image


# -- frame generation --------------------------------------------------------------------------


def generate_frames(
    image: Image.Image,
    script: Dict,
    seed: int,
    backend: str,
    strength_multiplier: float = 1.0,
    seed_jitter: bool = True,
    show_overlay_labels: bool = False,
    masks: Optional[Dict[str, Image.Image]] = None,
    mask_settings: Optional[Dict[str, MaskSettings]] = None,
    drift_thresholds: Optional[DriftThresholds] = None,
    timeline: Optional[Dict] = None,
    stabilization_alpha: float = 0.85,
    use_stabilization: bool = False,
    use_parallax: bool = False,
    parallax_strength: float = 0.35,
    identity_prompt: str = "",
    enable_histogram_match: bool = True,
) -> Tuple[List[Image.Image], List[FrameRecord]]:
    masks = masks or {}
    mask_settings = mask_settings or {}
    steps = build_motion_steps(script)
    invocations = discretize_motion_graph(steps, timeline, script.get("fps", 12))

    drift_guard = DriftGuard(drift_thresholds) if drift_thresholds else None
    parallax = DepthEstimator() if use_parallax else None
    parallax_cfg = ParallaxConfig(strength=float(np.clip(parallax_strength, 0.0, 1.0)))

    frames: List[Image.Image] = []
    records: List[FrameRecord] = []
    current = image.convert("RGBA")
    original = image.convert("RGBA")

    for idx, invocation in enumerate(invocations):
        step = invocation.step
        step_seed = seed + idx if seed_jitter else seed
        base_strength = float(step.strength) * float(strength_multiplier)
        prompt = step.prompt
        negative = step.negative_prompt

        def candidate_fn(seed_offset: int) -> Image.Image:
            result = _dispatch_apply_edit(
                backend=backend,
                image=current.convert("RGBA"),
                prompt=prompt,
                negative_prompt=negative,
                strength=base_strength,
                seed=step_seed + seed_offset,
                region_hint=step.region_hint,
            )
            if result.size != current.size:
                result = result.resize(current.size, Image.BICUBIC)
            mask_img = masks.get(invocation.mask_key)
            settings = mask_settings.get(invocation.mask_key, invocation.mask_settings)
            composed = composite_with_mask(current, result, mask_img, settings=settings)
            return composed

        if drift_guard:
            selection = drift_guard.pick_best(
                prev=current,
                original=original,
                candidate_fn=candidate_fn,
                identity_prompt=identity_prompt,
            )
            chosen = selection["best_image"]
            metrics = selection["best_metrics"]
        else:
            chosen = candidate_fn(0)
            metrics = {
                "ssim_prev": None,
                "ssim_orig": None,
                "hist_delta": None,
                "clip_score": None,
                "score": None,
                "retries": 0,
                "accepted_seed_offset": 0,
            }

        if enable_histogram_match:
            rgb = np.array(chosen.convert("RGB"), dtype=np.float32) / 255.0
            ref = np.array(original.convert("RGB"), dtype=np.float32) / 255.0
            matched = exposure.match_histograms(rgb, ref, channel_axis=-1)
            matched = np.clip(matched * 255.0, 0, 255).astype(np.uint8)
            chosen = Image.fromarray(matched, mode="RGB").convert("RGBA")

        if use_parallax and parallax is not None:
            depth_result = parallax(chosen)
            chosen = add_parallax(chosen, depth_result, parallax_cfg)

        intensity = invocation.intensity
        blend_bias = invocation.blend_bias
        blend_factor = float(np.clip(intensity + (1 - intensity) * (1 - blend_bias), 0.05, 1.0))
        blended = Image.blend(current.convert("RGBA"), chosen.convert("RGBA"), blend_factor)

        if use_stabilization and idx > 0:
            blended = stabilize_frame(frames[-1], blended, alpha=stabilization_alpha)

        final_frame = blended
        if show_overlay_labels:
            final_frame = _overlay_info(final_frame, step.name, metrics)

        frames.append(final_frame)
        current = final_frame

        records.append(
            FrameRecord(
                index=idx,
                name=step.name,
                seed=step_seed,
                seed_offset=metrics.get("accepted_seed_offset", 0) if metrics else 0,
                metrics=metrics,
                mask_key=invocation.mask_key,
                intensity=float(intensity),
            )
        )

    return frames, records


def _overlay_info(image: Image.Image, title: str, metrics: Dict[str, Any]) -> Image.Image:
    img = image.convert("RGBA")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    bar_h = max(40, int(h * 0.12))
    draw.rectangle([(0, h - bar_h), (w, h)], fill=(0, 0, 0, 160))
    text = f"{title}"
    if metrics and metrics.get("score") is not None:
        text += f" | SSIM(prev): {metrics['ssim_prev']:.3f}"
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((16, h - bar_h + 12), text, fill=(255, 255, 255, 245), font=font)
    return img


# -- exports -----------------------------------------------------------------------------------


def ping_pong(frames: List[Image.Image]) -> List[Image.Image]:
    if len(frames) < 2:
        return frames
    return frames + frames[-2:0:-1]


def make_preview_gif(
    frames: List[Image.Image],
    fps: int = 12,
    do_ping_pong: bool = True,
) -> bytes:
    if not frames:
        raise ValueError("No frames to render.")
    seq = ping_pong(frames) if do_ping_pong else frames
    duration_ms = int(1000 / max(1, int(fps)))
    buf = io.BytesIO()
    first = seq[0].convert("P", palette=Image.ADAPTIVE)
    first.save(
        buf,
        format="GIF",
        save_all=True,
        append_images=[f.convert("P", palette=Image.ADAPTIVE) for f in seq[1:]],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return buf.getvalue()


def save_frames(frames: List[Image.Image], prefix: str = "kontext_loops") -> Path:
    out_root = Path("outputs")
    out_root.mkdir(exist_ok=True)
    folder = out_root / f"{prefix}_{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        frame.save(folder / f"{i:04d}.png")
    return folder


def save_debug_frames(frames: List[Image.Image], records: List[FrameRecord], folder: Path) -> Path:
    dbg = folder / "debug"
    dbg.mkdir(exist_ok=True)
    for frame, rec in zip(frames, records):
        annotated = _overlay_info(frame, rec.name, rec.metrics or {})
        annotated.save(dbg / f"{rec.index:04d}.png")
    return dbg


def build_contact_sheet(original: Image.Image, frames: List[Image.Image], cols: int = 4) -> Image.Image:
    thumbs = [original] + frames
    thumb_w, thumb_h = 240, 240
    resized = [img.convert("RGB").resize((thumb_w, thumb_h), Image.BICUBIC) for img in thumbs]
    rows = int(np.ceil(len(resized) / cols))
    sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), color=(20, 20, 20))
    for idx, thumb in enumerate(resized):
        r = idx // cols
        c = idx % cols
        sheet.paste(thumb, (c * thumb_w, r * thumb_h))
    return sheet


def export_videos(output_dir: Path, fps_gif: int, fps_mp4: int, pingpong: bool = True) -> Dict[str, str]:
    files = {}
    frames_glob = str(output_dir / "*.png")
    pingpong_flag = "" if pingpong else "-loop 0"
    mp4_base = output_dir / "loop_clean.mp4"
    gif_path = output_dir / "loop.gif"
    cmd_gif = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps_gif),
        "-pattern_type",
        "glob",
        "-i",
        frames_glob,
        "-filter_complex",
        "[0:v]split[a][b];[b]reverse[bR];[a][bR]concat=n=2:v=1:a=0,format=yuv420p",
        str(gif_path),
    ]
    cmd_mp4 = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps_mp4),
        "-pattern_type",
        "glob",
        "-i",
        frames_glob,
        "-filter_complex",
        "[0:v]split[a][b];[b]reverse[bR];[a][bR]concat=n=2:v=1:a=0,format=yuv420p",
        str(mp4_base),
    ]
    try:
        subprocess.run(cmd_gif, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        files["loop.gif"] = str(gif_path)
    except Exception:
        pass
    try:
        subprocess.run(cmd_mp4, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        files["loop_clean.mp4"] = str(mp4_base)
    except Exception:
        pass
    return files


def write_report(folder: Path, records: List[FrameRecord], extra: Dict[str, Any]) -> Path:
    data = {
        "frames": [dataclasses.asdict(rec) for rec in records],
        "summary": extra,
    }
    report_path = folder / "report.json"
    report_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return report_path


def write_summary_csv(folder: Path, records: List[FrameRecord]) -> Path:
    csv_path = folder / "summary.csv"
    headers = ["index", "name", "seed", "seed_offset", "intensity", "ssim_prev", "ssim_orig", "hist_delta", "clip_score", "score"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write(",".join(headers) + "\n")
        for rec in records:
            metrics = rec.metrics or {}
            row = [
                str(rec.index),
                rec.name.replace(",", " "),
                str(rec.seed),
                str(metrics.get("accepted_seed_offset", 0)),
                f"{rec.intensity:.3f}",
                _fmt(metrics.get("ssim_prev")),
                _fmt(metrics.get("ssim_orig")),
                _fmt(metrics.get("hist_delta")),
                _fmt(metrics.get("clip_score")),
                _fmt(metrics.get("score")),
            ]
            f.write(",".join(row) + "\n")
    return csv_path


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


__all__ = [
    "generate_frames",
    "make_preview_gif",
    "save_frames",
    "save_debug_frames",
    "build_contact_sheet",
    "export_videos",
    "write_report",
    "write_summary_csv",
    "list_motion_scripts",
    "get_motion_script_by_name",
]
