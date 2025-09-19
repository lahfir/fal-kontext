"""Application logic for Kontext Loops PRO."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from kontext.runner import (
    build_contact_sheet,
    build_motion_steps,
    export_videos,
    generate_frames,
    list_motion_scripts,
    make_preview_gif,
    save_debug_frames,
    save_frames,
    write_report,
    write_summary_csv,
)
from pro.drift import DriftThresholds
from pro.masks import MaskSettings
from pro.ui_state import MaskManager, ScriptInfo, TimelineManager

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_PATH = ROOT / "scripts" / "motion_scripts.json"
MASK_STORE = ROOT / "masks"

if not SCRIPTS_PATH.exists():
    raise RuntimeError(f"Missing scripts file at {SCRIPTS_PATH}")

SCRIPTS = list_motion_scripts(SCRIPTS_PATH)
SCRIPT_CHOICES = [s["name"] for s in SCRIPTS]
SCRIPT_LOOKUP = {s["name"]: s for s in SCRIPTS}
DEFAULT_SCRIPT = SCRIPT_CHOICES[0] if SCRIPT_CHOICES else None

mask_manager = MaskManager(MASK_STORE)
timeline_manager = TimelineManager()


def script_bundle(script_name: str) -> Tuple[Dict, ScriptInfo, List]:
    script = SCRIPT_LOOKUP.get(script_name)
    if not script:
        raise ValueError(f"Unknown script: {script_name}")
    slug = script.get("slug", script_name.replace(" ", "_").lower())
    return script, ScriptInfo(name=script_name, slug=slug), build_motion_steps(script)


def mask_state_for_script(script_name: str) -> Tuple[Dict[str, str], List[str]]:
    script, info, steps = script_bundle(script_name)
    slugs = [step.slug for step in steps]
    return mask_manager.state_for(info, slugs), slugs


def get_mask_image(script_name: str, step_slug: str) -> Optional[Image.Image]:
    _, info, _ = script_bundle(script_name)
    return mask_manager.load(info, step_slug)


def save_mask_image(script_name: str, step_slug: str, image: Image.Image) -> Path:
    _, info, _ = script_bundle(script_name)
    binary = mask_manager.sanitize(image)
    return mask_manager.save(info, step_slug, binary)


def clear_mask_image(script_name: str, step_slug: str) -> None:
    _, info, _ = script_bundle(script_name)
    mask_manager.clear(info, step_slug)


def sanitize_mask_image(image: Image.Image) -> Image.Image:
    return mask_manager.sanitize(image)


def timeline_rows_to_json(rows: List[List]) -> Tuple[str, Optional[object]]:
    payload = timeline_manager.rows_to_payload(rows)
    return json.dumps(payload, indent=2), timeline_manager.plot_from_keyframes(payload.get("keyframes", []))


def timeline_json_to_rows(text: str) -> Tuple[List[List], Optional[object]]:
    data = json.loads(text) if text else {"keyframes": []}
    rows = [[kf.get("t", 0.0), kf.get("step_ref", ""), kf.get("intensity", 0.0)] for kf in data.get("keyframes", [])]
    if not rows:
        rows = [[0.0, "", 0.0], [1.0, "", 1.0]]
    return rows, timeline_manager.plot_from_keyframes(data.get("keyframes", []))


def build_drift_thresholds(enable: bool, ssim_prev: float, ssim_orig: float, hist_delta: float, enable_clip: bool) -> Optional[DriftThresholds]:
    if not enable:
        return None
    return DriftThresholds(
        min_ssim_prev=ssim_prev,
        min_ssim_orig=ssim_orig,
        max_hist_delta=hist_delta,
        enable_clip=enable_clip,
    )


def decode_timeline(timeline_json: str) -> Optional[Dict]:
    return json.loads(timeline_json) if timeline_json else None


def run_pipeline(
    image: Image.Image,
    script_name: str,
    seed: int,
    backend: str,
    global_strength: float,
    seed_jitter: bool,
    pingpong: bool,
    fps_gif: int,
    fps_mp4: int,
    show_overlay_labels: bool,
    mask_state: Dict[str, str],
    drift_thresholds: Optional[DriftThresholds],
    timeline_json: str,
    use_stabilization: bool,
    stabilization_alpha: float,
    use_parallax: bool,
    parallax_strength: float,
    identity_prompt: str,
    enable_histogram_match: bool,
) -> Tuple[List[Image.Image], Path, Dict[str, str]]:
    script, info, steps = script_bundle(script_name)
    masks = mask_manager.resolve(mask_state, image.size)
    mask_config = {slug: MaskSettings() for slug in masks.keys()}
    timeline = decode_timeline(timeline_json)

    frames, records = generate_frames(
        image=image,
        script=script,
        seed=seed,
        backend=backend,
        strength_multiplier=global_strength,
        seed_jitter=seed_jitter,
        show_overlay_labels=show_overlay_labels,
        masks=masks,
        mask_settings=mask_config,
        drift_thresholds=drift_thresholds,
        timeline=timeline,
        stabilization_alpha=stabilization_alpha,
        use_stabilization=use_stabilization,
        use_parallax=use_parallax,
        parallax_strength=parallax_strength,
        identity_prompt=identity_prompt,
        enable_histogram_match=enable_histogram_match,
    )

    folder = save_frames(frames)
    save_debug_frames(frames, records, folder)

    gif_bytes = make_preview_gif(frames, fps=fps_gif, do_ping_pong=pingpong)
    gif_path = folder / "preview.gif"
    gif_path.write_bytes(gif_bytes)

    exports = export_videos(folder, fps_gif=fps_gif, fps_mp4=fps_mp4, pingpong=pingpong)
    debug_dir = folder / "debug"
    if debug_dir.exists():
        debug_exports = export_videos(debug_dir, fps_gif=fps_gif, fps_mp4=fps_mp4, pingpong=pingpong)
        if "loop_clean.mp4" in debug_exports:
            debug_target = folder / "loop_debug.mp4"
            os.replace(debug_exports["loop_clean.mp4"], debug_target)
            exports["loop_debug.mp4"] = str(debug_target)

    sheet = build_contact_sheet(image, frames)
    sheet_path = folder / "storyboard.jpg"
    sheet.save(sheet_path)

    csv_path = write_summary_csv(folder, records)
    report_path = write_report(
        folder,
        records,
        extra={
            "script": script_name,
            "seed": seed,
            "backend": backend,
            "strength": global_strength,
            "seed_jitter": seed_jitter,
            "timeline": timeline,
            "use_stabilization": use_stabilization,
            "use_parallax": use_parallax,
            "drift_thresholds": dataclasses.asdict(drift_thresholds) if drift_thresholds else None,
        },
    )

    exports.update(
        {
            "preview.gif": str(gif_path),
            "storyboard.jpg": str(sheet_path),
            "summary.csv": str(csv_path),
            "report.json": str(report_path),
        }
    )
    return frames, folder, exports


def exports_to_text(folder: Path, exports: Dict[str, str]) -> str:
    lines = [f"Frames saved to: {folder}"]
    for key, value in sorted(exports.items()):
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


def handle_generate(
    image: Image.Image,
    script_name: str,
    seed: int,
    backend: str,
    global_strength: float,
    seed_jitter: bool,
    pingpong: bool,
    fps_gif: int,
    fps_mp4: int,
    show_overlay_labels: bool,
    drift_enabled: bool,
    ssim_prev: float,
    ssim_orig: float,
    hist_delta: float,
    enable_clip: bool,
    stabilization_enabled: bool,
    stabilization_alpha: float,
    parallax_enabled: bool,
    parallax_strength: float,
    identity_prompt: str,
    mask_state: Dict[str, str],
    timeline_json: str,
    histogram_match: bool,
) -> Tuple[List[Image.Image], str, str]:
    if image is None:
        raise ValueError("Upload an image first.")
    thresholds = build_drift_thresholds(drift_enabled, ssim_prev, ssim_orig, hist_delta, enable_clip)
    frames, folder, exports = run_pipeline(
        image=image,
        script_name=script_name,
        seed=seed,
        backend=backend,
        global_strength=global_strength,
        seed_jitter=seed_jitter,
        pingpong=pingpong,
        fps_gif=fps_gif,
        fps_mp4=fps_mp4,
        show_overlay_labels=show_overlay_labels,
        mask_state=mask_state,
        drift_thresholds=thresholds,
        timeline_json=timeline_json,
        use_stabilization=stabilization_enabled,
        stabilization_alpha=stabilization_alpha,
        use_parallax=parallax_enabled,
        parallax_strength=parallax_strength,
        identity_prompt=identity_prompt,
        enable_histogram_match=histogram_match,
    )
    return [frame.convert("RGBA") for frame in frames], exports.get("preview.gif", ""), exports_to_text(folder, exports)


def handle_batch(
    directory: str,
    script_name: str,
    seed: int,
    backend: str,
    global_strength: float,
    seed_jitter: bool,
    pingpong: bool,
    fps_gif: int,
    fps_mp4: int,
    show_overlay_labels: bool,
    drift_enabled: bool,
    ssim_prev: float,
    ssim_orig: float,
    hist_delta: float,
    enable_clip: bool,
    stabilization_enabled: bool,
    stabilization_alpha: float,
    parallax_enabled: bool,
    parallax_strength: float,
    identity_prompt: str,
    mask_state: Dict[str, str],
    timeline_json: str,
    histogram_match: bool,
) -> str:
    if not directory:
        return "Provide an input directory."
    path = Path(directory)
    if not path.exists():
        return f"Directory not found: {path}"
    images = sorted([p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not images:
        return "No PNG/JPG files detected."

    thresholds = build_drift_thresholds(drift_enabled, ssim_prev, ssim_orig, hist_delta, enable_clip)
    logs: List[str] = []

    for img_path in images:
        try:
            run_pipeline(
                image=Image.open(img_path),
                script_name=script_name,
                seed=seed,
                backend=backend,
                global_strength=global_strength,
                seed_jitter=seed_jitter,
                pingpong=pingpong,
                fps_gif=fps_gif,
                fps_mp4=fps_mp4,
                show_overlay_labels=show_overlay_labels,
                mask_state=mask_state,
                drift_thresholds=thresholds,
                timeline_json=timeline_json,
                use_stabilization=stabilization_enabled,
                stabilization_alpha=stabilization_alpha,
                use_parallax=parallax_enabled,
                parallax_strength=parallax_strength,
                identity_prompt=identity_prompt,
                enable_histogram_match=histogram_match,
            )
            logs.append(f"✓ {img_path.name}")
        except Exception as exc:
            logs.append(f"✗ {img_path.name}: {exc}")
    return "\n".join(logs)


def run_cli(args) -> None:
    if not args.input_dir:
        raise SystemExit("--input_dir is required in CLI mode")
    thresholds = build_drift_thresholds(
        args.drift_guard,
        args.min_ssim_prev,
        args.min_ssim_orig,
        args.max_hist_delta,
        args.enable_clip,
    )
    timeline = Path(args.timeline).read_text(encoding="utf-8") if args.timeline else ""
    images = sorted(
        p for p in Path(args.input_dir).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not images:
        raise SystemExit("No PNG/JPG images found.")

    mask_state, _ = mask_state_for_script(args.script)

    for img_path in images:
        frames, folder, exports = run_pipeline(
            image=Image.open(img_path),
            script_name=args.script,
            seed=args.seed,
            backend=args.backend,
            global_strength=args.global_strength,
            seed_jitter=not args.disable_jitter,
            pingpong=True,
            fps_gif=args.fps_gif,
            fps_mp4=args.fps_mp4,
            show_overlay_labels=args.debug_overlay,
            mask_state=mask_state,
            drift_thresholds=thresholds,
            timeline_json=timeline,
            use_stabilization=args.stabilize,
            stabilization_alpha=args.stabilize_alpha,
            use_parallax=args.parallax,
            parallax_strength=args.parallax_strength,
            identity_prompt=args.identity_prompt,
            enable_histogram_match=not args.disable_hist_match,
        )
        print(f"Processed {img_path.name} → {folder}")
        print(json.dumps(exports, indent=2))


__all__ = [
    "DEFAULT_SCRIPT",
    "SCRIPT_CHOICES",
    "mask_state_for_script",
    "get_mask_image",
    "save_mask_image",
    "clear_mask_image",
    "sanitize_mask_image",
    "timeline_rows_to_json",
    "timeline_json_to_rows",
    "build_drift_thresholds",
    "handle_generate",
    "handle_batch",
    "run_pipeline",
    "run_cli",
]
