from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
from PIL import Image

from kontext.runner import (
    build_contact_sheet,
    build_motion_steps,
    discretize_motion_graph,
    export_videos,
    generate_frames,
    get_motion_script_by_name,
    list_motion_scripts,
    make_preview_gif,
    save_debug_frames,
    save_frames,
    write_report,
    write_summary_csv,
)
from pro.drift import DriftThresholds
from pro.masks import MaskSettings, load_mask, save_mask

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    pass

ROOT = Path(__file__).parent.resolve()
SCRIPTS_PATH = ROOT / "scripts" / "motion_scripts.json"
MOTION_GRAPH_PATH = ROOT / "scripts" / "motion_graphs"
MASK_STORE = ROOT / "masks"
DEMO_INPUTS = ROOT / "scripts" / "demo_inputs"

if not SCRIPTS_PATH.exists():
    raise RuntimeError(f"Missing scripts file at {SCRIPTS_PATH}")

SCRIPTS = list_motion_scripts(SCRIPTS_PATH)
SCRIPT_CHOICES = [s["name"] for s in SCRIPTS]
SCRIPT_LOOKUP = {s["name"]: s for s in SCRIPTS}
DEFAULT_SCRIPT = SCRIPT_CHOICES[0] if SCRIPT_CHOICES else None


def sanitize_mask_image(mask_img: Image.Image) -> Image.Image:
    if mask_img is None:
        raise ValueError("Mask image missing")
    if mask_img.mode not in ("L", "LA"):
        if mask_img.mode == "RGBA":
            mask_img = mask_img.split()[-1]
        else:
            mask_img = mask_img.convert("L")
    if mask_img.mode == "LA":
        mask_img = mask_img.split()[1]
    binary = mask_img.point(lambda v: 255 if v > 8 else 0)
    return binary


def ensure_mask_dir(script_slug: str) -> Path:
    path = MASK_STORE / script_slug
    path.mkdir(parents=True, exist_ok=True)
    return path


def mask_path(script_slug: str, step_slug: str) -> Path:
    return ensure_mask_dir(script_slug) / f"{step_slug}.png"


def load_known_masks(script_name: str) -> Dict[str, Image.Image]:
    script = SCRIPT_LOOKUP.get(script_name)
    if not script:
        return {}
    slug = script.get("slug", script_name.replace(" ", "_").lower())
    steps = build_motion_steps(script)
    result: Dict[str, Image.Image] = {}
    for step in steps:
        path = mask_path(slug, step.slug)
        mask = load_mask(path)
        if mask:
            result[step.slug] = mask
    return result


def mask_state_for_script(script_name: str) -> Tuple[Dict[str, str], List[str]]:
    script = SCRIPT_LOOKUP.get(script_name)
    if not script:
        return {}, []
    script_slug = script.get("slug", script_name.replace(" ", "_").lower())
    steps = build_motion_steps(script)
    state: Dict[str, str] = {}
    for step in steps:
        path = mask_path(script_slug, step.slug)
        if path.exists():
            state[step.slug] = str(path)
    return state, [step.slug for step in steps]


def gather_mask_settings(step_slugs: List[str], defaults: MaskSettings) -> Dict[str, MaskSettings]:
    settings: Dict[str, MaskSettings] = {}
    for slug in step_slugs:
        settings[slug] = defaults
    return settings


def script_slug(script_name: str) -> str:
    script = SCRIPT_LOOKUP.get(script_name)
    if not script:
        return script_name.replace(" ", "_").lower()
    return script.get("slug", script_name.replace(" ", "_").lower())


def load_mask_for_step(script_name: str, step_slug: str, size: Optional[Tuple[int, int]] = None) -> Optional[Image.Image]:
    if not step_slug:
        return None
    path = mask_path(script_slug(script_name), step_slug)
    return load_mask(path, size=size)


def to_component_mask(mask: Optional[Image.Image]) -> Optional[Image.Image]:
    return mask


def resolve_masks(mask_state: Dict[str, str], size: Tuple[int, int]) -> Dict[str, Image.Image]:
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
    mask_payload: Dict[str, Image.Image],
    mask_config: Dict[str, MaskSettings],
    drift_thresholds: Optional[DriftThresholds],
    timeline: Optional[Dict],
    use_stabilization: bool,
    stabilization_alpha: float,
    use_parallax: bool,
    parallax_strength: float,
    identity_prompt: str,
    enable_histogram_match: bool,
) -> Tuple[List[Image.Image], List[Dict], Path, Dict[str, str]]:
    script = SCRIPT_LOOKUP[script_name]
    frames, records = generate_frames(
        image=image,
        script=script,
        seed=seed,
        backend=backend,
        strength_multiplier=global_strength,
        seed_jitter=seed_jitter,
        show_overlay_labels=show_overlay_labels,
        masks=mask_payload,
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
    debug_dir = save_debug_frames(frames, records, folder)

    gif_bytes = make_preview_gif(frames, fps=fps_gif, do_ping_pong=pingpong)
    gif_path = folder / "preview.gif"
    gif_path.write_bytes(gif_bytes)

    exports = export_videos(folder, fps_gif=fps_gif, fps_mp4=fps_mp4, pingpong=pingpong)
    debug_exports = export_videos(debug_dir, fps_gif=fps_gif, fps_mp4=fps_mp4, pingpong=pingpong)
    if "loop_clean.mp4" in debug_exports:
        debug_target = debug_dir.parent / "loop_debug.mp4"
        os.replace(debug_exports["loop_clean.mp4"], debug_target)
        exports["loop_debug.mp4"] = str(debug_target)

    sheet = build_contact_sheet(image, frames)
    sheet_path = folder / "storyboard.jpg"
    sheet.save(sheet_path)
    exports["storyboard.jpg"] = str(sheet_path)

    csv_path = write_summary_csv(folder, records)
    exports["summary.csv"] = str(csv_path)

    report_path = write_report(
        folder,
        records,
        extra={
            "script": script_name,
            "seed": seed,
            "backend": backend,
            "strength": global_strength,
            "seed_jitter": seed_jitter,
            "drift_thresholds": dataclasses.asdict(drift_thresholds) if drift_thresholds else None,
            "timeline": timeline,
            "use_stabilization": use_stabilization,
            "use_parallax": use_parallax,
        },
    )
    exports["report.json"] = str(report_path)
    exports["preview.gif"] = str(gif_path)

    info = {
        "frames_dir": str(folder),
        "gif": str(gif_path),
        "exports": exports,
    }
    return frames, [dataclasses.asdict(r) for r in records], folder, info


def build_drift_thresholds(enable: bool, ssim_prev: float, ssim_orig: float, hist_delta: float, enable_clip: bool) -> Optional[DriftThresholds]:
    if not enable:
        return None
    return DriftThresholds(
        min_ssim_prev=ssim_prev,
        min_ssim_orig=ssim_orig,
        max_hist_delta=hist_delta,
        enable_clip=enable_clip,
    )


def frames_to_gallery(frames: List[Image.Image]) -> List[Image.Image]:
    return [frame.convert("RGBA") for frame in frames]


def on_generate(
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
        raise gr.Error("Upload an image first.")
    script = SCRIPT_LOOKUP.get(script_name)
    if script is None:
        raise gr.Error("Motion script not found.")

    masks: Dict[str, Image.Image] = {}
    for slug, path in (mask_state or {}).items():
        if path:
            path_obj = Path(path)
            if path_obj.exists():
                mask = load_mask(path_obj, size=image.size)
                if mask:
                    masks[slug] = mask

    defaults = MaskSettings()
    mask_config = {slug: defaults for slug in masks.keys()}

    timeline = json.loads(timeline_json) if timeline_json else None
    thresholds = build_drift_thresholds(drift_enabled, ssim_prev, ssim_orig, hist_delta, enable_clip)

    frames, records, folder, info = run_pipeline(
        image=image,
        script_name=script_name,
        seed=int(seed),
        backend=backend,
        global_strength=float(global_strength),
        seed_jitter=bool(seed_jitter),
        pingpong=pingpong,
        fps_gif=int(fps_gif),
        fps_mp4=int(fps_mp4),
        show_overlay_labels=show_overlay_labels,
        mask_payload=masks,
        mask_config=mask_config,
        drift_thresholds=thresholds,
        timeline=timeline,
        use_stabilization=stabilization_enabled,
        stabilization_alpha=stabilization_alpha,
        use_parallax=parallax_enabled,
        parallax_strength=parallax_strength,
        identity_prompt=identity_prompt,
        enable_histogram_match=histogram_match,
    )

    info_lines = [f"Frames saved to: {info['frames_dir']}"]
    for key, value in info["exports"].items():
        info_lines.append(f"{key}: {value}")

    return frames_to_gallery(frames), info["exports"].get("preview.gif"), "\n".join(info_lines)


# -- CLI ---------------------------------------------------------------------------------------

def run_cli(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise SystemExit(f"Input dir not found: {input_dir}")

    script_name = args.script
    if script_name not in SCRIPT_LOOKUP:
        raise SystemExit(f"Script not found: {script_name}")

    images = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not images:
        raise SystemExit("No images found in input dir.")

    thresholds = build_drift_thresholds(
        args.drift_guard,
        args.min_ssim_prev,
        args.min_ssim_orig,
        args.max_hist_delta,
        args.enable_clip,
    )

    mask_payload = load_known_masks(script_name)
    mask_config = gather_mask_settings(list(mask_payload.keys()), MaskSettings())

    timeline = None
    if args.timeline:
        timeline_path = Path(args.timeline)
        if not timeline_path.exists():
            raise SystemExit(f"Timeline file missing: {timeline_path}")
        timeline = json.loads(timeline_path.read_text(encoding="utf-8"))

    for img_path in images:
        image = Image.open(img_path)
        frames, records, folder, info = run_pipeline(
            image=image,
            script_name=script_name,
            seed=args.seed,
            backend=args.backend,
            global_strength=args.global_strength,
            seed_jitter=not args.disable_jitter,
            pingpong=True,
            fps_gif=args.fps_gif,
            fps_mp4=args.fps_mp4,
            show_overlay_labels=args.debug_overlay,
            mask_payload=mask_payload,
            mask_config=mask_config,
            drift_thresholds=thresholds,
            timeline=timeline,
            use_stabilization=args.stabilize,
            stabilization_alpha=args.stabilize_alpha,
            use_parallax=args.parallax,
            parallax_strength=args.parallax_strength,
            identity_prompt=args.identity_prompt,
            enable_histogram_match=not args.disable_hist_match,
        )
        print(f"Processed {img_path.name} -> {folder}")
        print(json.dumps(info["exports"], indent=2))


# -- UI construction ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Kontext Loops PRO — FLUX.1 Kontext [dev]") as demo:
        gr.Markdown(
            """
# Kontext Loops PRO
Upload a still, pick a motion script or timeline, paint per-step masks, and let Drift Guard + Parallax + Flow-Stabilization craft buttery loops.
            """
        )

        with gr.Tab("Simple"):
            with gr.Row():
                with gr.Column():
                    image = gr.Image(type="pil", label="Upload image")
                    script = gr.Dropdown(SCRIPT_CHOICES, value=DEFAULT_SCRIPT, label="Motion script")
                    seed = gr.Slider(0, 999_999, value=12345, step=1, label="Seed")
                    backend = gr.Radio(
                        choices=["FAL (Kontext API)", "local (Kontext)", "dry-run (no model)"],
                        value="FAL (Kontext API)",
                        label="Backend",
                    )
                    global_strength = gr.Slider(0.1, 1.5, value=1.0, step=0.05, label="Global strength multiplier")
                    seed_jitter = gr.Checkbox(value=True, label="Seed jitter")
                    pingpong = gr.Checkbox(value=True, label="Ping-pong loop")
                    fps_gif = gr.Slider(4, 30, value=12, step=1, label="GIF FPS")
                    fps_mp4 = gr.Slider(4, 60, value=24, step=1, label="MP4 FPS")
                    show_overlay = gr.Checkbox(False, label="Overlay debug labels")
                with gr.Column():
                    gallery = gr.Gallery(label="Frames", columns=4, height=320)
                    preview = gr.File(label="Preview GIF")
                    info = gr.Textbox(label="Exports", lines=12)
                    generate_btn = gr.Button("Generate Kontext Loop", variant="primary")

        with gr.Tab("Pro"):
            with gr.Accordion("Masks per step", open=False):
                mask_step = gr.Dropdown(label="Step", choices=[], value=None)
                mask_editor = gr.Image(
                    label="Mask painter",
                    image_mode="L",
                    tool="sketch",
                    type="pil",
                    height=300,
                )
                with gr.Row():
                    load_mask_btn = gr.Button("Load mask")
                    save_mask_btn = gr.Button("Save mask")
                    clear_mask_btn = gr.Button("Clear mask")
                mask_status = gr.Markdown(visible=False)
            with gr.Accordion("Drift Guard", open=False):
                drift_enabled = gr.Checkbox(True, label="Enable Drift Guard")
                ssim_prev = gr.Slider(0.80, 0.99, value=0.92, step=0.01, label="Min SSIM vs previous")
                ssim_orig = gr.Slider(0.70, 0.99, value=0.88, step=0.01, label="Min SSIM vs original")
                hist_delta = gr.Slider(0.01, 0.3, value=0.12, step=0.01, label="Max histogram delta")
                enable_clip = gr.Checkbox(True, label="Use CLIP identity boost when available")
                histogram_match = gr.Checkbox(True, label="Match histograms for color constancy")
            with gr.Accordion("Stabilization & Parallax", open=False):
                stabilization_enabled = gr.Checkbox(True, label="Temporal stabilization (optical flow)")
                stabilization_alpha = gr.Slider(0.5, 1.0, value=0.85, step=0.01, label="Cross-fade alpha")
                parallax_enabled = gr.Checkbox(False, label="Parallax spice (MiDaS or planar fallback)")
                parallax_strength = gr.Slider(0.1, 1.0, value=0.35, step=0.05, label="Parallax strength")
                identity_prompt = gr.Textbox(label="Identity prompt (CLIP)", placeholder="Describe subject identity")

        with gr.Tab("Timeline"):
            timeline_df = gr.Dataframe(
                headers=["t", "step_ref", "intensity"],
                label="Timeline keyframes",
                datatype=["number", "str", "number"],
                value=[[0.0, "", 0.0], [1.0, "", 1.0]],
                row_count=(2, "dynamic"),
            )
            timeline_json = gr.Textbox(label="Timeline JSON", value="", lines=4)
            with gr.Row():
                load_timeline = gr.Button("Load from JSON")
                save_timeline = gr.Button("Store JSON")

        with gr.Tab("Batch"):
            input_dir = gr.Textbox(label="Input directory of stills")
            batch_run = gr.Button("Run Batch & Storyboard", variant="secondary")
            batch_log = gr.Textbox(label="Batch log", lines=12)

        mask_state = gr.State({})

        def store_timeline(df):
            try:
                keyframes = []
                for row in df:
                    if not row or row[1] == "":
                        continue
                    keyframes.append({"t": float(row[0]), "step_ref": row[1], "intensity": float(row[2])})
                payload = {"keyframes": keyframes}
            except Exception as exc:
                raise gr.Error(f"Invalid timeline rows: {exc}")
            return json.dumps(payload, indent=2)

        def load_timeline_json(text):
            try:
                data = json.loads(text)
                rows = []
                for kf in data.get("keyframes", []):
                    rows.append([kf.get("t", 0.0), kf.get("step_ref", ""), kf.get("intensity", 0.0)])
                if not rows:
                    rows = [[0.0, "", 0.0], [1.0, "", 1.0]]
                return rows
            except Exception as exc:
                raise gr.Error(f"Failed to parse timeline JSON: {exc}")

        save_timeline.click(store_timeline, inputs=timeline_df, outputs=timeline_json)
        load_timeline.click(load_timeline_json, inputs=timeline_json, outputs=timeline_df)

        def handle_script_change(script_name):
            mask_state_value, slugs = mask_state_for_script(script_name)
            first = slugs[0] if slugs else None
            mask_img = load_mask_for_step(script_name, first)
            return (
                gr.Dropdown.update(choices=slugs, value=first),
                to_component_mask(mask_img),
                mask_state_value,
            )

        def handle_mask_step(script_name, step_slug):
            mask_img = load_mask_for_step(script_name, step_slug)
            if mask_img is None:
                return None, gr.update(value="No mask stored.", visible=True)
            return to_component_mask(mask_img), gr.update(value=f"Loaded mask for {step_slug}", visible=True)

        def handle_mask_save(script_name, step_slug, mask_img, current_state):
            if not script_name or not step_slug:
                raise gr.Error("Select a script and step before saving a mask.")
            if mask_img is None:
                raise gr.Error("Paint or load a mask first.")
            binary = sanitize_mask_image(mask_img)
            path = mask_path(script_slug(script_name), step_slug)
            save_mask(path, binary)
            state = dict(current_state or {})
            state[step_slug] = str(path)
            return state, to_component_mask(binary), gr.update(value=f"Saved mask → {path}", visible=True)

        def handle_mask_clear(script_name, step_slug, current_state):
            if not script_name or not step_slug:
                return current_state, None, gr.update(value="Select a step to clear.", visible=True)
            path = mask_path(script_slug(script_name), step_slug)
            if path.exists():
                path.unlink()
            state = dict(current_state or {})
            state.pop(step_slug, None)
            return state, None, gr.update(value="Mask cleared.", visible=True)

        script.change(handle_script_change, inputs=script, outputs=[mask_step, mask_editor, mask_state])
        mask_step.change(handle_mask_step, inputs=[script, mask_step], outputs=[mask_editor, mask_status])
        load_mask_btn.click(handle_mask_step, inputs=[script, mask_step], outputs=[mask_editor, mask_status])
        save_mask_btn.click(handle_mask_save, inputs=[script, mask_step, mask_editor, mask_state], outputs=[mask_state, mask_editor, mask_status])
        clear_mask_btn.click(handle_mask_clear, inputs=[script, mask_step, mask_state], outputs=[mask_state, mask_editor, mask_status])

        generate_btn.click(
            on_generate,
            inputs=[
                image,
                script,
                seed,
                backend,
                global_strength,
                seed_jitter,
                pingpong,
                fps_gif,
                fps_mp4,
                show_overlay,
                drift_enabled,
                ssim_prev,
                ssim_orig,
                hist_delta,
                enable_clip,
                stabilization_enabled,
                stabilization_alpha,
                parallax_enabled,
                parallax_strength,
                identity_prompt,
                mask_state,
                timeline_json,
                histogram_match,
            ],
            outputs=[gallery, preview, info],
        )

        def run_batch(directory, script_name, *args):
            if not directory:
                return "Provide an input directory."
            try:
                argv = [
                    "--cli",
                    "--input_dir",
                    directory,
                    "--script",
                    script_name,
                ]
                return "CLI command: python app.py " + " ".join(argv)
            except Exception as exc:
                return f"Batch failed: {exc}";

        batch_run.click(run_batch, inputs=[input_dir, script], outputs=batch_log)

        timeline_df.change(store_timeline, inputs=timeline_df, outputs=timeline_json)

        def init_masks():
            if DEFAULT_SCRIPT is None:
                return gr.update(choices=[], value=None), None, {}
            return handle_script_change(DEFAULT_SCRIPT)

        demo.load(init_masks, None, [mask_step, mask_editor, mask_state])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Kontext Loops PRO")
    parser.add_argument("--cli", action="store_true", help="Run in CLI mode")
    parser.add_argument("--input_dir")
    parser.add_argument("--script", default=DEFAULT_SCRIPT)
    parser.add_argument("--timeline")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--backend", default="FAL (Kontext API)")
    parser.add_argument("--global_strength", type=float, default=1.0)
    parser.add_argument("--disable_jitter", action="store_true")
    parser.add_argument("--fps_gif", type=int, default=12)
    parser.add_argument("--fps_mp4", type=int, default=24)
    parser.add_argument("--debug_overlay", action="store_true")
    parser.add_argument("--drift_guard", action="store_true")
    parser.add_argument("--min_ssim_prev", type=float, default=0.92)
    parser.add_argument("--min_ssim_orig", type=float, default=0.88)
    parser.add_argument("--max_hist_delta", type=float, default=0.12)
    parser.add_argument("--enable_clip", action="store_true")
    parser.add_argument("--stabilize", action="store_true")
    parser.add_argument("--stabilize_alpha", type=float, default=0.85)
    parser.add_argument("--parallax", action="store_true")
    parser.add_argument("--parallax_strength", type=float, default=0.35)
    parser.add_argument("--identity_prompt", default="")
    parser.add_argument("--disable_hist_match", action="store_true")

    args, unknown = parser.parse_known_args()
    if args.cli:
        run_cli(args)
        return

    demo = build_ui()
    demo.launch()


if __name__ == "__main__":
    main()
