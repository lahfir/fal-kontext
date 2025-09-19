# Kontext Loops PRO — FLUX.1 Kontext [dev]
Kontext Loops now ships with a **pro pipeline**: per-step masks, drift guard with auto-retries, optical-flow smoothing, depth-based parallax, parametric motion graphs, batch/storyboard export, and a headless CLI — all while keeping the original FAL integration intact.

## Run in 90 seconds
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env && sed -i.bak 's/your_fal_api_key_here/REPLACE_ME/' .env  # or edit manually
python app.py
```

> **FAL backend:** set `FAL_KEY` (or `FAL_API_KEY`) before running. The FAL call still uses `fal_client.subscribe("fal-ai/flux-kontext/dev", ...)` with `output_format="png"`.

## UI overview
- **Simple tab:** upload a still, pick a motion script, tune strength/FPS, generate.
- **Pro tab:** paint/store per-step masks, tune feather/dilation/hardness, enable Drift Guard, optical-flow stabilization, and parallax spice.
- **Timeline tab:** author keyframes via DataFrame, preview intensity curves, or load ready-made graphs from `scripts/motion_graphs/`.
- **Batch tab:** drop a folder of stills and run the same recipe across all; outputs land in `outputs/` with contact sheets, CSV summary, MP4/GIF pairs, and JSON reports.

## Masked, feathered compositing
Each step can optionally use a mask saved as `masks/<script_slug>/<step_slug>.png`.
- Paint in the **Masks per step** accordion. Masks are binary PNGs (white=edit, black=preserve).
- Adjust feather, dilation, and hardness per invocation: feather softens edges, dilation grows/shrinks the area, hardness controls falloff.
- If no mask is saved, the step behaves like the legacy unmasked edit.

## Temporal Drift Guard
The **Drift Guard** accordion exposes:
- `min_ssim_prev` and `min_ssim_orig`: reject frames that drift from the previous or the original still.
- Histogram deviation cap (keeps color constancy via `skimage.exposure.match_histograms`).
- Optional CLIP identity boost (using `open-clip-torch`, falling back silently if Torch/CLIP is unavailable).
- Auto-retry bracket with deterministic seed offsets `[+3, +7, +13]`, picking the highest combined score `0.5 * SSIM_prev + 0.2 * SSIM_orig + 0.3 * CLIP`.

## Parallax & temporal stabilization
- **Parallax spice:** depth-aware 2.5D warp using MiDaS small when PyTorch is available; otherwise, a planar parallax fallback. Tunable strength keeps the camera wobble subtle.
- **Temporal stabilization:** Farneback optical flow aligns each new frame to the previous and cross-fades (default α=0.85) to kill micro jitters.

## Motion graphs (timeline)
- Define keyframes with time `t`, `step_ref` (slug from `scripts/motion_scripts.json`), and `intensity ∈ [0,1]`.
- The runner interpolates intensity, augments prompts with deterministic descriptors (`barely`, `subtle`, `moderate`, `strong`), modulates mask softness, and blends toward the previous frame when intensity ≈ 0.
- Author timelines via the DataFrame or load `scripts/motion_graphs/examples.json` for ready-to-run sequences.

## Batch & CLI
- **Batch tab:** point at a folder of JPG/PNG stills, reuse your Pro settings, and generate loops, contact sheets, CSV summaries, and JSON reports per input.
- **CLI:**
  ```bash
  python app.py --cli --input_dir ./still_frames --script "Street — Neon Flicker" \
    --stabilize --parallax --drift_guard --enable_clip --fps_mp4 24 --fps_gif 12
  ```
  Additional flags include `--timeline`, `--disable_jitter`, `--identity_prompt`, `--parallax_strength`, `--stabilize_alpha`, and drift thresholds.

## Export pack
Every run produces:
- `frames/` PNG sequence.
- `preview.gif`, `loop_clean.mp4`, and `loop_debug.mp4` (with overlay metrics).
- `storyboard.jpg` contact sheet (original + frames).
- `summary.csv` (per-frame stats) and `report.json` (full metadata + drift attempts).

## Performance tips
- Disable CLIP if Torch/GPU is unavailable or RAM is tight (CLIP inference can be heavy on CPU).
- Increase `min_ssim_prev` for portraits to avoid identity drift; relax histogram delta for neon/product shots where color swings are desired.
- Keep parallax strength ≤0.4 for faces — higher values are better suited for products or architecture.
- Optical flow smoothing adds CPU cost; disable for rapid prototyping.

## Troubleshooting
| Symptom | Suggested fix |
| --- | --- |
| Drift guard keeps rejecting frames | Lower `min_ssim_prev`, increase mask feather, or widen allowed histogram delta. |
| Neon edges tear after masked edit | Increase mask dilation by 1–2px and lower parallax strength. |
| Frames get darker after retries | Leave histogram matching enabled; it re-aligns to the original palette. |
| Parallax has no effect | Install a Torch build compatible with your platform or reduce strength to trigger planar fallback. |
| Batch run stops early | Check `outputs/<run>/report.json` for the exception details per frame. |

## Demo beats (≤3 min)
1. Show a masked portrait blink: paint eyelids mask → Drift Guard auto-retry → preview GIF.
2. Activate parallax and stabilization on a product still; highlight difference vs baseline.
3. Load the “Neon Pulse” motion graph → run batch on a folder → display contact sheet + debug MP4.

## Folder guide
- `app.py` — Gradio UI + CLI entrypoint.
- `kontext/runner.py` — orchestration pipeline (masks, drift guard, parallax, flow smoothing, exports).
- `pro/` — modular helpers (`masks.py`, `drift.py`, `flow.py`, `depth.py`, `parallax.py`).
- `scripts/motion_scripts.json` — motion scripts with per-step slugs.
- `scripts/motion_graphs/examples.json` — sample timelines.
- `scripts/demo_inputs/` — drop your own stills for batch demos.

## License
Code remains under **Apache-2.0** (`LICENSE`).

Happy looping! 🎞️
