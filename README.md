# Kontext Loops — FLUX.1 Kontext [dev]
Turn **one image** into a short, seamless **loop** (MP4/GIF) by chaining tiny, identity-preserving edits with **FLUX.1 Kontext [dev]**.  
This repurposes an image **editor** as a **temporal engine**: sequential edits → frames → ping-pong loop.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # set FAL_KEY=...
python app.py
```

* **Backend:** FAL (default). Set `FAL_KEY` (or `FAL_API_KEY`) in `.env` or your shell.
* **Local mode:** Provided as a stub (`kontext/local_backend.py`). See “Local (optional)” below.

## How it works

1. Upload a photo and pick a **motion script** (e.g., “Portrait — Blink & Smile”).
2. For each step, we call `fal-ai/flux-kontext/dev` via `fal-client.subscribe`, preserving identity/pose while changing one detail.
3. We save the frames and generate a **ping-pong loop** (forward + reverse) for smooth motion.

## Motion scripts

Located at `scripts/motion_scripts.json` (6 included):

* Portrait — Blink & Smile
* Portrait — Micro Tilt
* Street — Neon Flicker
* Street — Light Rain Start/Stop
* Product — Light Sweep
* Product — Condensation

Each step includes:

* `name`
* `prompt` and `negative_prompt` (explicit preservation constraints)
* `region_hint` (future masks; not used by FAL endpoint)
* `strength` (UI global multiplier scales this)

## FAL backend (default)

We call:

```
fal_client.subscribe("fal-ai/flux-kontext/dev", arguments={...})
```

Arguments used:

* `prompt` (with `negative_prompt` appended as “Constraints:”),
* `image_url` (we upload your input via `fal_client.upload` / `fal_client.storage.upload`),
* `num_inference_steps: 28`, `guidance_scale: 2.5`,
* `num_images: 1`, `enable_safety_checker: true`,
* `output_format: "png"`, `acceleration: "none"`,
* `resolution_mode: "match_input"`.

> API key: set `FAL_KEY` or `FAL_API_KEY`.

## Local (optional)

`kontext/local_backend.py` is a passthrough stub so the UI runs without local inference.
If you want fully offline:

* Load Kontext [dev] weights via Diffusers or run a **ComfyUI** workflow server.
* Implement `init()` & `apply_edit()` with your local client (same signature).
* You can add masks later using `region_hint` (e.g., eyes/mouth/sign).

## Rendering (ffmpeg)

Either use the **inline commands** shown after generation, or:

```bash
bash scripts/ffmpeg.sh outputs/<your_frames_dir> 12 24
# -> loop.gif and loop.mp4 in the current directory
```

## Demo video (≤3 min) — suggested beats

1. Hook: static → looping GIF side-by-side.
2. How: show 4 edits → frames → ping-pong loop.
3. Second example: street neon flicker; third: product light sweep.
4. Close: “Built for FLUX.1 Kontext [dev] — turning an editor into a motion engine.”

## Submission checklist

* [x] Uses **FLUX.1 Kontext [dev]** clearly (FAL calls).
* [x] Repo public with README and sample scripts.
* [x] <3-minute demo video.
* [x] Category: **Best Overall** (optionally **Best Local Use Case** if you implement local).

## License & content

* Code: **Apache-2.0** (see `LICENSE`).
* Only use images you have rights to edit; avoid sensitive/unsafe content.

---

**Deadline:** Sep 25, 2025 @ 5:45pm EDT (Devpost).

