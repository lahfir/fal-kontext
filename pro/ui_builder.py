"""Gradio UI builder for Kontext Loops PRO."""
from __future__ import annotations

import gradio as gr

from pro.app_core import (
    DEFAULT_SCRIPT,
    SCRIPT_CHOICES,
    clear_mask_image,
    get_mask_image,
    handle_batch,
    handle_generate,
    mask_state_for_script,
    sanitize_mask_image,
    save_mask_image,
    timeline_json_to_rows,
    timeline_rows_to_json,
)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Kontext Loops PRO — FLUX.1 Kontext [dev]") as demo:
        gr.Markdown(
            """
# Kontext Loops PRO
Masks, Drift Guard, Parallax spice, motion graphs, and batch exports — all powered by FLUX.1 Kontext [dev].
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
                    global_strength = gr.Slider(0.1, 1.5, value=1.0, step=0.05, label="Global strength")
                    seed_jitter = gr.Checkbox(True, label="Seed jitter")
                    pingpong = gr.Checkbox(True, label="Ping-pong loop")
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
                mask_editor = gr.Image(label="Mask painter", image_mode="L", type="pil", height=300)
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
                enable_clip = gr.Checkbox(True, label="Use CLIP guard when available")
                histogram_match = gr.Checkbox(True, label="Match histograms to original")
            with gr.Accordion("Stabilization & Parallax", open=False):
                stabilization_enabled = gr.Checkbox(True, label="Temporal stabilization (optical flow)")
                stabilization_alpha = gr.Slider(0.5, 1.0, value=0.85, step=0.01, label="Cross-fade alpha")
                parallax_enabled = gr.Checkbox(False, label="Parallax spice (MiDaS fallback if unavailable)")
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
            timeline_plot = gr.Plot(label="Intensity curve")
            with gr.Row():
                load_timeline = gr.Button("Load JSON")
                save_timeline = gr.Button("Save JSON")

        with gr.Tab("Batch"):
            input_dir = gr.Textbox(label="Input directory of stills")
            batch_run = gr.Button("Run Batch & Storyboard", variant="secondary")
            batch_log = gr.Textbox(label="Batch log", lines=12)

        mask_state = gr.State({})

        def on_script_change(script_name):
            state, slugs = mask_state_for_script(script_name)
            first = slugs[0] if slugs else None
            mask_img = get_mask_image(script_name, first) if first else None
            return gr.update(choices=slugs, value=first), mask_img, state

        def on_mask_step(script_name, step_slug):
            if not script_name or not step_slug:
                return None, gr.update(value="Select a step", visible=True)
            mask_img = get_mask_image(script_name, step_slug)
            if mask_img is None:
                return None, gr.update(value="No mask stored.", visible=True)
            return mask_img, gr.update(value=f"Loaded mask for {step_slug}", visible=True)

        def save_mask(script_name, step_slug, mask_img, state):
            if mask_img is None:
                raise gr.Error("Paint or load a mask first.")
            binary = sanitize_mask_image(mask_img)
            path = save_mask_image(script_name, step_slug, binary)
            new_state = dict(state or {})
            new_state[step_slug] = str(path)
            return new_state, binary, gr.update(value=f"Saved mask → {path}", visible=True)

        def clear_mask(script_name, step_slug, state):
            clear_mask_image(script_name, step_slug)
            new_state = dict(state or {})
            new_state.pop(step_slug, None)
            return new_state, None, gr.update(value="Mask cleared.", visible=True)

        script.change(on_script_change, inputs=script, outputs=[mask_step, mask_editor, mask_state])
        mask_step.change(on_mask_step, inputs=[script, mask_step], outputs=[mask_editor, mask_status])
        load_mask_btn.click(on_mask_step, inputs=[script, mask_step], outputs=[mask_editor, mask_status])
        save_mask_btn.click(save_mask, inputs=[script, mask_step, mask_editor, mask_state], outputs=[mask_state, mask_editor, mask_status])
        clear_mask_btn.click(clear_mask, inputs=[script, mask_step, mask_state], outputs=[mask_state, mask_editor, mask_status])

        timeline_df.change(timeline_rows_to_json, inputs=timeline_df, outputs=[timeline_json, timeline_plot])
        save_timeline.click(timeline_rows_to_json, inputs=timeline_df, outputs=[timeline_json, timeline_plot])
        load_timeline.click(timeline_json_to_rows, inputs=timeline_json, outputs=[timeline_df, timeline_plot])

        base_inputs = [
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
        ]

        generate_inputs = [image, *base_inputs]
        batch_inputs = [input_dir, *base_inputs]

        generate_btn.click(handle_generate, inputs=generate_inputs, outputs=[gallery, preview, info])
        batch_run.click(handle_batch, inputs=batch_inputs, outputs=batch_log)

        if DEFAULT_SCRIPT:
            demo.load(lambda: on_script_change(DEFAULT_SCRIPT), None, [mask_step, mask_editor, mask_state])

    return demo


__all__ = ["build_ui"]
