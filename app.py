from __future__ import annotations

import argparse

from pro.app_core import DEFAULT_SCRIPT, run_cli
from pro.ui_builder import build_ui

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    pass


def create_arg_parser() -> argparse.ArgumentParser:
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
    return parser


def main() -> None:
    parser = create_arg_parser()
    args, _ = parser.parse_known_args()
    if args.cli:
        run_cli(args)
        return

    demo = build_ui()
    demo.launch()


if __name__ == "__main__":
    main()
