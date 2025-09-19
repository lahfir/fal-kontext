"""
Local backend stub for FLUX.1 Kontext [dev].
Documented in README; returns the input image unchanged.
You can wire Diffusers or ComfyUI HTTP here to run fully offline.
"""
from PIL import Image


def init() -> None:
    # If you implement local, load weights / configure client here.
    pass


def apply_edit(
    image: Image.Image,
    prompt: str,
    negative_prompt: str = "",
    strength: float = 0.3,
    seed: int = 0,
    region_hint: str = "global",
) -> Image.Image:
    # TODO: Replace with your local inference call.
    # For now, this is a passthrough so the app keeps working without local.
    return image
