"""
FAL backend for FLUX.1 Kontext [dev] editing.
Requires:
  pip install fal-client requests pillow
Env:
  export FAL_KEY=YOUR_FAL_API_KEY   # or FAL_API_KEY, which will be mapped to FAL_KEY automatically
"""
import io
import os
from typing import Optional, Any, Dict

import requests
from PIL import Image


_STATE = {"ready": False}


def init() -> None:
    """Idempotent init; verifies SDK and API key."""
    if _STATE["ready"]:
        return
    try:
        import fal_client  # noqa: F401
    except Exception as e:
        raise RuntimeError("fal-client not installed. Run: pip install fal-client") from e

    # Map FAL_API_KEY -> FAL_KEY if only former is set
    if os.getenv("FAL_KEY") is None and os.getenv("FAL_API_KEY"):
        os.environ["FAL_KEY"] = os.getenv("FAL_API_KEY")

    if os.getenv("FAL_KEY") is None:
        raise RuntimeError("Missing FAL API key. Set FAL_KEY or FAL_API_KEY in your env or .env.")

    _STATE["ready"] = True


def _image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf.read()


def _upload_image_to_fal(img: Image.Image) -> str:
    """Upload PIL image bytes to FAL storage and return a URL."""
    import fal_client

    data = _image_to_bytes(img, "PNG")
    url: Optional[str] = None
    up: Optional[Any] = None

    # fal-client >=0.5 requires an explicit content_type argument
    try:
        up = fal_client.upload(data, "image/png")  # type: ignore[attr-defined]
    except TypeError:
        # Older SDKs accepted only the data argument
        up = fal_client.upload(data)  # type: ignore[attr-defined]
    except Exception as e:
        # Some releases expose helper upload_* utilities
        for helper in ("upload_image", "upload_file"):
            fn = getattr(fal_client, helper, None)
            if fn is None:
                continue
            try:
                up = fn(data, "image/png")  # type: ignore[misc]
                break
            except TypeError:
                # Some helpers accept default-inferred content types
                up = fn(data)  # type: ignore[misc]
                break
            except Exception:
                up = None
        if up is None:
            raise RuntimeError(
                "Failed to upload image via fal_client. Upgrade SDK: pip install -U fal-client"
            ) from e

    if up is None:
        raise RuntimeError("FAL upload returned no payload.")

    if isinstance(up, str):
        url = up
    elif isinstance(up, dict):
        url = up.get("url") or up.get("image_url") or up.get("href")
    else:
        url = getattr(up, "url", None)

    if not url:
        raise RuntimeError("FAL upload returned no URL.")
    return url


def _extract_first_image_url(result: Dict[str, Any]) -> Optional[str]:
    """Robustly pull an image URL out of various FAL response shapes."""
    if not isinstance(result, dict):
        return None

    # Common containers
    for key in ("images", "image", "output", "outputs", "content", "data"):
        if key in result:
            obj = result[key]
            # dict
            if isinstance(obj, dict):
                for k in ("url", "image_url", "href"):
                    if isinstance(obj.get(k), str):
                        return obj[k]
            # list of dicts
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        for k in ("url", "image_url", "href"):
                            if isinstance(item.get(k), str):
                                return item[k]

    # top-level url fallback
    for k in ("url", "image_url", "href"):
        v = result.get(k)
        if isinstance(v, str):
            return v
    return None


def _download_image(url: str) -> Image.Image:
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGBA")


def apply_edit(
    image: Image.Image,
    prompt: str,
    negative_prompt: str = "",
    strength: float = 0.3,  # kept for API compatibility (endpoint doesn't expose)
    seed: int = 0,          # kept for compatibility (endpoint doesn't expose)
    region_hint: str = "global",  # not used by this endpoint
) -> Image.Image:
    """
    Calls: fal-ai/flux-kontext/dev via fal_client.subscribe
    and returns a single edited PIL image.
    """
    init()  # ensure ready
    import fal_client

    # Combine negative_prompt into main prompt as constraints (API snippet has no separate field)
    combined_prompt = prompt.strip()
    if negative_prompt:
        combined_prompt += "\n\nConstraints: " + negative_prompt.strip()

    image_url = _upload_image_to_fal(image)

    args = {
        "prompt": combined_prompt,
        "image_url": image_url,
        "num_inference_steps": 28,
        "guidance_scale": 2.5,
        "num_images": 1,
        "enable_safety_checker": True,
        "output_format": "png",
        "acceleration": "none",
        "resolution_mode": "match_input",
    }

    def _on_queue_update(update):
        try:
            if isinstance(update, fal_client.InProgress):
                for log in getattr(update, "logs", []) or []:
                    msg = log.get("message")
                    if msg:
                        print(msg)
        except Exception:
            pass

    result = fal_client.subscribe(
        "fal-ai/flux-kontext/dev",
        arguments=args,
        with_logs=True,
        on_queue_update=_on_queue_update,
    )

    out_url = _extract_first_image_url(result)
    if not out_url:
        # Try base64 fallbacks if ever present
        b64 = None
        if isinstance(result, dict):
            b64 = result.get("image_base64") or result.get("output_base64")
        if b64:
            import base64
            data = base64.b64decode(b64)
            return Image.open(io.BytesIO(data)).convert("RGBA")
        raise RuntimeError(f"FAL response had no output URL: {result}")

    return _download_image(out_url)
