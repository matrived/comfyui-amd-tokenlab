"""Convert ComfyUI IMAGE tensors to PNG data URLs for vision requests.

ComfyUI passes images as float tensors shaped [batch, height, width, channels]
with values in 0..1.
"""

from __future__ import annotations

import base64
import io
from typing import Any, List

import numpy as np
from PIL import Image

# Longest side sent to the API. Larger images are downscaled (aspect ratio kept);
# vision models resize internally anyway, and this keeps requests small.
MAX_SIDE = 1536
MAX_BATCH = 16

_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def _to_numpy(images: Any) -> np.ndarray:
    if hasattr(images, "detach"):
        images = images.detach()
    if hasattr(images, "cpu"):
        images = images.cpu()
    if hasattr(images, "float") and not isinstance(images, np.ndarray):
        images = images.float()
    if hasattr(images, "numpy") and not isinstance(images, np.ndarray):
        images = images.numpy()
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 2:  # H, W
        arr = arr[None, :, :, None]
    elif arr.ndim == 3:  # H, W, C
        arr = arr[None]
    if arr.ndim != 4:
        raise ValueError(f"Expected an IMAGE tensor shaped [batch, height, width, channels], got {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError("The IMAGE input is an empty batch.")
    return arr


def batch_size(images: Any) -> int:
    return int(_to_numpy(images).shape[0])


def tensor_to_pil(images: Any, index: int = 0) -> Image.Image:
    arr = _to_numpy(images)[index]
    pixels = np.clip(255.0 * arr, 0, 255).astype(np.uint8)
    channels = pixels.shape[-1]
    if channels == 1:
        return Image.fromarray(np.ascontiguousarray(pixels[:, :, 0])).convert("RGB")
    if channels == 3:
        return Image.fromarray(pixels)
    if channels == 4:
        return Image.fromarray(pixels).convert("RGB")
    raise ValueError(f"Unsupported number of image channels: {channels}.")


def pil_to_png_data_url(img: Image.Image, max_side: int = MAX_SIDE) -> str:
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(new_size, _LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, compress_level=6)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def image_to_data_urls(images: Any, mode: str = "first", max_side: int = MAX_SIDE) -> List[str]:
    """PNG data URLs for the first image, or for each image (up to MAX_BATCH)."""
    count = batch_size(images)
    if mode == "each":
        if count > MAX_BATCH:
            raise ValueError(
                f"The batch has {count} images; 'each image' mode handles up to {MAX_BATCH} per run. "
                "Split the batch or use 'first image'."
            )
        indices = range(count)
    else:
        indices = range(1)
    return [pil_to_png_data_url(tensor_to_pil(images, i), max_side=max_side) for i in indices]
