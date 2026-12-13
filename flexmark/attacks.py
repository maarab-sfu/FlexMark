"""Simple image distortions for trying FlexMark's robustness in the demo.

These are plain PIL/numpy versions of a few transforms from the paper's
noise layers, applied to real image files rather than tensors.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ATTACKS = ["None", "JPEG", "WebP", "Gaussian blur", "Median filter", "Gaussian noise",
           "Salt & pepper", "Brightness", "Contrast", "Saturation", "Resize"]


def _codec(img: Image.Image, fmt: str, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_attack(img: Image.Image, name: str, strength: float) -> Image.Image:
    """Apply ``name`` with a strength in [0, 1] (0 = mild, 1 = harsh)."""
    img = img.convert("RGB")
    s = float(np.clip(strength, 0.0, 1.0))
    rng = np.random.default_rng(0)
    if name in (None, "", "None"):
        return img
    if name == "JPEG":
        return _codec(img, "JPEG", round(95 - 85 * s))        # Q 95 -> 10
    if name == "WebP":
        return _codec(img, "WEBP", round(95 - 85 * s))
    if name == "Gaussian blur":
        return img.filter(ImageFilter.GaussianBlur(radius=0.5 + 2.5 * s))
    if name == "Median filter":
        return img.filter(ImageFilter.MedianFilter(size=3 if s < 0.5 else 5))
    if name == "Gaussian noise":
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr + rng.normal(0, 0.01 + 0.07 * s, arr.shape)
        return Image.fromarray((arr.clip(0, 1) * 255).astype(np.uint8))
    if name == "Salt & pepper":
        arr = np.asarray(img).copy()
        mask = rng.random(arr.shape[:2])
        amount = 0.01 + 0.09 * s
        arr[mask < amount / 2] = 0
        arr[mask > 1 - amount / 2] = 255
        return Image.fromarray(arr)
    if name in ("Brightness", "Contrast", "Saturation"):
        enh = {"Brightness": ImageEnhance.Brightness, "Contrast": ImageEnhance.Contrast,
               "Saturation": ImageEnhance.Color}[name]
        return enh(img).enhance(1.0 + 1.0 * s)
    if name == "Resize":
        w, h = img.size
        f = 1.0 - 0.75 * s
        small = img.resize((max(8, int(w * f)), max(8, int(h * f))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    raise ValueError(f"unknown attack {name!r}")
