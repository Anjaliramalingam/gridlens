"""
Image augmentation pipeline.

Applies style variations, rotation, skew, and scan noise to a PIL Image
or a raw PNG bytes object.

Styles:
    clean       — no augmentation
    printed     — slight sharpening + paper tone
    handdrawn   — edge jitter + pencil texture
    scanned     — blur + noise + slight rotation + yellowing
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


Style = Literal["clean", "printed", "handdrawn", "scanned"]


@dataclass
class AugmentConfig:
    style: Style = "clean"
    rotation_deg: float = 0.0        # positive = counter-clockwise
    skew_deg: float = 0.0            # horizontal shear angle in degrees
    noise_sigma: float = 0.0         # Gaussian noise std (0–50 reasonable)
    jpeg_quality: int = 95           # output JPEG quality (100 = lossless-ish)
    seed: int | None = None


def _pil_to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _cv_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def _rotate(img: Image.Image, deg: float) -> Image.Image:
    return img.rotate(deg, expand=True, fillcolor=(255, 255, 255))


def _skew(img: Image.Image, deg: float) -> Image.Image:
    """Apply horizontal shear."""
    arr = _pil_to_cv(img)
    h, w = arr.shape[:2]
    shear = math_tan(deg)
    M = np.float32([[1, shear, 0], [0, 1, 0]])
    new_w = int(w + abs(shear) * h)
    skewed = cv2.warpAffine(arr, M, (new_w, h), borderValue=(255, 255, 255))
    return _cv_to_pil(skewed)


def math_tan(deg: float) -> float:
    import math
    return math.tan(math.radians(deg))


def _add_gaussian_noise(img: Image.Image, sigma: float, rng: random.Random) -> Image.Image:
    arr = np.array(img.convert("RGB")).astype(np.float32)
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, sigma, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _apply_printed_style(img: Image.Image, rng: random.Random) -> Image.Image:
    # Slight paper yellowish tint
    r, g, b = img.convert("RGB").split()
    r = ImageEnhance.Brightness(r).enhance(1.01)
    g = ImageEnhance.Brightness(g).enhance(0.99)
    b = ImageEnhance.Brightness(b).enhance(0.95)
    img = Image.merge("RGB", (r, g, b))
    img = img.filter(ImageFilter.SHARPEN)
    return img


def _apply_handdrawn_style(img: Image.Image, rng: random.Random) -> Image.Image:
    # Pencil-like: convert to grayscale, add slight noise, reduce contrast
    gray = img.convert("L")
    arr = np.array(gray).astype(np.float32)
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 8, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    result = Image.fromarray(arr).convert("RGB")
    result = ImageEnhance.Contrast(result).enhance(0.85)
    return result


def _apply_scanned_style(img: Image.Image, rng: random.Random) -> Image.Image:
    # Yellow-ish, slight blur, more noise, slight rotation
    img = _apply_printed_style(img, rng)
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
    img = _add_gaussian_noise(img, sigma=rng.uniform(5, 15), rng=rng)
    # Slight random rotation (scan misalignment)
    slight_rot = rng.uniform(-2, 2)
    if abs(slight_rot) > 0.5:
        img = _rotate(img, slight_rot)
    return img


def augment(
    png_bytes: bytes,
    config: AugmentConfig,
) -> bytes:
    """
    Apply augmentation pipeline to raw PNG bytes.
    Returns augmented PNG bytes.
    """
    rng = random.Random(config.seed)
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")

    # Rotation
    if abs(config.rotation_deg) > 0.01:
        img = _rotate(img, config.rotation_deg)

    # Skew
    if abs(config.skew_deg) > 0.01:
        img = _skew(img, config.skew_deg)

    # Style
    if config.style == "printed":
        img = _apply_printed_style(img, rng)
    elif config.style == "handdrawn":
        img = _apply_handdrawn_style(img, rng)
    elif config.style == "scanned":
        img = _apply_scanned_style(img, rng)

    # Gaussian noise
    if config.noise_sigma > 0:
        img = _add_gaussian_noise(img, config.noise_sigma, rng)

    # Encode back to PNG
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def augment_variations(
    png_bytes: bytes,
    styles: list[Style] | None = None,
    base_seed: int = 0,
) -> dict[Style, bytes]:
    """
    Generate one image per style, returning a dict of style → PNG bytes.
    """
    if styles is None:
        styles = ["clean", "printed", "handdrawn", "scanned"]
    result: dict[Style, bytes] = {}
    for i, style in enumerate(styles):
        cfg = AugmentConfig(style=style, seed=base_seed + i)
        if style == "scanned":
            cfg.noise_sigma = 10
        result[style] = augment(png_bytes, cfg)
    return result
