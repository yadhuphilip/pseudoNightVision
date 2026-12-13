"""Colour handling: BGRA to luma, and the display palettes.

Everything downstream of capture works on a single float32 luma plane in
[0, 1]. Colour is *synthesised* at the very end, because in a dark room the
chroma channels carry almost no signal and a great deal of noise.
"""

from __future__ import annotations

import cv2
import numpy as np

# BGR order, matching OpenCV.
_LUMA_BGR = np.array([0.114, 0.587, 0.299], dtype=np.float32)

# Control points are (position, (r, g, b)) in 0..1. Each palette is a monotonic
# ramp: brightness must always map to a unique colour or the image band
# falsely and details become ambiguous.
_PALETTE_STOPS: dict[str, list[tuple[float, tuple[float, float, float]]]] = {
    # P43 / P20 phosphor: dark green shadows, hot mint highlights.
    "green": [
        (0.00, (0.000, 0.000, 0.000)),
        (0.30, (0.008, 0.090, 0.014)),
        (0.60, (0.030, 0.330, 0.060)),
        (0.82, (0.130, 0.720, 0.200)),
        (1.00, (0.620, 1.000, 0.740)),
    ],
    # Ironbow: the classic thermal ramp.
    "ironbow": [
        (0.00, (0.000, 0.000, 0.000)),
        (0.18, (0.040, 0.000, 0.180)),
        (0.38, (0.330, 0.010, 0.420)),
        (0.55, (0.720, 0.060, 0.190)),
        (0.72, (0.980, 0.300, 0.030)),
        (0.86, (1.000, 0.680, 0.060)),
        (1.00, (1.000, 0.980, 0.780)),
    ],
    "amber": [
        (0.00, (0.000, 0.000, 0.000)),
        (0.40, (0.120, 0.050, 0.000)),
        (0.75, (0.620, 0.310, 0.020)),
        (1.00, (1.000, 0.880, 0.620)),
    ],
    "gray": [
        (0.00, (0.000, 0.000, 0.000)),
        (1.00, (1.000, 1.000, 1.000)),
    ],
}

# Palettes supplied by OpenCV's colormap tables.
_CV_PALETTES = {
    "inferno": cv2.COLORMAP_INFERNO,
    "whitehot": cv2.COLORMAP_BONE,
}

_LUT_CACHE: dict[str, np.ndarray] = {}


def bgra_to_gray(bgra: np.ndarray) -> np.ndarray:
    """Convert a BGRA uint8 frame to a float32 luma plane in [0, 1]."""
    if bgra.ndim == 2:
        return bgra.astype(np.float32) / 255.0
    if bgra.shape[2] == 4:
        code = cv2.COLOR_BGRA2GRAY
    elif bgra.shape[2] == 3:
        code = cv2.COLOR_BGR2GRAY
    else:
        raise ValueError(f"expected 2, 3 or 4 channels, got {bgra.shape}")
    gray = cv2.cvtColor(bgra, code)
    return gray.astype(np.float32) * (1.0 / 255.0)


def to_bgr(bgra: np.ndarray) -> np.ndarray:
    """Drop the alpha channel, mirroring to keep the image selfie-like."""
    if bgra.ndim == 2:
        return cv2.cvtColor(bgra, cv2.COLOR_GRAY2BGR)
    if bgra.shape[2] == 4:
        return cv2.flip(bgra[:, :, :3], 1)
    return cv2.flip(bgra, 1)


def _build_lut(name: str) -> np.ndarray:
    stops = _PALETTE_STOPS[name]
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    rgb = np.array([s[1] for s in stops], dtype=np.float32)
    for channel in range(3):
        values = np.interp(xs, pos, rgb[:, channel])
        lut[:, 0, channel] = np.clip(values * 255.0, 0, 255).astype(np.uint8)
    # LUT stores RGB; OpenCV wants BGR.
    return lut[:, :, ::-1].copy()


def lut_for(name: str) -> np.ndarray:
    if name not in _LUT_CACHE:
        _LUT_CACHE[name] = _build_lut(name)
    return _LUT_CACHE[name]


def apply_palette(gray_u8: np.ndarray, name: str) -> np.ndarray:
    """Map a single-channel uint8 image through a palette into BGR uint8."""
    if gray_u8.ndim == 3:
        gray_u8 = cv2.cvtColor(gray_u8, cv2.COLOR_BGR2GRAY)
    if name in _CV_PALETTES:
        out = cv2.applyColorMap(gray_u8, _CV_PALETTES[name])
        return out
    if name not in _PALETTE_STOPS:
        raise KeyError(f"unknown palette {name!r}; choose from {list_palettes()}")
    return cv2.LUT(cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR), lut_for(name))


def list_palettes() -> list[str]:
    return sorted(set(_PALETTE_STOPS) | set(_CV_PALETTES))


def palette_strip(palettes: list[str], width: int = 768, height: int = 64) -> np.ndarray:
    """A preview strip of every palette, used by ``tools/palette_preview.py``."""
    ramp = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    tiles = [apply_palette(ramp, p) for p in palettes]
    strip = np.vstack(tiles)
    for i, name in enumerate(palettes):
        cv2.putText(
            strip,
            name,
            (8, i * height + height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return strip
