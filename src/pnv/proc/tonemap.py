"""Tone mapping: the step that turns a dark histogram into a picture.

The order matters more than the maths. Clamp the black floor first, stretch
second, curve third, local contrast last. Stretching before denoising would
amplify exactly the noise we then have to fight.
"""

from __future__ import annotations

import cv2
import numpy as np


def black_clamp(gray: np.ndarray, sigma: float, k: float = 2.0) -> np.ndarray:
    """Subtract a k-sigma pedestal.

    This is the single most effective cosmetic step in the pipeline: the
    "boiling" people see in amplified darkness lives below the real signal, so
    cutting there costs a little shadow detail and buys clean blacks.
    """
    if sigma <= 0 or k <= 0:
        return gray
    return np.maximum(gray - sigma * k, 0.0)


def _percentiles(img: np.ndarray, qs) -> np.ndarray:
    """Percentiles computed on a stride-subsampled proxy for speed."""
    if img.size > 300_000:
        step = int(np.sqrt(img.size / 300_000)) + 1
        img = img[::step, ::step]
    return np.percentile(img, qs)


def percentile_stretch(gray: np.ndarray, lo_p: float = 1.0,
                       hi_p: float = 99.5) -> np.ndarray:
    lo, hi = _percentiles(gray, [lo_p, hi_p])
    if hi - lo < 1e-5:
        return np.zeros_like(gray)
    return np.clip((gray - lo) / (hi - lo), 0.0, 1.0)


def asinh_stretch(x: np.ndarray, soft: float = 5.0) -> np.ndarray:
    """Compress highlights while lifting shadows, like astro software does."""
    soft = max(float(soft), 1e-3)
    return np.arcsinh(np.clip(x, 0.0, 1.0) * soft) / np.arcsinh(soft)


def apply_gamma(x: np.ndarray, gamma: float = 0.85) -> np.ndarray:
    return np.power(np.clip(x, 0.0, 1.0), float(np.clip(gamma, 0.2, 3.0)))


def clahe(gray_u8: np.ndarray, clip: float = 1.5, tiles: int = 8) -> np.ndarray:
    if clip <= 0:
        return gray_u8
    op = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tiles), int(tiles)))
    return op.apply(gray_u8)


def snr_weight(gray: np.ndarray, window: int = 9) -> np.ndarray:
    """Local mean / local sigma, normalised to [0,1].

    Used to decide how much of a region to stretch at all: structure gets full
    gain, flat dark areas get taken to black instead of to noise.
    """
    mu = cv2.boxFilter(gray, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.boxFilter(gray * gray, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    var = np.maximum(mu2 - mu * mu, 0.0)
    sigma = np.sqrt(var) + 1e-6
    ratio = mu / sigma
    hi = float(_percentiles(ratio, 95))
    if hi <= 1e-6:
        return np.zeros_like(gray)
    return np.clip(ratio / hi, 0.0, 1.0)


_CURVE_CACHE: dict[tuple[float, float], np.ndarray] = {}
_LUT_BINS = 4096


def curve_lut(soft: float = 5.0, gamma: float = 0.82) -> np.ndarray:
    """Composite asinh-then-gamma curve baked into a uint8 lookup table.

    Three per-pixel transcendental passes collapse into one table read, which
    matters at 2 megapixels.
    """
    key = (round(float(soft), 4), round(float(gamma), 4))
    lut = _CURVE_CACHE.get(key)
    if lut is None:
        x = np.linspace(0.0, 1.0, _LUT_BINS, dtype=np.float32)
        lut = np.clip(apply_gamma(asinh_stretch(x, soft), gamma) * 255.0, 0, 255).astype(np.uint8)
        _CURVE_CACHE[key] = lut
    return lut


def _apply_curve(x: np.ndarray, soft: float, gamma: float) -> np.ndarray:
    lut = curve_lut(soft, gamma)
    idx = np.clip(x * (_LUT_BINS - 1), 0, _LUT_BINS - 1).astype(np.uint16)
    return lut.take(idx)


def render(gray: np.ndarray, sigma: float | None = None, k_sigma: float = 1.8,
           gamma: float = 0.82, soft: float = 5.0, clahe_clip: float = 1.5,
           stretch: tuple[float, float] = (1.0, 99.5),
           use_snr_weight: bool = True) -> np.ndarray:
    """Full display chain from linear luma to a uint8 luma image."""
    g = np.nan_to_num(np.asarray(gray, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if sigma and sigma > 0:
        g = black_clamp(g, sigma, k_sigma)
    if use_snr_weight:
        w = snr_weight(g)
        # Blend the stretch with black using the local SNR weight so that
        # noise-only regions stay at zero instead of being amplified.
        g = g * (0.35 + 0.65 * w)
    g = percentile_stretch(g, *stretch)
    u8 = _apply_curve(g, soft, gamma)
    if clahe_clip > 0:
        u8 = clahe(u8, clahe_clip)
    return u8
