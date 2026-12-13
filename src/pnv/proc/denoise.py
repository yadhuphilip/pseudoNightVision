"""Spatial denoising for a single luma plane.

Two rules drive the design:

1. Shot noise is Poisson, so its variance depends on brightness. Denoise in a
   variance-stabilised domain (Anscombe) or the shadows get over-smoothed
   while highlights keep their grain.
2. The residual noise after temporal averaging is coherent enough that a plain
   Gaussian blur turns the image to plastic. Every filter here is
   edge-preserving, and a slice of the detail band is added back so ridges stay
   crisp instead of smeared.
"""

from __future__ import annotations

import cv2
import numpy as np
import pywt

from ..util.stats import estimate_sigma as _estimate_sigma

_SENSOR_SCALE = 255.0


def anscombe(x: np.ndarray) -> np.ndarray:
    """Variance-stabilising transform for Poisson-ish data, in [0,1] units."""
    return 2.0 * np.sqrt(np.maximum(x, 0.0) * _SENSOR_SCALE + 3.0 / 8.0)


def inv_anscombe(v: np.ndarray) -> np.ndarray:
    return np.clip(((v / 2.0) ** 2 - 3.0 / 8.0) / _SENSOR_SCALE, 0.0, 1.0)


def estimate_sigma(img: np.ndarray) -> float:
    """Noise sigma of a luma plane in [0,1] units."""
    return _estimate_sigma(img)


def _box(img: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * radius + 1
    return cv2.boxFilter(img, -1, (k, k), borderType=cv2.BORDER_REFLECT)


def guided_filter(image: np.ndarray, guide: np.ndarray, radius: int = 3,
                  eps: float = 1e-3) -> np.ndarray:
    """Fast edge-preserving filter (He et al.) using integral images."""
    eps = max(float(eps), 1e-9)
    mean_i = _box(image, radius)
    mean_g = _box(guide, radius)
    corr_i = _box(image * guide, radius)
    corr_gg = _box(guide * guide, radius)
    var_g = np.maximum(corr_gg - mean_g * mean_g, 0.0)
    cov = corr_i - mean_g * mean_i
    a = cov / (var_g + eps)
    b = mean_i - a * mean_g
    return _box(a, radius) * guide + _box(b, radius)


def wavelet_shrink(img: np.ndarray, sigma: float, level: int = 3,
                   wavelet: str = "db4") -> np.ndarray:
    """Soft-threshold detail coefficients (universal threshold per subband)."""
    if sigma <= 0:
        return img
    coeffs = pywt.wavedec2(img, wavelet, level=level, mode="symmetric")
    out = [coeffs[0]]
    for details in coeffs[1:]:
        shrunk = []
        for band in details:
            thr = float(sigma) * float(np.sqrt(2.0 * np.log(max(band.size, 2))))
            shrunk.append(pywt.threshold(band, thr, mode="soft"))
        out.append(tuple(shrunk))
    rebuilt = pywt.waverec2(out, wavelet, mode="symmetric")
    return rebuilt[: img.shape[0], : img.shape[1]].astype(np.float32)


def denoise(gray: np.ndarray, strength: float = 1.8, sigma: float | None = None,
            detail_keep: float | None = None, fast: bool | None = None) -> np.ndarray:
    """Edge-preserving denoise tuned by a single 0..4 strength knob.

    ``fast`` picks guided-filter-only (no wavelet transform), which is roughly
    four times cheaper and used by the live presets to stay inside a frame
    budget. Both paths stabilise variance first.
    """
    if strength <= 0.05:
        return gray
    a = anscombe(gray)
    # Sigma must be measured in the transformed domain: the Anscombe transform
    # rescales noise by 1/sqrt(x), so a luma-domain sigma would be wrong by
    # roughly a factor of 30 here.
    sig = estimate_sigma(a)
    if sig <= 1e-6 and sigma:
        sig = float(sigma)
    sig = max(sig, 1e-6)

    if fast is None:
        fast = strength < 2.3

    if fast:
        cleaned = guided_filter(a, a, radius=2, eps=(sig * (1.7 + 0.8 * strength)) ** 2)
        if strength > 1.4:
            cleaned = guided_filter(
                cleaned, cleaned, radius=2, eps=(sig * (1.2 + 0.5 * strength)) ** 2
            )
    else:
        cleaned = wavelet_shrink(a, sig * (0.55 + 0.45 * strength), level=2)
        cleaned = guided_filter(cleaned, cleaned, radius=2,
                                eps=(sig * (0.9 + 0.85 * strength)) ** 2)

    keep = detail_keep if detail_keep is not None else 0.60 + 0.10 * strength
    keep = float(np.clip(keep, 0.0, 1.2))
    # Restore a fraction of the detail band that the filter removed, so edges
    # stay crisp instead of turning to plastic.
    base = guided_filter(cleaned, cleaned, radius=2, eps=(sig * 3.0) ** 2)
    out = base + (cleaned - base) * keep
    return np.clip(np.nan_to_num(inv_anscombe(out)), 0.0, 1.0)


def bilateral(gray: np.ndarray, strength: float = 1.5) -> np.ndarray:
    """Fallback filter for when a cheap, no-dependency pass is enough."""
    u8 = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    d = 5
    out = cv2.bilateralFilter(u8, d, 25 * strength, 7)
    return out.astype(np.float32) / 255.0


def nlm(gray: np.ndarray, strength: float = 1.5) -> np.ndarray:
    """Non-local means. Good quality, far too slow for the live loop."""
    u8 = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    out = cv2.fastNlMeansDenoising(u8, None, h=6.0 * strength, templateWindowSize=7,
                                   searchWindowSize=21)
    return out.astype(np.float32) / 255.0
