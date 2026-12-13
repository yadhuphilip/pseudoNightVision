"""Noise statistics: robust sigma, SNR in dB, flat-patch measurement."""

from __future__ import annotations

import cv2
import numpy as np

# Laplacian of white noise has std = sigma * sqrt(20); the 0.6745 divisor
# converts a median absolute deviation into a standard deviation.
_LAPLACIAN_NOISE_GAIN = 4.47
_SIGMA_PROXY = 250_000


def _subsample(x: np.ndarray, target: int = _SIGMA_PROXY) -> np.ndarray:
    """Stride-subsample a large array; medians do not need every pixel."""
    if x.size <= target:
        return x
    step = int(np.sqrt(x.size / target)) + 1
    return x[::step, ::step] if x.ndim == 2 else x[::step]


def mad_sigma(x: np.ndarray) -> float:
    """Robust standard deviation from the median absolute deviation."""
    x = _subsample(np.asarray(x, dtype=np.float32))
    x = x.ravel()
    if x.size == 0:
        return 0.0
    med = np.median(x)
    return float(np.median(np.abs(x - med)) / 0.6745)


def estimate_sigma(img: np.ndarray) -> float:
    """Estimate pixel noise sigma from a single frame (Immerkaer-style)."""
    img = np.asarray(img, dtype=np.float32)
    if img.ndim != 2 or min(img.shape) < 5:
        return 0.0
    # cv2's 4-neighbour Laplacian has the same sqrt(20) noise gain as the
    # classic 8-neighbour kernel, but runs in SIMD instead of nine shifts.
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=1)
    return float(mad_sigma(lap) / _LAPLACIAN_NOISE_GAIN)


def flat_patch_sigma(img: np.ndarray, fraction: float = 0.02) -> float:
    """Sigma of the flattest block in the image.

    Finds the lowest-variance tile and measures noise there, which is where
    amplification is most visible.
    """
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    step = max(1, int(min(h, w) / 240))
    img = img[::step, ::step]
    h, w = img.shape[:2]
    tile = max(8, int(min(h, w) * 0.05))
    step_y = max(tile, (h - tile) // 8 or 1)
    step_x = max(tile, (w - tile) // 10 or 1)
    best = float("inf")
    for y in range(0, h - tile + 1, step_y):
        for x in range(0, w - tile + 1, step_x):
            block = img[y : y + tile, x : x + tile]
            best = min(best, float(block.std()))
    return 0.0 if best == float("inf") else best


def difference_sigma(a: np.ndarray, b: np.ndarray) -> float:
    """Noise sigma from two independent observations of the same scene.

    Two averages of a static scene differ only by noise, so their difference
    is a direct noise measurement that needs no flat patch and is not limited
    by 8-bit quantisation. The 68.27th percentile of ``|d|`` equals sigma for
    Gaussian noise while ignoring the tail where real motion appears.
    """
    d = (np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).ravel()
    if d.size == 0:
        return 0.0
    return float(np.percentile(np.abs(d), 68.27) / np.sqrt(2.0))


def temporal_sigma(frames, level: np.ndarray | None = None,
                   min_level: float = 2.0 / 255.0,
                   max_pixels: int = 200_000) -> float:
    """Noise sigma measured down each pixel's own time series.

    Spatial estimators (median of a Laplacian, variance of a flat patch) fail
    on night frames for two reasons: most pixels sit at exactly zero, so a
    median collapses to zero, and the source frames are quantised to 8 bits.
    A temporal estimator has neither problem. Each pixel is compared only with
    itself, so scene structure cancels exactly, and the median over pixels
    ignores both clipping and real motion in the tail.

    Feed this high-passed frames (see ``pnv.cli``) to keep slow auto-exposure
    drift out of the number: drift is a real change in the scene, not noise.

    ``level`` is the per-pixel mean brightness used to reject clipped pixels;
    it defaults to the temporal mean of ``frames``, which is only correct when
    the frames themselves are not high-passed.
    """
    stack = np.asarray(frames, dtype=np.float32)
    if stack.ndim == 2:
        stack = stack[None]
    if stack.shape[0] < 2:
        return 0.0
    if (stack.shape[1] * stack.shape[2]) > max_pixels:
        step = int(np.sqrt(stack.shape[1] * stack.shape[2] / max_pixels)) + 1
        stack = stack[:, ::step, ::step]
        if level is not None:
            level = np.asarray(level, dtype=np.float32)[::step, ::step]
    sigma = stack.std(axis=0, ddof=1)
    if level is None:
        level = stack.mean(axis=0)
    mask = np.asarray(level, dtype=np.float32) >= min_level
    if not mask.any():
        mask = np.ones(sigma.shape, dtype=bool)
    return float(np.median(sigma[mask]))


def snr_db(signal: float, noise: float) -> float:
    """Signal-to-noise ratio in decibels."""
    if noise <= 0:
        return float("inf")
    return 20.0 * float(np.log10(max(signal, 1e-9) / noise))
