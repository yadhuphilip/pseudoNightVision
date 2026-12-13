"""Denoising: transform correctness, noise reduction, edge preservation."""

from __future__ import annotations

import numpy as np

from pnv.proc.denoise import (
    anscombe,
    denoise,
    estimate_sigma,
    guided_filter,
    inv_anscombe,
    wavelet_shrink,
)


def _noisy_flat(shape=(96, 128), sigma=0.02, seed=4):
    rng = np.random.default_rng(seed)
    return np.clip(0.3 + sigma * rng.standard_normal(shape), 0, 1).astype(np.float32)


def test_anscombe_roundtrip():
    x = np.linspace(0, 1, 512, dtype=np.float32)
    assert np.allclose(inv_anscombe(anscombe(x)), x, atol=1e-4)


def test_estimate_sigma_is_roughly_right():
    img = _noisy_flat(sigma=0.02)
    assert 0.012 < estimate_sigma(img) < 0.028


def test_denoise_reduces_sigma():
    img = _noisy_flat()
    before = estimate_sigma(img)
    out = denoise(img, strength=2.0, sigma=before)
    after = estimate_sigma(out)
    assert after < before * 0.75


def test_denoise_preserves_edges():
    img = _noisy_flat()
    img[:, 64:] = 0.8
    before_contrast = float(img[:, 70].mean() - img[:, 50].mean())
    out = denoise(img, strength=1.5, sigma=0.02)
    after_contrast = float(out[:, 70].mean() - out[:, 50].mean())
    assert after_contrast > 0.8 * before_contrast


def test_denoise_is_identity_at_zero_strength():
    img = _noisy_flat()
    assert np.array_equal(denoise(img, strength=0.0), img)


def test_guided_filter_smooths_flat_regions():
    img = _noisy_flat()
    out = guided_filter(img, img, radius=3, eps=0.01)
    assert out.std() < img.std()


def test_wavelet_shrink_zero_sigma_passthrough():
    img = _noisy_flat()
    assert np.allclose(wavelet_shrink(img, 0.0), img)


def test_denoise_output_bounds():
    img = _noisy_flat()
    out = denoise(img, strength=3.0, sigma=0.02)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.shape == img.shape
