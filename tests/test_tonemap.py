"""Tone mapping: black clamping, stretching, curve behaviour, render output."""

from __future__ import annotations

import numpy as np

from pnv.proc.tonemap import (
    apply_gamma,
    asinh_stretch,
    black_clamp,
    percentile_stretch,
    render,
    snr_weight,
)


def test_black_clamp_removes_pedestal():
    img = np.full((16, 16), 0.01, dtype=np.float32)
    out = black_clamp(img, sigma=0.005, k=2.0)
    assert out.max() == 0.0


def test_black_clamp_keeps_signal():
    img = np.full((16, 16), 0.4, dtype=np.float32)
    out = black_clamp(img, sigma=0.004, k=2.0)
    assert abs(float(out.mean()) - 0.392) < 1e-5


def test_percentile_stretch_uses_full_range():
    rng = np.random.default_rng(0)
    img = np.clip(0.02 + 0.01 * rng.standard_normal((64, 64)), 0, 1).astype(np.float32)
    out = percentile_stretch(img)
    assert out.max() > 0.9
    assert out.min() < 0.1


def test_percentile_stretch_handles_flat_input():
    out = percentile_stretch(np.full((8, 8), 0.1, dtype=np.float32))
    assert out.max() == 0.0


def test_asinh_is_monotonic_and_bounded():
    x = np.linspace(0, 1, 256, dtype=np.float32)
    y = asinh_stretch(x, 4.0)
    assert np.all(np.diff(y) >= 0)
    assert y[0] == 0.0
    assert abs(float(y[-1]) - 1.0) < 1e-6
    # Shadows must be lifted relative to linear.
    assert y[64] > x[64]


def test_gamma_clamped():
    x = np.linspace(0, 1, 32, dtype=np.float32)
    assert np.allclose(apply_gamma(x, 1.0), x, atol=1e-6)
    assert np.allclose(apply_gamma(x, 0.0), np.power(x, 0.2), atol=1e-6)


def test_snr_weight_is_normalised():
    rng = np.random.default_rng(1)
    img = np.clip(0.2 + 0.05 * rng.standard_normal((64, 64)), 0, 1).astype(np.float32)
    w = snr_weight(img)
    assert w.min() >= 0.0 and w.max() <= 1.0


def test_render_returns_uint8_and_reveals_structure():
    h, w = 90, 120
    img = np.full((h, w), 0.008, dtype=np.float32)
    img[20:60, 20:60] = 0.035
    out = render(img, sigma=0.004, k_sigma=1.2, gamma=0.8, clahe_clip=0.0)
    assert out.dtype == np.uint8
    assert out.shape == (h, w)
    assert out[40, 40] > out[5, 5] + 20


def test_render_does_not_explode_on_noise_only():
    rng = np.random.default_rng(2)
    img = np.abs(0.005 + 0.002 * rng.standard_normal((64, 64))).astype(np.float32)
    out = render(img, sigma=0.002, k_sigma=2.5, gamma=0.85, clahe_clip=1.0)
    assert out.dtype == np.uint8
    assert out.mean() < 90  # black should stay black
