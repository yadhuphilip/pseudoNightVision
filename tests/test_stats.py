"""Noise estimators: the numbers the whole pipeline is tuned against."""

from __future__ import annotations

import numpy as np

from pnv.util.stats import (
    difference_sigma,
    estimate_sigma,
    flat_patch_sigma,
    snr_db,
    temporal_sigma,
)


def test_estimate_sigma_tracks_known_noise():
    rng = np.random.default_rng(0)
    for sigma in (0.005, 0.02, 0.05):
        img = 0.3 + sigma * rng.standard_normal((256, 256))
        est = estimate_sigma(img.astype(np.float32))
        assert abs(est - sigma) < 0.35 * sigma, (sigma, est)


def test_difference_sigma_recovers_known_noise():
    rng = np.random.default_rng(1)
    truth = np.full((128, 128), 0.2, dtype=np.float32)
    a = truth + 0.02 * rng.standard_normal(truth.shape)
    b = truth + 0.02 * rng.standard_normal(truth.shape)
    est = difference_sigma(a, b)
    assert abs(est - 0.02) < 0.3 * 0.02


def test_difference_sigma_matches_root_n_for_averages():
    """Averaging n frames must reduce the measured sigma by sqrt(n)."""
    rng = np.random.default_rng(2)
    truth = np.full((96, 96), 0.2, dtype=np.float32)
    frames = [truth + 0.03 * rng.standard_normal(truth.shape) for _ in range(32)]
    single = difference_sigma(frames[0], frames[1])
    mean8 = np.mean(frames[0:8], axis=0)
    mean8b = np.mean(frames[8:16], axis=0)
    stacked = difference_sigma(mean8, mean8b)
    ratio = single / stacked
    assert 2.2 < ratio < 3.6, ratio  # theory: sqrt(8) = 2.83


def test_difference_sigma_is_zero_for_identical_input():
    a = np.zeros((16, 16), dtype=np.float32)
    assert difference_sigma(a, a.copy()) == 0.0


def test_flat_patch_sigma_finds_quiet_region():
    img = np.full((200, 200), 0.5, dtype=np.float32)
    rng = np.random.default_rng(3)
    img[:100] += 0.01 * rng.standard_normal((100, 200))
    img[100:] += 0.05 * rng.standard_normal((100, 200))
    quiet = flat_patch_sigma(img)
    assert quiet < 0.02


def test_snr_db_math():
    assert abs(snr_db(10.0, 1.0) - 20.0) < 1e-6
    assert snr_db(1.0, 0.0) == float("inf")


def test_temporal_sigma_recovers_known_noise():
    rng = np.random.default_rng(4)
    truth = np.linspace(0.1, 0.6, 64 * 64, dtype=np.float32).reshape(64, 64)
    frames = [truth + 0.02 * rng.standard_normal(truth.shape) for _ in range(48)]
    est = temporal_sigma(frames)
    assert abs(est - 0.02) < 0.2 * 0.02, est


def test_temporal_sigma_ignores_slow_drift():
    """A gain ramp is a scene change, not noise; high-passing must hide it."""
    rng = np.random.default_rng(5)
    truth = np.linspace(0.1, 0.6, 64 * 64, dtype=np.float32).reshape(64, 64)
    frames = [
        np.clip(truth * (1.0 + 0.9 * i / 63) + 0.02 * rng.standard_normal(truth.shape), 0, 1)
        for i in range(64)
    ]
    level = np.mean(frames, axis=0)
    hp = [f - _blur(f) for f in frames]
    est = temporal_sigma(hp, level=level)
    assert abs(est - 0.02) < 0.3 * 0.02, est


def test_temporal_sigma_averages_down_as_root_n():
    rng = np.random.default_rng(6)
    truth = np.linspace(0.1, 0.6, 64 * 64, dtype=np.float32).reshape(64, 64)
    frames = [truth + 0.02 * rng.standard_normal(truth.shape) for _ in range(64)]
    single = temporal_sigma(frames)
    groups = [np.mean(frames[i : i + 8], axis=0) for i in range(0, 64, 8)]
    stacked = temporal_sigma(groups)
    assert 2.2 < single / stacked < 3.6, (single, stacked)


def _blur(img):
    import cv2

    return cv2.GaussianBlur(img, (0, 0), 2.0)
