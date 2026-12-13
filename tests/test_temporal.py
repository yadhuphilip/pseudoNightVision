"""Temporal averaging: variance reduction, motion response, registration."""

from __future__ import annotations

import cv2
import numpy as np

from pnv.proc.temporal import (
    Aligner,
    ProgressiveStack,
    TemporalAverage,
    normalize_exposure,
)


def _noise(shape=(120, 160), sigma=0.02, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(0.5 + sigma * rng.standard_normal(shape), 0, 1).astype(np.float32)


def test_average_reduces_noise():
    avg = TemporalAverage(window=8, motion=0.8, align=False)
    out = None
    for i in range(40):
        out = avg.update(_noise(seed=i), noise=0.02)
    assert out.std() < 0.6 * 0.02
    assert abs(float(out.mean()) - 0.5) < 0.02


def test_progressive_stack_matches_root_n():
    stack = ProgressiveStack()
    rng = np.random.default_rng(3)
    for _ in range(64):
        stack.add(np.clip(0.5 + 0.02 * rng.standard_normal((96, 96)), 0, 1).astype(np.float32))
    assert stack.count == 64
    # sigma should be very close to 0.02 / 8
    assert stack.image().std() < 0.02 / 6.0


def test_motion_adaptation_tracks_changes():
    avg = TemporalAverage(window=16, motion=0.95, align=False)
    a = np.zeros((80, 120), dtype=np.float32)
    a[20:60, 20:60] = 0.6
    for _ in range(20):
        avg.update(a, noise=0.01)
    b = np.zeros((80, 120), dtype=np.float32)
    b[20:60, 70:110] = 0.6
    out = None
    for _ in range(6):
        out = avg.update(b, noise=0.01)
    # The new block must be present, and the old position largely cleared.
    assert out[40, 90] > 0.4
    assert out[40, 40] < 0.2


def test_single_frame_mode_passes_through():
    avg = TemporalAverage(window=1, align=False)
    frame = _noise(seed=1)
    assert np.allclose(avg.update(frame, noise=0.02), frame)


def test_aligner_recovers_translation():
    rng = np.random.default_rng(5)
    scene = cv2.GaussianBlur(rng.random((160, 200)).astype(np.float32), (0, 0), 2.0)
    scene = (scene - scene.min()) / (scene.max() - scene.min())
    M = np.float32([[1, 0, 6], [0, 1, -4]])
    shifted = cv2.warpAffine(scene, M, (200, 160), borderMode=cv2.BORDER_REFLECT)

    aligner = Aligner()
    dx, dy = aligner.estimate(scene, shifted)
    corrected = aligner.warp(shifted, dx, dy)

    before = float(np.mean(np.abs(shifted - scene)))
    after = float(np.mean(np.abs(corrected - scene)))
    assert after < before * 0.5, (dx, dy, before, after)


def test_normalize_exposure_stabilises_level():
    dark = _noise() * 0.2
    bright = _noise() * 0.6
    out, _ = normalize_exposure(dark, reference=float(np.percentile(bright, 60)))
    assert np.percentile(out, 60) > np.percentile(dark, 60)


def test_configure_resets_window():
    avg = TemporalAverage(window=8, motion=0.7, align=True)
    avg.update(_noise(seed=2), noise=0.02)
    avg.configure(32, 0.5, True)
    assert avg.window == 32
    assert avg.count == 0
