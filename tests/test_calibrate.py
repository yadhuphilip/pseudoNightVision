"""Dark-frame calibration: pedestal removal, hot pixels, persistence."""

from __future__ import annotations

import numpy as np

from pnv.proc.calibrate import (
    apply_dark,
    build_dark,
    load,
    repair_hot,
    save,
    subtract_pedestal,
)


def _dark_frames(n=16, hot_coords=((10, 12), (40, 60))):
    rng = np.random.default_rng(0)
    frames = []
    for _ in range(n):
        f = 0.02 + 0.004 * rng.standard_normal((64, 80))
        for y, x in hot_coords:
            f[y, x] = 0.9
        frames.append(np.clip(f, 0, 1).astype(np.float32))
    return frames


def test_master_dark_is_the_median():
    frames = _dark_frames()
    cal = build_dark(frames)
    assert cal.valid
    assert cal.shape == (64, 80)
    assert abs(float(np.median(cal.dark)) - 0.02) < 0.005
    assert cal.frames == len(frames)


def test_hot_pixels_are_found():
    cal = build_dark(_dark_frames())
    assert cal.hot is not None
    assert cal.hot[10, 12] and cal.hot[40, 60]
    assert np.count_nonzero(cal.hot) < 0.001 * cal.hot.size


def test_apply_dark_removes_pedestal():
    cal = build_dark(_dark_frames())
    frame = np.full((64, 80), 0.02, dtype=np.float32)
    out = apply_dark(frame, cal)
    assert out.mean() < 0.002


def test_apply_dark_resizes_gracefully():
    cal = build_dark(_dark_frames())
    other = np.full((32, 32), 0.5, dtype=np.float32)
    assert np.array_equal(apply_dark(other, cal), other)


def test_repair_hot_replaces_outliers():
    cal = build_dark(_dark_frames())
    frame = np.full((64, 80), 0.1, dtype=np.float32)
    frame[10, 12] = 1.0
    out = repair_hot(frame, cal.hot)
    assert out[10, 12] < 0.5
    assert abs(float(out[20, 20]) - 0.1) < 1e-6


def test_subtract_pedestal_fallback():
    rng = np.random.default_rng(1)
    img = np.clip(0.01 + 0.003 * rng.standard_normal((48, 48)), 0, 1).astype(np.float32)
    out = subtract_pedestal(img, k=2.0)
    assert out.min() >= 0.0
    assert out.mean() < img.mean()


def test_save_load_roundtrip(tmp_path):
    cal = build_dark(_dark_frames())
    path = save(tmp_path / "dark.npz", cal)
    back = load(path)
    assert back is not None
    assert back.shape == cal.shape
    assert np.allclose(back.dark, cal.dark, atol=1e-3)
    assert np.array_equal(back.hot, cal.hot)


def test_load_missing_returns_none(tmp_path):
    assert load(tmp_path / "nope.npz") is None
