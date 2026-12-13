"""Colour conversion and palette behaviour."""

from __future__ import annotations

import numpy as np

from pnv.proc.color import (
    apply_palette,
    bgra_to_gray,
    list_palettes,
    lut_for,
    palette_strip,
    to_bgr,
)


def test_bgra_to_gray_range_and_shape():
    frame = np.zeros((8, 6, 4), dtype=np.uint8)
    frame[..., 3] = 255
    gray = bgra_to_gray(frame)
    assert gray.shape == (8, 6)
    assert gray.dtype == np.float32
    assert gray.min() >= 0.0 and gray.max() <= 1.0


def test_green_channel_dominates_luma():
    pixel = np.zeros((2, 2, 4), dtype=np.uint8)
    pixel[..., 1] = 255  # pure green, BGR order
    pixel[..., 3] = 255
    gray = bgra_to_gray(pixel)
    assert abs(float(gray.mean()) - 0.587) < 0.01


def test_alpha_ignored():
    a = np.full((4, 4, 4), 40, dtype=np.uint8)
    b = a.copy()
    b[..., 3] = 255
    assert np.allclose(bgra_to_gray(a), bgra_to_gray(b))


def test_every_palette_is_monotonic_green():
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    for name in list_palettes():
        out = apply_palette(ramp, name)
        assert out.shape == (256, 1, 3)
        assert out.dtype == np.uint8
        luma = out[:, 0, 1].astype(np.float32)
        # Allow small dips from hue rotation but not large inversions.
        diffs = np.diff(luma)
        assert diffs.min() > -8, f"{name} luminance is not monotonic"


def test_green_palette_has_no_red_bias():
    lut = lut_for("green")
    assert lut.shape == (256, 1, 3)
    top = lut[-1, 0].astype(int)  # BGR
    assert top[1] >= max(top[0], top[2]), top


def test_apply_palette_accepts_colour_input():
    color_img = np.zeros((16, 16, 3), dtype=np.uint8)
    out = apply_palette(color_img, "green")
    assert out.shape == (16, 16, 3)


def test_palette_strip_shape():
    strip = palette_strip(["green", "ironbow"], width=64, height=16)
    assert strip.shape[0] == 32
    assert strip.shape[1] == 64


def test_to_bgr_mirrors_and_drops_alpha():
    frame = np.zeros((4, 4, 4), dtype=np.uint8)
    frame[:, 0, 0] = 200
    out = to_bgr(frame)
    assert out.shape == (4, 4, 3)
    assert out[0, -1, 0] == 200
