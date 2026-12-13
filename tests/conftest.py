"""Shared fixtures: synthetic scene generator with known ground truth."""

from __future__ import annotations

import numpy as np
import pytest


def make_scene(height: int = 240, width: int = 320, seed: int = 7) -> np.ndarray:
    """A smooth synthetic image with edges, ramps and flat patches."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = 0.05 + 0.25 * (x / width)
    image += 0.15 * np.sin(y / 14.0)
    image[40:110, 30:140] = 0.55           # bright block
    image[130:200, 170:290] = 0.12         # dim block
    image[180:230, 20:90] = 0.02           # near-black patch
    image += 0.01 * rng.standard_normal(image.shape)
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def add_noise(image: np.ndarray, sigma: float, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(image + sigma * rng.standard_normal(image.shape), 0.0, 1.0).astype(np.float32)


@pytest.fixture
def scene() -> np.ndarray:
    return make_scene()


@pytest.fixture
def noisy_scene() -> np.ndarray:
    return add_noise(make_scene(), 0.02)
