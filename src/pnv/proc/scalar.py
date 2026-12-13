"""Derived scalar fields for the pseudo-thermal modes.

A real thermal camera measures emitted infrared, which a silicon sensor cannot
see. What we *can* measure honestly is edge energy and motion energy, and those
happen to be what makes a heat-vision image feel alive: things that move glow,
flat background recedes.
"""

from __future__ import annotations

import cv2
import numpy as np


def edge_energy(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def motion_energy(gray: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    if previous is None or previous.shape != gray.shape:
        return np.zeros_like(gray, dtype=np.float32)
    return np.abs(gray.astype(np.float32) - previous.astype(np.float32))


def _robust_normalise(x: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    hi = float(np.percentile(x, percentile))
    if hi <= 1e-6:
        return np.zeros_like(x)
    return np.clip(x / hi, 0.0, 1.0)


def heat_field(gray: np.ndarray, previous: np.ndarray | None = None,
               w_luma: float = 0.20, w_edge: float = 0.65,
               w_motion: float = 1.0) -> np.ndarray:
    """Combine luminance, edges and motion into one [0,1] scalar field."""
    luma = _robust_normalise(gray.astype(np.float32), 99.5)
    edges = _robust_normalise(edge_energy(gray), 99.0)
    motion = _robust_normalise(motion_energy(gray, previous), 99.0)
    field = w_luma * luma + w_edge * edges + w_motion * motion
    return _robust_normalise(field, 99.5)


def to_u8(field: np.ndarray) -> np.ndarray:
    return np.clip(field * 255.0, 0, 255).astype(np.uint8)
