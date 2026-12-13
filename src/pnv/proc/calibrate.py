"""Dark-frame and hot-pixel calibration.

Two of the noise sources we fight are *fixed*, not random: the dark current
pedestal plus amplifier offset, and a scatter of hot pixels that blow out the
moment the gain comes up. Averaging frames cannot remove either, so they are
measured once and subtracted every frame afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


def _as_float(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return frame.astype(np.float32) / 255.0
    return frame.astype(np.float32)


@dataclass
class Calibration:
    """Everything learned from a lens-covered capture."""

    dark: np.ndarray | None = None
    sigma: float = 0.0
    hot: np.ndarray | None = None
    shape: tuple[int, int] = (0, 0)
    frames: int = 0
    notes: dict[str, float] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.dark is not None and self.dark.size > 0

    def applies_to(self, frame: np.ndarray) -> bool:
        return self.dark is not None and frame.shape[:2] == self.dark.shape[:2]


def build_dark(frames: list[np.ndarray], hot_z: float = 6.0,
               hot_min: float = 0.25) -> Calibration:
    """Median-stack covered frames into a master dark and a hot-pixel map."""
    if not frames:
        raise ValueError("no frames supplied")
    grays = np.stack([_as_float(f) for f in frames], axis=0)
    dark = np.median(grays, axis=0).astype(np.float32)
    residual = grays - dark
    sigma = float(np.median(np.abs(residual - np.median(residual))) / 0.6745)
    sigma = max(sigma, 1e-5)

    deviation = (dark - np.median(dark)) / sigma
    # A real hot pixel is both a statistical outlier and genuinely bright;
    # requiring both stops a normal scene from being mistaken for one.
    hot = (deviation > hot_z) & (dark > hot_min)

    return Calibration(
        dark=dark,
        sigma=sigma,
        hot=hot,
        shape=(int(dark.shape[0]), int(dark.shape[1])),
        frames=len(frames),
        notes={
            "dark_median": float(np.median(dark)),
            "hot_pixels": float(np.count_nonzero(hot)),
            "hot_fraction": float(np.count_nonzero(hot) / hot.size),
        },
    )


def repair_hot(gray: np.ndarray, hot: np.ndarray | None) -> np.ndarray:
    """Replace hot pixels with the median of their neighbours."""
    if hot is None or not hot.any():
        return gray
    blurred = cv2.medianBlur((np.clip(gray, 0, 1) * 255).astype(np.uint8), 3)
    out = gray.copy()
    out[hot] = blurred[hot].astype(np.float32) / 255.0
    return out


def apply_dark(gray: np.ndarray, cal: Calibration | None) -> np.ndarray:
    """Subtract the master dark, clamping at zero."""
    if cal is None or not cal.applies_to(gray):
        return gray
    return np.maximum(gray - cal.dark, 0.0)


def subtract_pedestal(gray: np.ndarray, k: float = 1.0) -> np.ndarray:
    """Remove a sigma-scaled black floor without a full calibration."""
    sigma = float(np.median(np.abs(gray - np.median(gray))) / 0.6745)
    return np.maximum(gray - k * sigma, 0.0)


def save(path: str | Path, cal: Calibration) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sigma": np.float32(cal.sigma),
        "shape": np.array(cal.shape, dtype=np.int32),
        "frames": np.int32(cal.frames),
    }
    if cal.dark is not None:
        payload["dark"] = cal.dark.astype(np.float16)
    if cal.hot is not None:
        payload["hot"] = cal.hot
    np.savez_compressed(path, **payload)
    return path


def load(path: str | Path) -> Calibration | None:
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path) as data:
        dark = data["dark"].astype(np.float32) if "dark" in data else None
        hot = data["hot"] if "hot" in data else None
        return Calibration(
            dark=dark,
            sigma=float(data["sigma"]) if "sigma" in data else 0.0,
            hot=hot,
            shape=tuple(int(v) for v in data["shape"]) if "shape" in data else (0, 0),
            frames=int(data["frames"]) if "frames" in data else 0,
        )
