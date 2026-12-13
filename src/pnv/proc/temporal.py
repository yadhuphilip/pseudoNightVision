"""Temporal filtering: sub-pixel alignment plus motion-adaptive averaging.

The camera gives us 1/30 s frames whether we like it or not, so averaging them
is the only way to collect more light. A plain mean of 32 frames would turn
anything that moves into a smear, so the filter adapts per pixel: where the
frame matches history it averages hard, where it differs it trusts the new
frame.
"""

from __future__ import annotations

import cv2
import numpy as np


class Aligner:
    """Translation-only registration using phase correlation on a proxy."""

    def __init__(self, scale: int = 4, max_shift: float = 12.0) -> None:
        self.scale = max(1, int(scale))
        self.max_shift = max_shift

    def estimate(self, reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
        """Return the (dx, dy) shift that maps ``current`` onto ``reference``."""
        h, w = reference.shape[:2]
        sw, sh = max(32, w // self.scale), max(32, h // self.scale)
        a = cv2.resize(reference, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        b = cv2.resize(current, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        window = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
        try:
            (dx, dy), response = cv2.phaseCorrelate(a, b, window)
        except cv2.error:
            return 0.0, 0.0
        dx *= self.scale
        dy *= self.scale
        if not np.isfinite(dx) or not np.isfinite(dy):
            return 0.0, 0.0
        if abs(dx) > self.max_shift or abs(dy) > self.max_shift or response < 0.05:
            return 0.0, 0.0
        return float(-dx), float(-dy)

    def warp(self, image: np.ndarray, dx: float, dy: float) -> np.ndarray:
        if abs(dx) < 0.01 and abs(dy) < 0.01:
            return image
        M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        return cv2.warpAffine(
            image,
            M,
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )


class TemporalAverage:
    """Exponential moving average with per-pixel motion adaptation.

    ``window`` is expressed in frames: alpha = 1 / window, so the state
    converges to roughly a ``window``-frame mean. Low ``motion`` values mean
    the filter needs a bigger change before it believes it is real motion.
    """

    def __init__(self, window: int = 8, motion: float = 0.75, align: bool = True) -> None:
        self.window = max(1, int(window))
        self.motion = float(np.clip(motion, 0.0, 1.0))
        self.align = align
        self.aligner = Aligner() if align else None
        self.state: np.ndarray | None = None
        self.count = 0
        self.last_shift: tuple[float, float] = (0.0, 0.0)

    @property
    def alpha(self) -> float:
        return 1.0 / max(self.window, 1)

    def reset(self) -> None:
        self.state = None
        self.count = 0
        self.last_shift = (0.0, 0.0)

    def configure(self, window: int, motion: float, align: bool) -> None:
        changed = False
        if int(window) != self.window:
            self.window = max(1, int(window))
            changed = True
        if abs(motion - self.motion) > 1e-3:
            self.motion = float(np.clip(motion, 0.0, 1.0))
            changed = True
        if align != self.align:
            self.align = align
            self.aligner = Aligner() if align else None
            changed = True
        if changed:
            self.count = 0

    def update(self, frame: np.ndarray, noise: float | None = None) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        if self.state is None or self.state.shape != frame.shape:
            self.state = frame.copy()
            self.count = 1
            return self.state

        state = self.state
        if self.aligner is not None:
            dx, dy = self.aligner.estimate(state, frame)
            self.last_shift = (dx, dy)
            state = self.aligner.warp(state, dx, dy)
            self.state = state

        if self.window <= 1:
            self.state = frame.copy()
            self.count = 1
            return self.state

        sigma = float(noise) if noise and noise > 0 else 0.004
        diff = np.abs(frame - state)
        # A difference of one sigma is treated as noise; the tolerance above
        # that shrinks as `motion` rises.
        span = 2.0 + 10.0 * (1.0 - self.motion)
        weight = np.clip((diff / sigma - 1.0) / span, 0.0, 1.0)
        alpha = self.alpha
        a = alpha + (1.0 - alpha) * weight
        self.state = state + a * (frame - state)
        self.count = min(self.count + 1, self.window)
        return self.state


class ProgressiveStack:
    """Plain running mean, for offline stills where ghosting does not matter."""

    def __init__(self, max_frames: int = 64) -> None:
        self.max_frames = max(1, int(max_frames))
        self._sum: np.ndarray | None = None
        self._count = 0

    def add(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        if self._sum is None or self._sum.shape != frame.shape:
            self._sum = frame.copy()
            self._count = 1
        else:
            self._sum += frame
            self._count += 1
        return self.image()

    @property
    def count(self) -> int:
        return self._count

    def image(self) -> np.ndarray:
        if self._sum is None:
            raise RuntimeError("stack is empty")
        return self._sum / self._count


def normalize_exposure(frame: np.ndarray, reference: float | None = None,
                       percentile: float = 60.0) -> tuple[np.ndarray, float]:
    """Rescale a frame so auto-exposure drift does not break the average.

    The camera's AE hunts constantly; without this, each frame has a slightly
    different gain and the stack never converges to a clean mean.
    """
    if reference is None:
        reference = float(np.percentile(frame, percentile))
    current = float(np.percentile(frame, percentile))
    if current <= 1e-6 or reference <= 1e-6:
        return frame, current
    gain = float(np.clip(reference / current, 0.5, 2.0))
    return np.clip(frame * gain, 0.0, 1.0), current
