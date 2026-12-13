"""Frame-rate and latency meters used by the HUD."""

from __future__ import annotations

import time
from collections import deque


class FpsMeter:
    """Sliding-window frame rate."""

    def __init__(self, window: int = 30) -> None:
        self._stamps: deque[float] = deque(maxlen=max(2, window))

    def tick(self) -> float:
        self._stamps.append(time.perf_counter())
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 0 else 0.0


class Stopwatch:
    """Exponential moving average of elapsed milliseconds for one stage."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self.ms = 0.0
        self._t0 = 0.0

    def __enter__(self) -> "Stopwatch":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        dt = (time.perf_counter() - self._t0) * 1000.0
        self.ms = self.smoothing * self.ms + (1.0 - self.smoothing) * dt if self.ms else dt


class LatencyMeter:
    """Capture-to-display latency, measured from frame arrival timestamps."""

    def __init__(self, window: int = 30) -> None:
        self._samples: deque[float] = deque(maxlen=max(2, window))

    def record(self, capture_time: float) -> float:
        self._samples.append((time.perf_counter() - capture_time) * 1000.0)
        return self.ms

    @property
    def ms(self) -> float:
        if not self._samples:
            return 0.0
        ordered = sorted(self._samples)
        return ordered[len(ordered) // 2]
