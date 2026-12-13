"""The processing engine and the threaded viewer worker."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import Settings
from ..proc import calibrate as cal_mod
from ..proc import color, denoise, scalar, temporal, tonemap
from ..util.stats import estimate_sigma, flat_patch_sigma, snr_db
from ..util.timing import Stopwatch


@dataclass
class FrameResult:
    """One fully processed frame plus the numbers the HUD reports."""

    display: np.ndarray
    raw_preview: np.ndarray | None
    luma: np.ndarray
    stage_ms: dict[str, float] = field(default_factory=dict)
    sigma_in: float = 0.0
    sigma_out: float = 0.0
    stack_count: int = 0
    plateau: float = 0.0
    shift: tuple[float, float] = (0.0, 0.0)

    @property
    def snr_db(self) -> float:
        if self.plateau <= 0:
            return 0.0
        return snr_db(self.plateau, max(self.sigma_out, 1e-6))


class Pipeline:
    """Linear luma pipeline: calibrate -> average -> denoise -> stretch -> colour."""

    STAGES = ("convert", "calibrate", "stack", "denoise", "tonemap", "palette")

    def __init__(self, calibration: cal_mod.Calibration | None = None,
                 scale: float = 1.0) -> None:
        self.calibration = calibration
        self.scale = float(scale)
        self.average = temporal.TemporalAverage(window=8, motion=0.75, align=True)
        self._level_ref: float | None = None
        self._prev: np.ndarray | None = None
        self.timers = {name: Stopwatch() for name in self.STAGES}

    def reset(self) -> None:
        self.average.reset()
        self._prev = None

    def _calibrate(self, gray: np.ndarray) -> np.ndarray:
        cal = self.calibration
        if cal is None or not cal.valid or not cal.applies_to(gray):
            return gray
        gray = cal_mod.repair_hot(gray, cal.hot)
        return cal_mod.apply_dark(gray, cal)

    def process(self, bgra: np.ndarray, settings: Settings) -> FrameResult:
        with self.timers["convert"]:
            gray = color.bgra_to_gray(bgra)
            if self.scale != 1.0:
                gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale,
                                  interpolation=cv2.INTER_AREA)
            raw_preview = None
            if settings.compare:
                raw_preview = tonemap.render(
                    gray,
                    sigma=estimate_sigma(gray),
                    k_sigma=settings.k_sigma,
                    gamma=settings.gamma,
                    clahe_clip=0.0,
                    use_snr_weight=False,
                )

        with self.timers["calibrate"]:
            gray = self._calibrate(gray)
            sigma_in = estimate_sigma(gray)

        with self.timers["stack"]:
            # The camera's auto-exposure hunts constantly. Without this the
            # average never settles: it is chasing a moving gain.
            if self._level_ref is None:
                self._level_ref = float(np.percentile(gray, 60.0))
            gray_n, level = temporal.normalize_exposure(gray, self._level_ref)
            self._level_ref = 0.995 * self._level_ref + 0.005 * level
            self.average.configure(settings.stack, settings.motion, settings.align)
            averaged = self.average.update(gray_n, noise=sigma_in)

        with self.timers["denoise"]:
            cleaned = denoise.denoise(
                averaged,
                strength=settings.denoise,
                sigma=estimate_sigma(averaged),
                fast=settings.preset in ("live", "steady"),
            )
            sigma_out = estimate_sigma(cleaned)

        with self.timers["tonemap"]:
            if settings.field == "heat":
                field = scalar.heat_field(cleaned, self._prev)
                luma_u8 = scalar.to_u8(field)
                luma_u8 = tonemap.clahe(luma_u8, settings.clahe)
            else:
                luma_u8 = tonemap.render(
                    cleaned,
                    sigma=sigma_out,
                    k_sigma=settings.k_sigma,
                    gamma=settings.gamma,
                    clahe_clip=settings.clahe,
                )
        self._prev = cleaned

        with self.timers["palette"]:
            display = color.apply_palette(luma_u8, settings.palette)
            display = np.ascontiguousarray(display[:, ::-1])
            if raw_preview is not None:
                raw_preview = np.ascontiguousarray(
                    color.apply_palette(raw_preview, "gray")[:, ::-1]
                )

        return FrameResult(
            display=display,
            raw_preview=raw_preview,
            luma=luma_u8,
            stage_ms={k: v.ms for k, v in self.timers.items()},
            sigma_in=sigma_in,
            sigma_out=sigma_out,
            stack_count=self.average.count,
            plateau=flat_patch_sigma(cleaned) if settings.hud else 0.0,
            shift=self.average.last_shift,
        )


class ViewerWorker:
    """Pulls frames, runs the pipeline, publishes the newest result."""

    def __init__(self, camera, pipeline: Pipeline, settings: Settings) -> None:
        import threading

        self.camera = camera
        self.pipeline = pipeline
        self.settings = settings
        self._lock = threading.Lock()
        self._result: FrameResult | None = None
        self._frame_stamp = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="pnv.pipeline", daemon=True)
        self.error: str | None = None

    def start(self) -> "ViewerWorker":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def latest(self) -> tuple[FrameResult | None, float]:
        with self._lock:
            return self._result, self._frame_stamp

    def _loop(self) -> None:
        while not self._stop.is_set():
            frame = self.camera.read(timeout=0.5)
            if frame is None:
                continue
            self._process(frame.image, frame.captured_at)

    def _process(self, image: np.ndarray, stamp: float) -> None:
        try:
            result = self.pipeline.process(image, self.settings)
        except Exception as exc:  # pragma: no cover - surfaced in the HUD
            self.error = f"{type(exc).__name__}: {exc}"
            return
        with self._lock:
            self._result = result
            self._frame_stamp = stamp
