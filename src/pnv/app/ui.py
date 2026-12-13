"""Live viewer: camera -> pipeline worker -> OpenCV window.

cv2.imshow must run on the main thread, so the main thread owns display and
key handling while a worker owns the expensive per-frame work. That split is
what keeps the window responsive when a deep stack makes the pipeline the
bottleneck.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..capture import open_camera
from ..config import DEFAULT_PRESET, Settings
from ..proc import calibrate as cal_mod
from ..util.logging import get
from ..util.timing import FpsMeter, LatencyMeter
from . import hud
from .engine import Pipeline, ViewerWorker

log = get("app.ui")

WINDOW = "PNV - PseudoNightVision"


def _load_calibration(path: Path):
    cal = cal_mod.load(path)
    if cal is not None:
        log.info("calibration loaded from %s", path)
    return cal


def run(preset: str = DEFAULT_PRESET, calib_path: str = "calib/master_dark.npz",
        camera_preset: str = "1920x1080", save_dir: str = "captures",
        max_seconds: float | None = None, headless: bool = False,
        scale: float = 1.0, palette: str | None = None) -> int:
    settings = Settings().load(preset)
    if palette:
        settings.palette = palette
    calibration = _load_calibration(Path(calib_path))
    pipeline = Pipeline(calibration=calibration, scale=scale)

    camera = open_camera(preset=camera_preset)
    fps_meter = FpsMeter()
    latency = LatencyMeter()
    out_dir = Path(save_dir)
    started = time.perf_counter()

    worker = ViewerWorker(camera, pipeline, settings).start()
    log.info("viewer running; press q to quit")
    stage_totals: dict[str, float] = {}
    stage_frames = 0

    try:
        if not headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 760)
        saved_flash = 0.0
        last_stamp = -1.0
        held: np.ndarray | None = None
        while True:
            result, stamp = worker.latest()
            now = time.perf_counter()
            fps_meter.tick()

            if result is not None:
                frame = result.display
                if stamp != last_stamp and stamp:
                    last_stamp = stamp
                    stage_frames += 1
                    for name, ms in result.stage_ms.items():
                        stage_totals[name] = stage_totals.get(name, 0.0) + ms
                    latency.record(stamp)
                if settings.compare and result.raw_preview is not None:
                    frame = np.hstack([result.raw_preview, frame])
                if settings.frozen:
                    if held is None:
                        held = frame.copy()
                    frame = held.copy()
                else:
                    held = frame.copy()
                if settings.hud:
                    hud.draw(
                        frame,
                        settings,
                        {
                            "fps": fps_meter.fps,
                            "ms": sum(result.stage_ms.values()),
                            "latency": latency.ms,
                            "stack_count": result.stack_count,
                            "sigma_in": result.sigma_in,
                            "sigma_out": result.sigma_out,
                            "snr": result.snr_db,
                        },
                    )
                if saved_flash and now - saved_flash < 1.0:
                    cv2.putText(frame, "saved", (frame.shape[1] - 110, 34),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 255, 60), 2, cv2.LINE_AA)
                if not headless:
                    cv2.imshow(WINDOW, frame)

            if headless:
                if max_seconds and now - started > max_seconds:
                    break
                time.sleep(0.033)
                continue

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("1"):
                settings.load("live")
                worker.pipeline.reset()
            elif key == ord("2"):
                settings.load("steady")
                worker.pipeline.reset()
            elif key == ord("3"):
                settings.load("deep")
                worker.pipeline.reset()
            elif key == ord("4"):
                settings.load("ultra")
                worker.pipeline.reset()
            elif key == ord("h"):
                settings.cycle_palette(1)
            elif key == ord("H"):
                settings.cycle_palette(-1)
            elif key == ord("f"):
                settings.field = "heat" if settings.field == "luma" else "luma"
            elif key == ord("c"):
                settings.compare = not settings.compare
            elif key == ord("i"):
                settings.hud = not settings.hud
            elif key == ord("d"):
                settings.denoise = float(min(4.0, settings.denoise + 0.2))
            elif key == ord("D"):
                settings.denoise = float(max(0.0, settings.denoise - 0.2))
            elif key == ord("s"):
                settings.stack = int(min(240, settings.stack * 2 if settings.stack > 1 else 2))
            elif key == ord("S"):
                settings.stack = int(max(1, settings.stack // 2))
            elif key == ord("k"):
                settings.k_sigma = float(min(6.0, settings.k_sigma + 0.2))
            elif key == ord("K"):
                settings.k_sigma = float(max(0.0, settings.k_sigma - 0.2))
            elif key == ord("g"):
                settings.gamma = float(1.0 if settings.gamma >= 0.95 else settings.gamma + 0.05)
            elif key == ord(" "):
                settings.frozen = not settings.frozen
                held = None
            elif key == ord("p"):
                out_dir.mkdir(parents=True, exist_ok=True)
                name = out_dir / f"pnv_{datetime.now():%Y%m%d_%H%M%S}.png"
                shot = held if settings.frozen and held is not None else (
                    result.display if result is not None else np.zeros((8, 8, 3), np.uint8)
                )
                cv2.imwrite(str(name), shot)
                log.info("saved %s", name)
                saved_flash = now
            elif key == ord("?"):
                print("\n".join(hud.preset_lines()))
    finally:
        worker.stop()
        camera.stop()
        if not headless:
            cv2.destroyAllWindows()
        if stage_frames and stage_totals:
            avg = {k: v / stage_frames for k, v in stage_totals.items()}
            total = sum(avg.values())
            parts = "  ".join(f"{k}={v:.1f}ms" for k, v in avg.items())
            log.info("pipeline avg %.1f ms/frame over %d frames: %s",
                     total, stage_frames, parts)
    return 0
