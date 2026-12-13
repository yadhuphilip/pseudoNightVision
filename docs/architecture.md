# Architecture

PNV is one linear pipeline and three thin shells around it: a capture layer, a
worker thread, and a CLI. Nothing is a service, nothing daemonises, and the only
files it writes are a calibration file and saved frames.

- [1. Component map](#1-component-map)
- [2. Data flow](#2-data-flow)
- [3. Threading model](#3-threading-model)
- [4. Storage](#4-storage)
- [5. Design decisions](#5-design-decisions)
- [6. Failure modes](#6-failure-modes)

---

## 1. Component map

```
┌──────────────────────────────────────────────────────────────────┐
│ cli.py        probe | calib | run | still | bench                │
└─────────────┬────────────────────────────────────────────────────┘
              │
   ┌──────────▼──────────┐   ┌──────────────────┐   ┌───────────────┐
   │ capture/            │   │ app/             │   │ proc/         │
   │  avf.py   AVFoundation  engine.py Pipeline   │   │  color.py     │
   │  buffer.py bounded  │──▶│  ViewerWorker    │──▶│  calibrate.py │
   │           queue     │   │ ui.py  window    │   │  temporal.py  │
   │  __init__.py open_  │   │ hud.py overlay   │   │  denoise.py   │
   │           camera()  │   └──────────────────┘   │  tonemap.py   │
   └─────────────────────┘                          │  scalar.py    │
                                                    └───────────────┘
   util/  stats.py · timing.py · logging.py     config.py  presets + settings
```

| Module | Responsibility |
|---|---|
| `capture/avf.py` | drives `AVCaptureSession` through pyobjc; copies each sample buffer into a numpy array; reports drops |
| `capture/buffer.py` | bounded frame queue shared by camera and pipeline |
| `capture/__init__.py` | `open_camera()` selection, `device_report()`, `close_all()` on `atexit` |
| `proc/color.py` | BGRA to luma, palette ramps, `cv2.LUT` application |
| `proc/calibrate.py` | master-dark build, hot-pixel mask, subtraction, `npz` persistence |
| `proc/temporal.py` | phase-correlation alignment, exposure normalisation, motion-adaptive average, still-image stack |
| `proc/denoise.py` | Anscombe transform, guided filter, wavelet shrinkage |
| `proc/tonemap.py` | black clamp, percentile stretch, asinh+gamma LUT, CLAHE, SNR weight |
| `proc/scalar.py` | pseudo-thermal field for the ironbow look |
| `app/engine.py` | `Pipeline.process()` and the threaded `ViewerWorker` |
| `app/ui.py` | window, key handling, frozen display, save, shutdown |
| `app/hud.py` | status overlay: fps, latency, stack depth, sigma, SNR |
| `config.py` | `Preset`, `PRESETS`, `PALETTES`, mutable `Settings` |
| `util/stats.py` | sigma estimators, temporal sigma, SNR in dB |
| `util/timing.py` | stopwatch, fps and latency meters |

## 2. Data flow

```
AVCaptureOutput callback (camera thread)
  └─ CVPixelBuffer -> numpy BGRA copy -> bounded queue

ViewerWorker thread
  └─ queue.read() -> Pipeline.process(bgra, settings)
       convert    BGRA -> luma, optional resize
       calibrate  hot-pixel repair, dark subtraction
       stack      register, normalise gain, motion-adaptive average
       denoise    Anscombe -> guided/wavelet -> inverse Anscombe
       tonemap    clamp -> stretch -> LUT -> CLAHE
       palette    luma -> BGR -> flip to contiguous RGB
  └─ publish newest FrameResult under a lock

Main thread
  └─ cv2.imshow(latest display), keys, HUD composite
```

Frame data never crosses a process boundary, and the only persistent state is
the calibration file. Everything else lives for the duration of one run.

## 3. Threading model

Three threads, fixed roles:

| Thread | Owns | Why |
|---|---|---|
| AVFoundation dispatch queue | sample-buffer delivery | imposed by macOS |
| `pnv.pipeline` worker | capture drain, all processing | keeps the expensive work off the UI |
| main | `cv2.imshow`, `cv2.waitKey`, HUD | OpenCV windows must be main-thread |

`ViewerWorker` publishes only the **newest** result. If processing falls behind,
intermediate frames are dropped rather than queued, so latency stays bounded at
one pipeline period instead of growing without limit.

`cv2.imshow` is never called off the main thread. That constraint is why the
architecture has a worker at all rather than a simple loop.

## 4. Storage

| Path | Written by | Contents |
|---|---|---|
| `calib/master_dark.npz` | `pnv calib` | master dark plane, sigma, hot-pixel mask, notes |
| `captures/*.png` | `pnv run` (`p`), `pnv still` | 8-bit BGR output |
| `captures/palettes.png` | `tools/palette_preview.py` | labelled palette ramps |

Both directories are gitignored. The calibration is hardware-specific: copy it
between machines only if they are the same model.

The `npz` stores luma in float32 in the 0..1 range plus a boolean hot-pixel
mask. It is tiny (a few hundred kB) and loads in milliseconds.

## 5. Design decisions

| Decision | Reason |
|---|---|
| Luma-only processing | chroma in near-darkness is almost entirely noise, and three planes triple the cost |
| AVFoundation via pyobjc, not `cv2.VideoCapture` | no format choice, pacing or delegate control through OpenCV |
| Copy buffers in the delegate callback | the CoreVideo pool can never be starved by a slow consumer |
| Bounded queue with drop-newest-on-full | latency must not grow when the pipeline is slow |
| One `Pipeline` class with policy presets | the deep and live paths differ only in stacking and filter choices, so duplicating the chain would drift |
| Palette applied last | noise reduction then works on one plane, and colour is synthetic anyway |
| LUT-baked tone curve | three transcendental passes per pixel collapsed into one table read |
| Calibration optional | the app must still run (degraded) if `pnv calib` was never run |
| Translation-only registration | the camera is rigidly attached to the lid; rotation and scale estimation costs more than it recovers |

## 6. Failure modes

| Failure | Detection | Behaviour |
|---|---|---|
| Camera permission denied | no frames within the read timeout | `probe` prints an explicit message; `run` shows an empty window |
| pyobjc not installed | import error in `capture.avf` | `open_camera()` falls back to `CVCamera` |
| Calibration missing or stale | `cal is None`, `not cal.valid`, size mismatch via `applies_to()` | frame passes through uncalibrated; tone mapper's k-sigma clamp covers the pedestal |
| Lens covered during `calib` | `dark_median > 0.1` | warning printed, file still written so it can be inspected |
| Pipeline exception | caught in `ViewerWorker._process` | stored in `worker.error`, surfaced in the HUD; loop continues |
| Camera delivery stalls | `read(timeout)` returns `None` | loop retries; no busy-spin |
| Process killed mid-run | `atexit` / `close_all()` | session stopped so the privacy LED does not latch on |
| Resolution mismatch after a driver update | `Calibration.applies_to()` | calibration skipped rather than broadcasting garbage |

The rule throughout: degrade visibly but keep running, and never silently apply
data that does not match the current frame shape.
