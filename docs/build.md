# Build plan and as-built record

This document is both the plan PNV was built against and the record of what
actually happened. Phases are kept in the order they were executed, including
the parts that failed, because the failures are what shaped the design.

- [0. Goal and constraints](#0-goal-and-constraints)
- [1. Phase 0 - hardware discovery](#1-phase-0---hardware-discovery)
- [2. Phase 1 - toolchain](#2-phase-1---toolchain)
- [3. Phase 2 - capture layer](#3-phase-2---capture-layer)
- [4. Phase 3 - calibration](#4-phase-3---calibration)
- [5. Phase 4 - temporal stacking](#5-phase-4---temporal-stacking)
- [6. Phase 5 - spatial denoise](#6-phase-5---spatial-denoise)
- [7. Phase 6 - tone mapping](#7-phase-6---tone-mapping)
- [8. Phase 7 - palettes](#8-phase-7---palettes)
- [9. Phase 8 - application layer](#9-phase-8---application-layer)
- [10. Phase 9 - performance budget](#10-phase-9---performance-budget)
- [11. Acceptance criteria](#11-acceptance-criteria)
- [12. What was cut, and why](#12-what-was-cut-and-why)
- [13. Reproduce from scratch](#13-reproduce-from-scratch)

---

## 0. Goal and constraints

**Goal.** A live video tool that makes the MacBook Air built-in camera usable in
a room too dark for it, using only the frames it already delivers - no external
light, no exposure change, no additional hardware.

**Hard constraints, set by the user:**

| Constraint | Consequence for the design |
|---|---|
| Do not raise screen brightness or exposure | The input stays genuinely dark; everything must come from processing |
| Noise must be suppressed as far as possible | Noise handling is the core of the project, not a polish step |
| Green palette is acceptable; thermal look wanted | Green is the default, ironbow is one keypress away |
| Output must be live video | Latency budget matters; a still-image pipeline is not enough |
| Proper folder structure and a real build plan | This document and the `src/` layout |

**Frame naming.** "Pseudo" is deliberate: the camera is a silicon sensor and
cannot measure emitted heat. Any thermal look is a colour mapping of visible
light, and the documentation never claims otherwise.

---

## 1. Phase 0 - hardware discovery

Everything downstream depends on what the camera will let us control, so this
came first. `pnv probe` reports it any time (also `tools/probe_camera.py`).

### Machine

MacBook Air `Mac16,12`, Apple M4, 16 GB, macOS 15.7.7.

### Findings

| Capability | Result | Meaning |
|---|---|---|
| Exposure modes supported | `Locked: False`, `Custom: False` | No manual exposure, no lock |
| `maxExposureDuration` | `0` | Long-exposure mode is impossible |
| White balance lock | `False` | The ISP re-grades mid-stack |
| Focus lock | `False` | Autofocus can hunt and change sharpness |
| ISO range | `0 - 0` | Not exposed at all |
| Formats | 640x480, 1280x720, 1760x1328, 1328x1760, 1552x1552, 1920x1080, 1080x1920 | All 15-30 fps |

Two additional facts discovered by testing rather than by asking the API:

1. **The session preset is ignored.** Requesting `AVCaptureSessionPreset1280x720`
   and explicitly setting the active format to 1280x720 still delivers
   1920x1080 buffers. Resolution must therefore be reduced in software
   (`pnv run --scale`).
2. **The camera's auto-exposure drops to 15 fps in the dark**, which doubles the
   integration time per frame. We cannot set this, but we must not fight it:
   the pipeline normalises gain changes instead of assuming a fixed exposure.

### Decision

There is exactly one lever left that collects more light without touching
exposure: **time**. Averaging N frames improves SNR by `10*log10(N)` dB. A
stacking depth of 1 / 8 / 32 / 120 frames became the basis of every preset, and
the pipeline was designed around it. Realistic darkness floor is roughly
1-3 lux, not the 0.1 lux a long exposure would reach - stated plainly in the
README rather than hidden.

---

## 2. Phase 1 - toolchain

- Homebrew `python@3.12` (3.12.16) at `/opt/homebrew/bin/python3.12`.
- Local `.venv` inside the project; system Python untouched.
- Installed: `numpy 2.5.5`, `opencv-python 5.1.0`, `scikit-image 0.26.0`,
  `PyWavelets 1.8.0`, `pyobjc 13.1`, `pytest`.
- macOS camera permission (TCC) granted to the terminal once; without it the
  capture layer receives no frames and says so explicitly.

Python 3.13 is deliberately avoided: the pyobjc AVFoundation wheels lag.

---

## 3. Phase 2 - capture layer

`cv2.VideoCapture` works but gives no format selection, no frame pacing and no
delegate threading, so AVFoundation is driven directly through pyobjc.

Two gaps had to be solved:

1. **libdispatch has no pyobjc binding.** The sample-buffer queue is created via
   `ctypes.CDLL(find_library("System"))` calling `dispatch_queue_create`, then
   wrapped with `objc.objc_object(c_void_p=...)` so `setSampleBufferDelegate_queue_`
   accepts it.
2. **Pixel buffer lifetime.** Buffers are copied into a numpy array inside the
   delegate callback, then handed to a bounded queue. Nothing downstream holds a
   CoreVideo pointer, so the pool can never be starved by a slow consumer.

Delivered interface:

- `AVFCamera.start() / read(timeout) / stop()` plus `dropped` statistics.
- `Frame(image, captured_at)` so the UI can measure true latency.
- `CVCamera` fallback via OpenCV if pyobjc is unavailable.
- `capture.close_all()` registered with `atexit`, so a crash or Ctrl-C cannot
  leave an `AVCaptureSession` latched (which would keep the green privacy LED
  on).

**Verified:** 47 frames in 2 s from the shell, BGRA 1920x1080, mean
`[123.9, 144.8, 158.6]`, min/max 2/255.

---

## 4. Phase 3 - calibration

Two noise sources are fixed, not random: the dark pedestal and hot pixels.
Averaging cannot remove either, so they are measured once ("cover the lens,
press Enter") and subtracted from every frame afterwards.

`pnv calib` captures ~4 s, median-stacks the frames into a master dark, derives
a robust sigma, and builds a hot-pixel mask that requires **both** a statistical
outlier (`> 6 sigma`) and genuine brightness (`> 25%` of full scale). The second
condition matters: without it a normal scene produces 12% "hot pixels".

Measured on this machine: dark median `1.00 DN`, sigma `1.48 DN`, 4 739 hot
pixels (`0.229%`). Saved to `calib/master_dark.npz` and ignored by git.

If no calibration file exists, the app runs anyway and falls back to a
k-sigma pedestal clamp in the tone mapper.

---

## 5. Phase 4 - temporal stacking

This is where the light budget is actually won.

- **Sub-pixel alignment** by phase correlation on a 4x-downscaled proxy, with a
  12 px shift limit and a response threshold so that a textureless frame is
  treated as "no movement" rather than as a random shift.
- **Motion-adaptive exponential average.** Per-pixel gain rises from `1/window`
  toward 1 as the difference from the running state exceeds roughly one sigma.
  A hand moving through frame updates immediately; the static wall behind it
  keeps averaging. This is what stops a 32-frame stack from smearing.
- **Exposure normalisation.** The camera's AE hunts continuously, so each frame
  is rescaled to match a slow reference level before entering the average.
  Without this the stack chases a moving gain and never converges.

The original bug found during benchmarking is worth recording: the estimator
reset the average on every `configure()` call, so `stacked=` stayed at 1 and
nothing was actually stacking. Fixed by only resetting when a parameter
genuinely changes.

---

## 6. Phase 5 - spatial denoise

Temporal averaging handles random noise; denoise handles what is left.

1. **Anscombe transform** so Poisson noise has constant variance across the
   tonal range - otherwise shadows get over-smoothed while highlights keep
   their grain.
2. **Wavelet soft-threshold** (universal threshold per subband) for the
   incoherent component, on the deep presets.
3. **Guided filter** (He et al., integral-image implementation) to flatten
   smooth regions without crossing edges. Two passes on the fast path, one after
   the wavelet pass on the deep path.
4. **Detail restoration**: a fraction of the removed detail band is added back
   (`0.60 + 0.10 * strength`) so ridges stay crisp instead of turning to plastic.
5. **Inverse Anscombe** back to linear luma.

Sigma is re-estimated *in the transformed domain*; using the luma-domain sigma
here under-smooths by roughly a factor of thirty. That was a real bug caught by
`test_denoise_reduces_sigma`.

---

## 7. Phase 6 - tone mapping

Order is fixed and load-bearing:

```
black clamp -> SNR weight -> percentile stretch -> asinh -> gamma -> CLAHE
```

- **Black clamp** subtracts a `k * sigma` pedestal. Cosmetic and highly
  effective: the "boiling" in amplified darkness lives below the real signal.
- **SNR weighting** scales each region by local mean/variance before stretching,
  so noise-only areas are taken to black instead of being amplified.
- **Percentile stretch** to the 1st/99.5th percentile, computed on a
  downsampled proxy.
- **asinh + gamma** is baked into one cached 4096-entry LUT, collapsing three
  transcendental passes into a table read. This alone removed ~25 ms/frame.
- **CLAHE** adds local contrast last, after the global curve.

---

## 8. Phase 7 - palettes

Luma is converted to colour only at the very end, because chroma in a dark frame
carries almost no signal and a lot of noise.

Presets: **green** (P43 phosphor-like, the default), **ironbow** (thermal look),
inferno, whitehot, amber, gray. Each custom palette is a monotonic ramp, built
as RGB then reversed to BGR, and applied with `cv2.LUT`. Tests assert that every
ramp is monotonic, because a non-monotonic ramp makes brightness ambiguous.

`tools/palette_preview.py` renders every palette as a labelled ramp strip.

---

## 9. Phase 8 - application layer

Two engines as planned, but they converged into one pipeline with different
stacking policies:

- `pnv.app.engine.Pipeline` - the linear processing chain, instrumented per
  stage.
- `pnv.app.engine.ViewerWorker` - a thread that owns capture draining and the
  pipeline, publishing only the newest result. `cv2.imshow` cannot run off the
  main thread, so the main thread owns the window and keys while the worker owns
  the expensive work. That split is what keeps the window responsive when a deep
  stack is the bottleneck.
- `pnv.app.ui` - window, key handling, HUD, compare view, save.
- `pnv.app.hud` - status overlay with measured fps, pipeline time, latency,
  stack depth, sigma in/out and SNR.

CLI: `probe`, `calib`, `run`, `still`, `bench`, plus `--headless`, `--seconds`
and `--scale` for testing without a window.

---

## 10. Phase 9 - performance budget

Measured on this machine, 1920x1080 input, per frame, after optimisation:

| stage | `live` | `steady` | `deep` | `ultra` |
|---|---|---|---|---|
| convert | 2.1 ms | 2.1 | 2.2 | 2.2 |
| calibrate | 2.5 | 2.4 | 2.5 | 2.6 |
| stack | 3.0 | 3.8 | 3.6 | 3.7 |
| denoise | 14.4 | 17.3 | 22.6 | 22.5 |
| tonemap | 6.2 | 6.5 | 6.8 | 6.7 |
| palette | 1.6 | 1.6 | 1.7 | 1.6 |
| **total** | **29.7** | **33.8** | **39.4** | **39.4** |

At `--scale 0.5` (default) every preset stays near 30 fps. At `--scale 1.0`
the same pipeline costs ~140 ms/frame, which is why full resolution is opt-in:
it is for saving a still, not for watching.

The first working version cost 339 ms/frame. The wins, in order of size:
guided-filter fast path, LUT-baked tone curve, subsampled percentiles,
stride-subsampled sigma estimation.

---

## 11. Acceptance criteria

| Criterion | Target | Result |
|---|---|---|
| Live output | continuous video window | met, 15-30 fps |
| No exposure or brightness change | input untouched | met, no capture control is ever set |
| Noise drop vs single frame | measurable and monotonic | met, see `docs/noise.md` |
| Motion does not smear | moving objects update fast | met, motion-adaptive per pixel |
| Green default, thermal option | both available live | met, `h` cycles, `f` switches field |
| Latency | < 100 ms end to end | met, pipeline 30-40 ms |
| Tests | meaningful coverage of maths | 56 passing |
| Degrades without hardware control | stock camera only | met, this is the only path |
| Honest about limits | documented, not hidden | `docs/noise.md` |

Not met, and not achievable on this hardware: true long exposure, locked
exposure/WB, real thermal sensing.

---

## 12. What was cut, and why

- **Long-exposure capture** - `maxExposureDuration` is 0. Dead on arrival.
- **Native 720p capture** - the camera always delivers 1080p. Software scaling
  replaced it.
- **Colour night video** - chroma noise is brutal at these levels; synthesised
  palettes look better and cost nothing.
- **Non-local means** in the live loop - quality is good, ~400 ms/frame is not.
  It remains available as `denoise.nlm()` for offline use.
- **Freeze-and-refine interaction** - averaging repeated copies of one frame
  adds no information. The space key now freezes the *display* for inspection,
  which is what it is actually good for.
- **Real thermal imaging** - physically impossible with a visible-light sensor.

---

## 13. Reproduce from scratch

```bash
brew install python@3.12
cd pseudoNightVision
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest                      # 56 tests
PYTHONPATH=src .venv/bin/python -m pnv probe    # camera + noise floor
PYTHONPATH=src .venv/bin/python -m pnv calib    # cover the lens, press Enter
PYTHONPATH=src .venv/bin/python -m pnv run      # live window
```

Or install the console script:

```bash
.venv/bin/pip install -e .
.venv/bin/pnv run
```
